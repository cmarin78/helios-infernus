//! In-process Weighted Fair Queueing (`ThroughputDispatcher`) across
//! heterogeneous GPU and CPU slots.
//!
//! Ported conceptually from Synap's `ThroughputDispatcher`, but with no HTTP
//! IPC: the queue, the virtual clock and the worker channels all live inside
//! this process. Every slot carries a weight proportional to its measured
//! throughput. On dispatch the free slot with the smallest virtual time is
//! selected and its virtual time advances by `1 / weight`. Because every slot
//! advances proportionally to the work it receives, the fast GPU absorbs
//! proportionally more tasks while slower CPU slots still receive work and
//! never starve. A free slot takes the next queued task immediately instead of
//! waiting for another slot's turn.

use crate::error::InferError;
use std::collections::VecDeque;
use std::sync::mpsc;

/// Kind of physical worker slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotKind {
    /// GPU device slot (Vulkan backend in this crate).
    Gpu,
    /// CPU worker slot.
    Cpu,
}

impl SlotKind {
    /// Canonical lower-case name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

/// Static description of one dispatcher slot.
#[derive(Debug, Clone, PartialEq)]
pub struct SlotSpec {
    /// Human-readable slot identifier (e.g. `gpu0`, `cpu0`).
    pub name: String,
    /// Slot class.
    pub kind: SlotKind,
    /// Throughput weight (tasks per virtual time unit), strictly positive.
    pub weight: f64,
}

impl SlotSpec {
    /// Build a slot descriptor, validating the weight.
    pub fn new(name: impl Into<String>, kind: SlotKind, weight: f64) -> Result<Self, InferError> {
        let name = name.into();
        if name.is_empty() {
            return Err(InferError::InvalidArgument(
                "slot name must not be empty".to_string(),
            ));
        }
        if !weight.is_finite() || weight <= 0.0 {
            return Err(InferError::InvalidArgument(format!(
                "slot `{name}` weight {weight} must be finite and positive"
            )));
        }
        Ok(Self { name, kind, weight })
    }
}

struct SlotState {
    spec: SlotSpec,
    virtual_time: f64,
    assigned: u64,
    completed: u64,
}

/// Virtual-clock WFQ scheduler and in-process channel runner.
pub struct ThroughputDispatcher {
    slots: Vec<SlotState>,
}

impl ThroughputDispatcher {
    /// Create a dispatcher from heterogeneous slot descriptions.
    pub fn new(specs: Vec<SlotSpec>) -> Result<Self, InferError> {
        if specs.is_empty() {
            return Err(InferError::InvalidArgument(
                "dispatcher requires at least one slot".to_string(),
            ));
        }
        let mut slots = Vec::with_capacity(specs.len());
        for spec in specs {
            if !spec.weight.is_finite() || spec.weight <= 0.0 {
                return Err(InferError::InvalidArgument(format!(
                    "slot `{}` weight {} must be finite and positive",
                    spec.name, spec.weight
                )));
            }
            slots.push(SlotState {
                spec,
                virtual_time: 0.0,
                assigned: 0,
                completed: 0,
            });
        }
        Ok(Self { slots })
    }

    /// Convenience constructor for a `gpu0` slot plus `cpu_slots` CPU slots.
    pub fn hybrid(gpu_weight: f64, cpu_weight: f64, cpu_slots: usize) -> Result<Self, InferError> {
        let mut specs = Vec::with_capacity(cpu_slots.saturating_add(1));
        specs.push(SlotSpec::new("gpu0", SlotKind::Gpu, gpu_weight)?);
        for index in 0..cpu_slots {
            specs.push(SlotSpec::new(
                format!("cpu{index}"),
                SlotKind::Cpu,
                cpu_weight,
            )?);
        }
        Self::new(specs)
    }

    /// Number of configured slots.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Snapshot of the configured slot descriptions.
    pub fn specs(&self) -> Vec<SlotSpec> {
        self.slots.iter().map(|slot| slot.spec.clone()).collect()
    }

    /// Virtual time accumulated by slot `index`.
    pub fn virtual_time(&self, index: usize) -> Option<f64> {
        self.slots.get(index).map(|slot| slot.virtual_time)
    }

    /// Tasks assigned to slot `index` so far.
    pub fn assigned(&self, index: usize) -> Option<u64> {
        self.slots.get(index).map(|slot| slot.assigned)
    }

    /// Tasks completed by slot `index` so far.
    pub fn completed(&self, index: usize) -> Option<u64> {
        self.slots.get(index).map(|slot| slot.completed)
    }

    /// Pick the free slot with the smallest virtual time and charge it
    /// `1 / weight`.
    ///
    /// `free[i]` must be `true` for every slot available to take work.
    /// Returns `Ok(None)` when no slot is free. Ties go to the lowest index.
    pub fn pick_slot(&mut self, free: &[bool]) -> Result<Option<usize>, InferError> {
        if free.len() != self.slots.len() {
            return Err(InferError::InvalidArgument(format!(
                "free mask has {} entries for {} slots",
                free.len(),
                self.slots.len()
            )));
        }
        let mut chosen: Option<usize> = None;
        for (index, slot) in self.slots.iter().enumerate() {
            if !free[index] {
                continue;
            }
            if chosen.is_none_or(|best| slot.virtual_time < self.slots[best].virtual_time) {
                chosen = Some(index);
            }
        }
        let Some(index) = chosen else {
            return Ok(None);
        };
        let slot = &mut self.slots[index];
        slot.virtual_time += 1.0 / slot.spec.weight;
        slot.assigned += 1;
        Ok(Some(index))
    }

    /// Execute `tasks` across the configured slots and return results in
    /// submission order.
    ///
    /// A scoped worker thread per slot consumes tasks from its own in-process
    /// channel. Whenever a slot is free and work is queued it receives the
    /// next task chosen by the WFQ virtual clock; the handler runs on the slot
    /// thread with a reference to that slot's [`SlotSpec`].
    pub fn run<T, R, F>(
        &mut self,
        tasks: impl IntoIterator<Item = T>,
        handler: F,
    ) -> Result<Vec<R>, InferError>
    where
        T: Send,
        R: Send,
        F: Fn(&SlotSpec, T) -> R + Sync,
    {
        let tasks: Vec<T> = tasks.into_iter().collect();
        let total = tasks.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let specs: Vec<SlotSpec> = self.slots.iter().map(|slot| slot.spec.clone()).collect();
        let slot_count = specs.len();
        let results = std::thread::scope(|scope| -> Result<Vec<Option<R>>, InferError> {
            let (result_tx, result_rx) = mpsc::channel::<(usize, usize, R)>();
            let mut senders = Vec::with_capacity(slot_count);
            for (slot_index, spec) in specs.into_iter().enumerate() {
                let (tx, rx) = mpsc::channel::<(usize, T)>();
                senders.push(tx);
                let handler = &handler;
                let result_tx = result_tx.clone();
                scope.spawn(move || {
                    while let Ok((task_id, task)) = rx.recv() {
                        let value = handler(&spec, task);
                        if result_tx.send((task_id, slot_index, value)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(result_tx);

            let mut pending: VecDeque<(usize, T)> = tasks.into_iter().enumerate().collect();
            let mut results: Vec<Option<R>> = (0..total).map(|_| None).collect();
            let mut busy = vec![false; slot_count];
            let mut in_flight = 0usize;
            let mut finished = 0usize;
            let mut failure: Option<InferError> = None;
            while finished < total {
                while !pending.is_empty() {
                    let free: Vec<bool> = busy.iter().map(|busy| !*busy).collect();
                    let Some(slot) = self.pick_slot(&free)? else {
                        break;
                    };
                    let (task_id, task) = pending.pop_front().ok_or_else(|| {
                        InferError::Dispatcher("dispatcher queue underflow".to_string())
                    })?;
                    if senders[slot].send((task_id, task)).is_err() {
                        failure = Some(InferError::Dispatcher(format!(
                            "slot `{}` channel closed",
                            self.slots[slot].spec.name
                        )));
                        break;
                    }
                    busy[slot] = true;
                    in_flight += 1;
                }
                if failure.is_some() {
                    break;
                }
                if in_flight == 0 {
                    break;
                }
                match result_rx.recv() {
                    Ok((task_id, slot, value)) => {
                        results[task_id] = Some(value);
                        busy[slot] = false;
                        in_flight -= 1;
                        finished += 1;
                        if let Some(state) = self.slots.get_mut(slot) {
                            state.completed += 1;
                        }
                    }
                    Err(_) => {
                        failure = Some(InferError::Dispatcher(
                            "dispatcher result channel closed".to_string(),
                        ));
                        break;
                    }
                }
            }
            drop(senders);
            match failure {
                Some(error) => Err(error),
                None => Ok(results),
            }
        })?;
        results
            .into_iter()
            .map(|result| {
                result.ok_or_else(|| {
                    InferError::Dispatcher("dispatcher dropped a queued task".to_string())
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_slot_configurations() {
        assert!(ThroughputDispatcher::new(Vec::new()).is_err());
        assert!(SlotSpec::new("", SlotKind::Cpu, 1.0).is_err());
        assert!(SlotSpec::new("gpu", SlotKind::Gpu, 0.0).is_err());
        assert!(SlotSpec::new("gpu", SlotKind::Gpu, -1.0).is_err());
        assert!(SlotSpec::new("gpu", SlotKind::Gpu, f64::NAN).is_err());
        let mut dispatcher = ThroughputDispatcher::hybrid(30.0, 10.0, 2).expect("dispatcher");
        assert_eq!(dispatcher.slot_count(), 3);
        assert!(dispatcher.pick_slot(&[true]).is_err());
    }

    #[test]
    fn weighted_pick_gives_gpu_proportional_share_without_starvation() {
        let mut dispatcher = ThroughputDispatcher::hybrid(30.0, 10.0, 1).expect("dispatcher");
        let mut gpu = 0usize;
        let mut cpu = 0usize;
        for _ in 0..100 {
            match dispatcher
                .pick_slot(&[true, true])
                .expect("pick")
                .expect("free slot")
            {
                0 => gpu += 1,
                1 => cpu += 1,
                _ => panic!("unexpected slot"),
            }
        }
        assert!(cpu > 0, "CPU slot starved: gpu={gpu} cpu={cpu}");
        assert!(gpu > cpu, "GPU must absorb more work: gpu={gpu} cpu={cpu}");
        let ratio = gpu as f64 / cpu as f64;
        assert!(
            (2.5..=3.5).contains(&ratio),
            "expected ~3:1 weighted ratio, got {gpu}:{cpu} ({ratio:.2})"
        );
        assert_eq!(dispatcher.assigned(0), Some(gpu as u64));
        assert_eq!(dispatcher.assigned(1), Some(cpu as u64));
    }

    #[test]
    fn earliest_virtual_slot_wins_after_initial_zero_deficit() {
        let mut dispatcher = ThroughputDispatcher::hybrid(38.0, 10.0, 3).expect("dispatcher");
        let free = [true; 4];
        let mut usage = [0usize; 4];
        for _ in 0..40 {
            let slot = dispatcher
                .pick_slot(&free)
                .expect("pick")
                .expect("free slot");
            usage[slot] += 1;
        }
        assert!(usage.iter().all(|&count| count > 0), "usage={usage:?}");
        assert!(
            usage[0] > usage[1],
            "GPU should absorb more than one CPU slot: {usage:?}"
        );
    }

    #[test]
    fn pick_slot_returns_none_when_all_busy() {
        let mut dispatcher = ThroughputDispatcher::hybrid(30.0, 10.0, 1).expect("dispatcher");
        assert_eq!(dispatcher.pick_slot(&[false, false]).expect("pick"), None);
    }

    #[test]
    fn run_executes_tasks_over_heterogeneous_slots_in_order() {
        let mut dispatcher = ThroughputDispatcher::hybrid(30.0, 10.0, 2).expect("dispatcher");
        let results = dispatcher
            .run((0usize..64).collect::<Vec<_>>(), |slot, task| {
                (task * 2, slot.kind, slot.name.clone())
            })
            .expect("run");
        assert_eq!(results.len(), 64);
        let mut gpu_tasks = 0usize;
        let mut cpu_tasks = 0usize;
        for (index, (value, kind, name)) in results.iter().enumerate() {
            assert_eq!(*value, index * 2);
            match kind {
                SlotKind::Gpu => {
                    gpu_tasks += 1;
                    assert_eq!(name, "gpu0");
                }
                SlotKind::Cpu => {
                    cpu_tasks += 1;
                    assert!(name == "cpu0" || name == "cpu1");
                }
            }
        }
        assert_eq!(gpu_tasks + cpu_tasks, 64);
        assert!(gpu_tasks > 0 && cpu_tasks > 0);
        let completed: u64 = (0..dispatcher.slot_count())
            .filter_map(|index| dispatcher.completed(index))
            .sum();
        assert_eq!(completed, 64);
        assert!(dispatcher
            .run(Vec::<usize>::new(), |_, task| task)
            .expect("empty")
            .is_empty());
    }
}
