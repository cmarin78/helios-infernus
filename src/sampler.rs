//! Greedy (`temperature == 0`) and deterministic seeded sampling.

use crate::error::InferError;

/// SplitMix64-based deterministic PRNG.
#[derive(Debug, Clone)]
pub struct SeedRng {
    state: u64,
}

impl SeedRng {
    /// Create a generator from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        let state = seed ^ 0x9e37_79b9_7f4a_7c15;
        Self {
            state: if state == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                state
            },
        }
    }

    /// Next 64-bit pseudorandom value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `f32` in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        bits as f32 / 16_777_216.0_f32
    }
}

/// Sample the next token from `logits`.
///
/// `temperature == 0.0` selects the greedy argmax (first maximum on ties).
/// A positive temperature performs inverse-temperature softmax sampling using
/// the deterministic `rng`.
pub fn sample_token(
    logits: &[f32],
    temperature: f32,
    rng: &mut SeedRng,
) -> Result<u32, InferError> {
    if logits.is_empty() {
        return Err(InferError::Numerical(
            "cannot sample from empty logits".to_string(),
        ));
    }
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(InferError::InvalidArgument(format!(
            "temperature {temperature} must be finite and non-negative"
        )));
    }
    for (index, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(InferError::Numerical(format!(
                "logit {index} is not finite ({value})"
            )));
        }
    }

    if temperature == 0.0 {
        let mut best_id = 0u32;
        let mut best_value = f32::NEG_INFINITY;
        for (index, &value) in logits.iter().enumerate() {
            if value > best_value {
                best_value = value;
                best_id = index as u32;
            }
        }
        return Ok(best_id);
    }

    let mut max_value = f32::NEG_INFINITY;
    for &value in logits {
        if value > max_value {
            max_value = value;
        }
    }
    let inverse_temperature = 1.0_f32 / temperature;
    let mut total = 0.0_f32;
    for &value in logits {
        total += ((value - max_value) * inverse_temperature).exp();
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(InferError::Numerical(
            "softmax normalization failed".to_string(),
        ));
    }
    let target = rng.next_f32() * total;
    let mut cumulative = 0.0_f32;
    let mut last_id = 0u32;
    for (index, &value) in logits.iter().enumerate() {
        let weight = ((value - max_value) * inverse_temperature).exp();
        cumulative += weight;
        last_id = index as u32;
        if cumulative >= target {
            return Ok(last_id);
        }
    }
    Ok(last_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax_and_first_on_tie() {
        let mut rng = SeedRng::new(1);
        let logits = [-5.0_f32, 2.5, 2.5, -1.0];
        assert_eq!(sample_token(&logits, 0.0, &mut rng).expect("greedy"), 1);
        let logits = [0.0_f32, -1.0, -2.0];
        assert_eq!(sample_token(&logits, 0.0, &mut rng).expect("greedy"), 0);
    }

    #[test]
    fn seeded_sampling_is_deterministic() {
        let logits = [0.1_f32, 0.2, 0.3, 0.4, 0.5];
        let mut a = SeedRng::new(42);
        let mut b = SeedRng::new(42);
        let seq_a: Vec<u32> = (0..32)
            .map(|_| sample_token(&logits, 0.8, &mut a).expect("sample"))
            .collect();
        let seq_b: Vec<u32> = (0..32)
            .map(|_| sample_token(&logits, 0.8, &mut b).expect("sample"))
            .collect();
        assert_eq!(seq_a, seq_b);
        assert!(seq_a.iter().all(|&id| id < logits.len() as u32));
    }

    #[test]
    fn seeded_sampling_respects_peaked_distribution() {
        let logits = [50.0_f32, -50.0, -50.0];
        let mut rng = SeedRng::new(7);
        for _ in 0..16 {
            assert_eq!(sample_token(&logits, 1.0, &mut rng).expect("sample"), 0);
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        let mut rng = SeedRng::new(0);
        assert!(matches!(
            sample_token(&[], 0.0, &mut rng),
            Err(InferError::Numerical(_))
        ));
        assert!(matches!(
            sample_token(&[1.0], -1.0, &mut rng),
            Err(InferError::InvalidArgument(_))
        ));
        assert!(matches!(
            sample_token(&[1.0], f32::NAN, &mut rng),
            Err(InferError::InvalidArgument(_))
        ));
        assert!(matches!(
            sample_token(&[1.0, f32::NAN], 0.0, &mut rng),
            Err(InferError::Numerical(_))
        ));
        assert!(matches!(
            sample_token(&[1.0, f32::INFINITY], 0.0, &mut rng),
            Err(InferError::Numerical(_))
        ));
    }

    #[test]
    fn rng_is_uniform_enough_and_in_range() {
        let mut rng = SeedRng::new(123);
        let mut sum = 0.0_f32;
        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v));
            sum += v;
        }
        let mean = sum / 1000.0;
        assert!((0.45..0.55).contains(&mean), "mean {mean}");
    }
}
