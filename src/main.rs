//! `helios-infer` CLI: `info`, `tokenize`, `generate`, `bench`.

use helios_infer::kv_arena::f32_to_f16;
use helios_infer::quant::{
    dequantize_row, Kernel, QuantType, Q4_K_BLOCK_SIZE, Q4_K_TYPE_SIZE, Q8_0_BLOCK_SIZE,
    Q8_0_TYPE_SIZE,
};
use helios_infer::server::{self, ServeOptions, StdioOptions};
use helios_infer::ternary::{TernaryMatrix, TernaryScale};
use helios_infer::{
    CacheStats, DeviceMode, Engine, EngineOptions, GenerateParams, GpuLayers, InferError, KvQuant,
    SpecParams, DEFAULT_CTX_LIMIT, DEFAULT_VRAM_BUDGET_BYTES,
};
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<(), InferError> {
    let mut args = Vec::new();
    for arg in std::env::args_os().skip(1) {
        let text = arg
            .into_string()
            .map_err(|_| InferError::InvalidArgument("arguments must be valid UTF-8".into()))?;
        args.push(text);
    }
    let Some(command) = args.first().map(String::as_str) else {
        print_usage();
        return Err(InferError::InvalidArgument(
            "missing subcommand (expected serve, stdio, info, tokenize, generate, bench \
             or devices)"
                .to_string(),
        ));
    };
    let rest = &args[1..];
    match command {
        "serve" => cmd_serve(rest),
        "stdio" => cmd_stdio(rest),
        "info" => cmd_info(rest),
        "tokenize" => cmd_tokenize(rest),
        "generate" => cmd_generate(rest),
        "bench" => cmd_bench(rest),
        "devices" => cmd_devices(rest),
        "bench-ternary" => cmd_bench_ternary(rest),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(InferError::InvalidArgument(format!(
            "unknown subcommand `{other}` (expected serve, stdio, info, tokenize, generate, \
             bench, devices or bench-ternary)"
        ))),
    }
}

fn print_usage() {
    println!(
        "helios-infer — zero-dependency GGUF loader and CPU quantized inference

USAGE:
  helios-infer serve <model.gguf> [--host <addr>] [--port <n>] [--prefix-file <path>]
      [--ctx-limit <n>] [--kv-quant q8_0|f16|f32] [--device cpu|vulkan|auto]
      [--gpu-layers <n|auto>] [--gpu-device <idx|substring>]
      [--draft-model <draft.gguf>] [--draft-k <n>] [--draft-device cpu|vulkan|auto]
      [--draft-gpu <idx|substring>]
  helios-infer stdio <model.gguf> [--prefix-file <path>] [--ctx-limit <n>]
      [--kv-quant q8_0|f16|f32] [--device cpu|vulkan|auto] [--gpu-layers <n|auto>]
      [--gpu-device <idx|substring>] [--draft-model <draft.gguf>] [--draft-k <n>]
      [--draft-device cpu|vulkan|auto] [--draft-gpu <idx|substring>]
  helios-infer info <model.gguf>
  helios-infer tokenize <model.gguf> [--prompt <text> | <text>...]
  helios-infer generate <model.gguf> [--prompt <text>] [--max-tokens <n>] [--temp <f>] [--seed <n>]
      [--prefix-file <path>] [--ctx-limit <n>] [--kv-quant q8_0|f16|f32]
      [--device cpu|vulkan|auto] [--gpu-layers <n|auto>] [--gpu-device <idx|substring>]
      [--cache-stats] [--draft-model <draft.gguf>] [--draft-k <n>]
      [--draft-device cpu|vulkan|auto] [--draft-gpu <idx|substring>] [--spec-stats]
  helios-infer bench <model.gguf> [--prompt <text>]... [--max-tokens <n>] [--temp <f>]
      [--seed <n>] [--runs <n>] [--prefix-file <path>] [--ctx-limit <n>]
      [--kv-quant q8_0|f16|f32] [--device cpu|vulkan|auto] [--gpu-layers <n|auto>]
      [--gpu-device <idx|substring>] [--cache-stats] [--draft-model <draft.gguf>]
      [--draft-k <n>] [--draft-device cpu|vulkan|auto] [--draft-gpu <idx|substring>]
      [--spec-stats]
  helios-infer devices
  helios-infer bench-ternary [--runs <n>]

bench-ternary runs the isolated 1.58-bit ternary prototype microbenchmark
against Q8_0 and Q4_K on 4096x4096 and 11008x4096 synthetic matrices
(bytes/weight, ms/matvec, effective GB/s, numerical accuracy).

DEFAULTS:
  serve:    host=127.0.0.1 port=8081 (loopback only unless --host is explicit)
  generate: max-tokens=16 temp=0 seed=42 ctx-limit=4096 kv-quant=f32
            device=cpu gpu-layers=auto
  bench:    max-tokens=32 temp=0 seed=42 runs=3 ctx-limit=4096 kv-quant=f32
            device=cpu gpu-layers=auto
  repeat --prompt in bench to run a prompt suite in one process.
  --device vulkan forces the dlopen Vulkan backend (fails if unavailable);
  --device auto falls back to CPU when Vulkan is unavailable.
  --gpu-layers auto offloads all layers; <N> offloads the first N layers.
  --gpu-device selects a Vulkan physical device for the main engine by index
  or case-insensitive name substring (fails closed on unknown/invalid device).
  --draft-gpu selects a Vulkan physical device for the draft engine; the
  default stays the main device (independent Vulkan contexts per engine).
  devices lists every Vulkan physical device (index, name, type, vendor and
  device-local VRAM) without loading a model.

SPECULATIVE DECODING:
  --draft-model pairs a small draft model with the main target model.
  --draft-k sets the draft burst length (default 4, range 1..=32).
  --draft-device selects the draft backend (default: same as --device).
  --spec-stats prints acceptance telemetry (gamma = accepted / drafted).
  Greedy (--temp 0) output is token-exact against solo decoding.

PREFIX CACHE:
  --prefix-file pins a shared prefix at slot 0. Prompts that do not already
  start with that exact text are treated as variable tails and receive the
  pinned prefix prepended.

LOCAL SERVER:
  serve exposes GET /health, /v1/models, /stats and POST /completion,
  /v1/completions, /v1/chat/completions (JSON or SSE with `stream: true`).
  stdio speaks JSONL on stdin/stdout and opens no sockets (nano-jail !net)."
    );
}

#[derive(Default)]
struct Options {
    positional: Vec<String>,
    prompts: Vec<String>,
    max_tokens: Option<usize>,
    temp: Option<f32>,
    seed: Option<u64>,
    runs: Option<usize>,
    prefix_file: Option<String>,
    ctx_limit: Option<usize>,
    kv_quant: Option<KvQuant>,
    device: Option<DeviceMode>,
    draft_device: Option<DeviceMode>,
    gpu_device: Option<String>,
    draft_gpu: Option<String>,
    gpu_layers: Option<GpuLayers>,
    cache_stats: bool,
    draft_model: Option<String>,
    draft_k: Option<usize>,
    spec_stats: bool,
    host: Option<String>,
    port: Option<u16>,
}

fn flag_value<'a>(
    args: &'a [String],
    index: &mut usize,
    flag: &str,
) -> Result<&'a str, InferError> {
    *index += 1;
    args.get(*index)
        .map(String::as_str)
        .ok_or_else(|| InferError::InvalidArgument(format!("flag `{flag}` requires a value")))
}

fn parse_options(args: &[String]) -> Result<Options, InferError> {
    let mut options = Options::default();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "--prompt" | "-p" => {
                options
                    .prompts
                    .push(flag_value(args, &mut index, arg)?.to_string());
            }
            "--max-tokens" | "-n" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.max_tokens = Some(raw.parse::<usize>().map_err(|_| {
                    InferError::InvalidArgument(format!("invalid --max-tokens `{raw}`"))
                })?);
            }
            "--temp" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.temp =
                    Some(raw.parse::<f32>().map_err(|_| {
                        InferError::InvalidArgument(format!("invalid --temp `{raw}`"))
                    })?);
            }
            "--seed" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.seed =
                    Some(raw.parse::<u64>().map_err(|_| {
                        InferError::InvalidArgument(format!("invalid --seed `{raw}`"))
                    })?);
            }
            "--runs" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.runs =
                    Some(raw.parse::<usize>().map_err(|_| {
                        InferError::InvalidArgument(format!("invalid --runs `{raw}`"))
                    })?);
            }
            "--prefix-file" => {
                options.prefix_file = Some(flag_value(args, &mut index, arg)?.to_string());
            }
            "--ctx-limit" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.ctx_limit = Some(raw.parse::<usize>().map_err(|_| {
                    InferError::InvalidArgument(format!("invalid --ctx-limit `{raw}`"))
                })?);
            }
            "--kv-quant" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.kv_quant = Some(KvQuant::parse(raw)?);
            }
            "--device" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.device = Some(DeviceMode::parse(raw)?);
            }
            "--draft-device" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.draft_device = Some(DeviceMode::parse(raw)?);
            }
            "--gpu-device" => {
                let raw = flag_value(args, &mut index, arg)?;
                let selector = raw.trim();
                if selector.is_empty() {
                    return Err(InferError::InvalidArgument(
                        "--gpu-device must not be empty".to_string(),
                    ));
                }
                options.gpu_device = Some(selector.to_string());
            }
            "--draft-gpu" => {
                let raw = flag_value(args, &mut index, arg)?;
                let selector = raw.trim();
                if selector.is_empty() {
                    return Err(InferError::InvalidArgument(
                        "--draft-gpu must not be empty".to_string(),
                    ));
                }
                options.draft_gpu = Some(selector.to_string());
            }
            "--gpu-layers" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.gpu_layers = Some(GpuLayers::parse(raw)?);
            }
            "--draft-model" => {
                options.draft_model = Some(flag_value(args, &mut index, arg)?.to_string());
            }
            "--draft-k" => {
                let raw = flag_value(args, &mut index, arg)?;
                let k = raw.parse::<usize>().map_err(|_| {
                    InferError::InvalidArgument(format!("invalid --draft-k `{raw}`"))
                })?;
                if k == 0 || k > helios_infer::speculative::MAX_DRAFT_K {
                    return Err(InferError::InvalidArgument(format!(
                        "--draft-k must be between 1 and {}",
                        helios_infer::speculative::MAX_DRAFT_K
                    )));
                }
                options.draft_k = Some(k);
            }
            "--host" => {
                let raw = flag_value(args, &mut index, arg)?;
                if raw.trim().is_empty() {
                    return Err(InferError::InvalidArgument(
                        "--host must not be empty".to_string(),
                    ));
                }
                options.host = Some(raw.to_string());
            }
            "--port" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.port =
                    Some(raw.parse::<u16>().map_err(|_| {
                        InferError::InvalidArgument(format!("invalid --port `{raw}`"))
                    })?);
            }
            "--spec-stats" => options.spec_stats = true,
            "--cache-stats" => options.cache_stats = true,
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            other if other.starts_with('-') => {
                return Err(InferError::InvalidArgument(format!(
                    "unknown flag `{other}`"
                )));
            }
            other => options.positional.push(other.to_string()),
        }
        index += 1;
    }
    Ok(options)
}

fn model_path(args: &[String]) -> Result<&str, InferError> {
    args.first()
        .map(String::as_str)
        .ok_or_else(|| InferError::InvalidArgument("missing model path".to_string()))
}

fn resolve_prompts(
    options: &Options,
    default_prompt: Option<&str>,
) -> Result<Vec<String>, InferError> {
    if !options.prompts.is_empty() && !options.positional.is_empty() {
        return Err(InferError::InvalidArgument(
            "provide the prompt either with --prompt or positionally, not both".to_string(),
        ));
    }
    if !options.prompts.is_empty() {
        return Ok(options.prompts.clone());
    }
    if !options.positional.is_empty() {
        return Ok(vec![options.positional.join(" ")]);
    }
    match default_prompt {
        Some(prompt) => Ok(vec![prompt.to_string()]),
        None => Err(InferError::InvalidArgument("missing prompt".to_string())),
    }
}

fn resolve_prompt(options: &Options, default_prompt: Option<&str>) -> Result<String, InferError> {
    let mut prompts = resolve_prompts(options, default_prompt)?;
    if prompts.len() != 1 {
        return Err(InferError::InvalidArgument(
            "generate accepts exactly one prompt".to_string(),
        ));
    }
    Ok(prompts.remove(0))
}

fn read_prefix_file(options: &Options) -> Result<Option<String>, InferError> {
    match &options.prefix_file {
        None => Ok(None),
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|error| InferError::Io {
                path: path.clone(),
                message: error.to_string(),
            })?;
            Ok(Some(text))
        }
    }
}

fn main_device_mode(options: &Options) -> DeviceMode {
    if options.gpu_device.is_some() {
        DeviceMode::Vulkan
    } else {
        options.device.unwrap_or_default()
    }
}

fn draft_device_mode(options: &Options) -> DeviceMode {
    if options.draft_gpu.is_some() {
        DeviceMode::Vulkan
    } else {
        options
            .draft_device
            .unwrap_or_else(|| main_device_mode(options))
    }
}

fn open_engine(
    model: &str,
    options: &Options,
    prefix_text: Option<&str>,
) -> Result<(Engine, Option<usize>), InferError> {
    let engine_options = EngineOptions {
        ctx_limit: options.ctx_limit.unwrap_or(DEFAULT_CTX_LIMIT),
        kv_quant: options.kv_quant.unwrap_or_default(),
        device: main_device_mode(options),
        gpu_layers: options.gpu_layers.unwrap_or_default(),
        vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
        gpu_device: options.gpu_device.clone(),
    };
    let engine = Engine::open_with_options(model, engine_options)?;
    let pinned = match prefix_text {
        Some(text) => Some(engine.pin_prefix(text)?),
        None => None,
    };
    Ok((engine, pinned))
}

fn open_draft_engine(
    model: &str,
    options: &Options,
    prefix_text: Option<&str>,
) -> Result<(Engine, Option<usize>), InferError> {
    let device = draft_device_mode(options);
    let gpu_device = match (&options.draft_gpu, device) {
        (Some(selector), _) => Some(selector.clone()),
        (None, DeviceMode::Cpu) => None,
        (None, _) => options.gpu_device.clone(),
    };
    let engine_options = EngineOptions {
        ctx_limit: options.ctx_limit.unwrap_or(DEFAULT_CTX_LIMIT),
        kv_quant: options.kv_quant.unwrap_or_default(),
        device,
        gpu_layers: options.gpu_layers.unwrap_or_default(),
        vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
        gpu_device,
    };
    let engine = Engine::open_with_options(model, engine_options)?;
    let pinned = match prefix_text {
        Some(text) => Some(engine.pin_prefix(text)?),
        None => None,
    };
    Ok((engine, pinned))
}

fn validate_spec_flags(options: &Options) -> Result<(), InferError> {
    if options.draft_k.is_some() && options.draft_model.is_none() {
        return Err(InferError::InvalidArgument(
            "--draft-k requires --draft-model".to_string(),
        ));
    }
    if options.draft_device.is_some() && options.draft_model.is_none() {
        return Err(InferError::InvalidArgument(
            "--draft-device requires --draft-model".to_string(),
        ));
    }
    if options.draft_gpu.is_some() && options.draft_model.is_none() {
        return Err(InferError::InvalidArgument(
            "--draft-gpu requires --draft-model".to_string(),
        ));
    }
    if options.gpu_device.is_some() && options.device == Some(DeviceMode::Cpu) {
        return Err(InferError::InvalidArgument(
            "--gpu-device conflicts with --device cpu".to_string(),
        ));
    }
    if options.draft_gpu.is_some() && options.draft_device == Some(DeviceMode::Cpu) {
        return Err(InferError::InvalidArgument(
            "--draft-gpu conflicts with --draft-device cpu".to_string(),
        ));
    }
    if options.spec_stats && options.draft_model.is_none() {
        return Err(InferError::InvalidArgument(
            "--spec-stats requires --draft-model".to_string(),
        ));
    }
    Ok(())
}

fn spec_params_for(options: &Options) -> SpecParams {
    SpecParams {
        draft_k: options.draft_k.unwrap_or(SpecParams::default().draft_k),
        ..SpecParams::default()
    }
}

fn apply_pinned_prefix(prompt: String, prefix_text: Option<&str>) -> String {
    match prefix_text {
        Some(prefix) if !prompt.starts_with(prefix) => format!("{prefix}{prompt}"),
        _ => prompt,
    }
}

fn format_cache_stats(engine: &Engine, stats: &CacheStats) -> String {
    format!(
        "cache_stats: kv_quant={} ctx_limit={} requests={} hits={} reused_tokens={} \
         prompt_tokens={} token_hit_rate={:.4} request_hit_rate={:.4} evictions={} \
         resident_kv_bytes={} budget_bytes={} resident_pages={} free_pages={}",
        engine.kv_quant().name(),
        engine.ctx_limit(),
        stats.requests,
        stats.hits,
        stats.reused_tokens,
        stats.prompt_tokens,
        stats.token_hit_rate(),
        stats.request_hit_rate(),
        stats.evictions,
        stats.resident_bytes,
        stats.budget_bytes,
        stats.resident_pages,
        stats.free_pages,
    )
}

fn cmd_devices(args: &[String]) -> Result<(), InferError> {
    if !args.is_empty() {
        return Err(InferError::InvalidArgument(
            "devices takes no arguments".to_string(),
        ));
    }
    let devices = helios_infer::vulkan::probe_devices()?;
    println!("devices: {}", devices.len());
    for device in &devices {
        println!("device {}:", device.index);
        println!("  name: {}", device.name);
        println!("  type: {}", device.device_type_name());
        println!("  vendor_id: 0x{:04x}", device.vendor_id);
        println!("  device_id: 0x{:04x}", device.device_id);
        println!(
            "  compute_queue_family: {}",
            device
                .compute_queue_family
                .map(|family| family.to_string())
                .unwrap_or_else(|| "none".to_string())
        );
        println!("  software: {}", device.is_software);
        println!(
            "  vram_total_mib: {}",
            device.total_device_local_bytes / (1024 * 1024)
        );
        println!("  vram_total_bytes: {}", device.total_device_local_bytes);
    }
    Ok(())
}

fn cmd_info(args: &[String]) -> Result<(), InferError> {
    let model = model_path(args)?;
    if args.len() != 1 {
        return Err(InferError::InvalidArgument(
            "info takes exactly one model path".to_string(),
        ));
    }
    let engine = Engine::open(model)?;
    let info = engine.info();
    println!("path: {}", info.path);
    println!("file_size: {}", info.file_size);
    println!("gguf_version: {}", info.gguf_version);
    println!("architecture: {}", info.architecture);
    if let Some(name) = &info.name {
        println!("name: {name}");
    }
    if let Some(file_type) = info.file_type {
        println!("file_type: {file_type}");
    }
    println!("layers: {}", info.layers);
    println!("context_length: {}", info.context_length);
    println!("embedding_length: {}", info.embedding_length);
    println!("feed_forward_length: {}", info.feed_forward_length);
    println!("heads: {}", info.heads);
    println!("heads_kv: {}", info.heads_kv);
    println!("head_dim: {}", info.head_dim);
    println!("rope_freq_base: {}", info.rope_theta);
    println!("rms_epsilon: {}", info.rms_eps);
    println!("vocab_size: {}", info.vocab_size);
    println!("tensors: {}", info.tensor_count);
    let types: Vec<String> = info
        .tensor_type_counts
        .iter()
        .map(|(name, count)| format!("{name}={count}"))
        .collect();
    println!("tensor_types: {}", types.join(", "));
    Ok(())
}

fn cmd_tokenize(args: &[String]) -> Result<(), InferError> {
    let model = model_path(args)?;
    let options = parse_options(&args[1..])?;
    let text = resolve_prompt(&options, None)?;
    if options.max_tokens.is_some()
        || options.temp.is_some()
        || options.seed.is_some()
        || options.runs.is_some()
        || options.prefix_file.is_some()
        || options.ctx_limit.is_some()
        || options.kv_quant.is_some()
        || options.device.is_some()
        || options.draft_device.is_some()
        || options.gpu_device.is_some()
        || options.draft_gpu.is_some()
        || options.gpu_layers.is_some()
        || options.cache_stats
        || options.draft_model.is_some()
        || options.draft_k.is_some()
        || options.spec_stats
        || options.host.is_some()
        || options.port.is_some()
    {
        return Err(InferError::InvalidArgument(
            "tokenize accepts only --prompt".to_string(),
        ));
    }
    let engine = Engine::open(model)?;
    let ids = engine.tokenize(&text)?;
    println!("tokens: {}", ids.len());
    for id in &ids {
        let preview = engine.tokenizer().token_text(*id).unwrap_or("?");
        println!("{id}\t{preview:?}");
    }
    Ok(())
}

fn cmd_generate(args: &[String]) -> Result<(), InferError> {
    let model = model_path(args)?;
    let options = parse_options(&args[1..])?;
    if options.runs.is_some() {
        return Err(InferError::InvalidArgument(
            "generate does not accept --runs".to_string(),
        ));
    }
    if options.host.is_some() || options.port.is_some() {
        return Err(InferError::InvalidArgument(
            "--host/--port are only valid for serve".to_string(),
        ));
    }
    validate_spec_flags(&options)?;
    let prefix_text = read_prefix_file(&options)?;
    let prompt = apply_pinned_prefix(resolve_prompt(&options, None)?, prefix_text.as_deref());
    let params = GenerateParams {
        max_tokens: options.max_tokens.unwrap_or(16),
        temperature: options.temp.unwrap_or(0.0),
        seed: options.seed.unwrap_or(42),
    };
    let (engine, _pinned) = open_engine(model, &options, prefix_text.as_deref())?;
    let draft = match &options.draft_model {
        Some(draft_model) => Some(open_draft_engine(
            draft_model,
            &options,
            prefix_text.as_deref(),
        )?),
        None => None,
    };

    let stdout = io::stdout();
    let mut out = stdout.lock();
    let _ = write!(out, "{prompt}");
    let _ = out.flush();
    let result = match &draft {
        Some((draft_engine, _pinned_draft)) => {
            let spec_params = spec_params_for(&options);
            engine.generate_speculative(draft_engine, &prompt, &params, &spec_params, |piece| {
                let _ = write!(out, "{piece}");
                let _ = out.flush();
            })?
        }
        None => engine.generate(&prompt, &params, |piece| {
            let _ = write!(out, "{piece}");
            let _ = out.flush();
        })?,
    };
    let _ = writeln!(out);
    let _ = out.flush();

    eprintln!(
        "stats: prompt_tokens={} generated_tokens={} prefill_ms={:.3} decode_ms={:.3} \
         tok_per_s={:.3} prefix_reused_tokens={} prefix_hit={}",
        result.prompt_tokens,
        result.tokens.len(),
        result.prefill.as_secs_f64() * 1000.0,
        result.decode.as_secs_f64() * 1000.0,
        result.tokens_per_second(),
        result.prefix_reused_tokens,
        result.prefix_hit,
    );
    if let Some(draft) = &options.draft_model {
        eprintln!("draft_model: {draft}");
    }
    if options.spec_stats {
        if let Some(stats) = &result.spec {
            eprintln!("spec_stats: {}", stats.summary());
        }
    }
    if options.cache_stats {
        let stats = engine.cache_stats();
        eprintln!("{}", format_cache_stats(&engine, &stats));
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), InferError> {
    let model = model_path(args)?;
    let options = parse_options(&args[1..])?;
    if !options.positional.is_empty() {
        return Err(InferError::InvalidArgument(
            "serve does not accept positional arguments".to_string(),
        ));
    }
    if options.runs.is_some() {
        return Err(InferError::InvalidArgument(
            "serve does not accept --runs".to_string(),
        ));
    }
    validate_spec_flags(&options)?;
    let prefix_text = read_prefix_file(&options)?;
    let (engine, pinned_tokens) = open_engine(model, &options, prefix_text.as_deref())?;
    let draft = match &options.draft_model {
        Some(draft_model) => {
            Some(open_draft_engine(draft_model, &options, prefix_text.as_deref())?.0)
        }
        None => None,
    };
    let host = options
        .host
        .clone()
        .unwrap_or_else(|| server::DEFAULT_HOST.to_string());
    let port = options.port.unwrap_or(server::DEFAULT_PORT);
    let serve_options = ServeOptions {
        host,
        port,
        prefix_text,
        pinned_tokens,
        draft_k: spec_params_for(&options).draft_k,
    };
    server::serve(engine, draft, serve_options)
}

fn cmd_stdio(args: &[String]) -> Result<(), InferError> {
    let model = model_path(args)?;
    let options = parse_options(&args[1..])?;
    if !options.positional.is_empty() {
        return Err(InferError::InvalidArgument(
            "stdio does not accept positional arguments".to_string(),
        ));
    }
    if options.runs.is_some() {
        return Err(InferError::InvalidArgument(
            "stdio does not accept --runs".to_string(),
        ));
    }
    if options.host.is_some() || options.port.is_some() {
        return Err(InferError::InvalidArgument(
            "stdio does not accept --host/--port (no sockets are opened)".to_string(),
        ));
    }
    validate_spec_flags(&options)?;
    let prefix_text = read_prefix_file(&options)?;
    let (engine, pinned_tokens) = open_engine(model, &options, prefix_text.as_deref())?;
    let draft = match &options.draft_model {
        Some(draft_model) => {
            Some(open_draft_engine(draft_model, &options, prefix_text.as_deref())?.0)
        }
        None => None,
    };
    let stdio_options = StdioOptions {
        prefix_text,
        pinned_tokens,
        draft_k: spec_params_for(&options).draft_k,
    };
    server::stdio(engine, draft, stdio_options)
}

fn cmd_bench(args: &[String]) -> Result<(), InferError> {
    let model = model_path(args)?;
    let options = parse_options(&args[1..])?;
    if options.host.is_some() || options.port.is_some() {
        return Err(InferError::InvalidArgument(
            "--host/--port are only valid for serve".to_string(),
        ));
    }
    validate_spec_flags(&options)?;
    let prefix_text = read_prefix_file(&options)?;
    let prompts: Vec<String> = resolve_prompts(&options, Some("The capital of France is"))?
        .into_iter()
        .map(|prompt| apply_pinned_prefix(prompt, prefix_text.as_deref()))
        .collect();
    let max_tokens = options.max_tokens.unwrap_or(32);
    let runs = options.runs.unwrap_or(3);
    if runs == 0 {
        return Err(InferError::InvalidArgument(
            "--runs must be greater than zero".to_string(),
        ));
    }
    let params = GenerateParams {
        max_tokens,
        temperature: options.temp.unwrap_or(0.0),
        seed: options.seed.unwrap_or(42),
    };

    let load_start = Instant::now();
    let (engine, pinned_tokens) = open_engine(model, &options, prefix_text.as_deref())?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let draft_load_start = Instant::now();
    let draft = match &options.draft_model {
        Some(draft_model) => Some(open_draft_engine(
            draft_model,
            &options,
            prefix_text.as_deref(),
        )?),
        None => None,
    };
    let draft_load_ms = draft_load_start.elapsed().as_secs_f64() * 1000.0;
    println!("model: {model}");
    println!("load_ms: {load_ms:.3}");
    if let Some(draft_model) = &options.draft_model {
        println!("draft_model: {draft_model}");
        println!("draft_load_ms: {draft_load_ms:.3}");
    }
    if let Some((draft_engine, _)) = &draft {
        if draft_engine.model().gpu_layers() > 0 {
            println!("draft_device: vulkan");
            if let Some(name) = draft_engine.model().gpu_device_name() {
                println!("draft_gpu_device: {name}");
            }
            println!(
                "draft_gpu_layers: {}/{}",
                draft_engine.model().gpu_layers(),
                draft_engine.config().n_layers
            );
            if let Some(bytes) = draft_engine.model().gpu_allocated_bytes() {
                println!("draft_vram_allocated_bytes: {bytes}");
            }
            if let Some(budget) = draft_engine.model().gpu_budget_bytes() {
                println!("draft_vram_budget_bytes: {budget}");
            }
        } else {
            println!("draft_device: cpu");
        }
    }
    let gpu_layers = engine.model().gpu_layers();
    if gpu_layers > 0 {
        println!("device: vulkan");
        if let Some(name) = engine.model().gpu_device_name() {
            println!("gpu_device: {name}");
        }
        println!("gpu_layers: {gpu_layers}/{}", engine.config().n_layers);
        if let Some(bytes) = engine.model().gpu_allocated_bytes() {
            println!("vram_allocated_bytes: {bytes}");
        }
        if let Some(budget) = engine.model().gpu_budget_bytes() {
            println!("vram_budget_bytes: {budget}");
        }
    } else {
        println!("device: cpu");
        if let Some(note) = engine.backend_note() {
            println!("backend_note: {note}");
        }
    }
    println!("kv_quant: {}", engine.kv_quant().name());
    println!("ctx_limit: {}", engine.ctx_limit());
    if let Some(path) = &options.prefix_file {
        println!("prefix_file: {path}");
    }
    if let Some(tokens) = pinned_tokens {
        println!("pinned_prefix_tokens: {tokens}");
    }

    let mut rates = Vec::new();
    let mut gammas = Vec::new();
    let spec_params = spec_params_for(&options);
    for run in 1..=runs {
        for (prompt_index, prompt) in prompts.iter().enumerate() {
            let result = match &draft {
                Some((draft_engine, _pinned_draft)) => engine.generate_speculative(
                    draft_engine,
                    prompt,
                    &params,
                    &spec_params,
                    |_| {},
                )?,
                None => engine.generate(prompt, &params, |_| {})?,
            };
            let rate = result.tokens_per_second();
            rates.push(rate);
            if let Some(stats) = &result.spec {
                gammas.push(stats.gamma());
            }
            let spec_suffix = match &result.spec {
                Some(stats) => format!(
                    " spec_gamma={:.4} spec_final_k={} spec_fallback={}",
                    stats.gamma(),
                    stats.final_k,
                    stats.fallback
                ),
                None => String::new(),
            };
            if prompts.len() == 1 {
                println!(
                    "run {run}: prompt_tokens={} generated_tokens={} prefill_ms={:.3} \
                     decode_ms={:.3} tok_per_s={:.3} prefix_reused_tokens={} prefix_hit={}{}",
                    result.prompt_tokens,
                    result.tokens.len(),
                    result.prefill.as_secs_f64() * 1000.0,
                    result.decode.as_secs_f64() * 1000.0,
                    rate,
                    result.prefix_reused_tokens,
                    result.prefix_hit,
                    spec_suffix
                );
            } else {
                println!(
                    "run {run} prompt {}/{}: prompt_tokens={} generated_tokens={} \
                     prefill_ms={:.3} decode_ms={:.3} tok_per_s={:.3} \
                     prefix_reused_tokens={} prefix_hit={}{}",
                    prompt_index + 1,
                    prompts.len(),
                    result.prompt_tokens,
                    result.tokens.len(),
                    result.prefill.as_secs_f64() * 1000.0,
                    result.decode.as_secs_f64() * 1000.0,
                    rate,
                    result.prefix_reused_tokens,
                    result.prefix_hit,
                    spec_suffix
                );
            }
            if options.spec_stats {
                if let Some(stats) = &result.spec {
                    println!("spec_stats: {}", stats.summary());
                }
            }
        }
    }
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    println!("mean_tok_per_s: {mean:.3}");
    if !gammas.is_empty() {
        let mean_gamma = gammas.iter().sum::<f64>() / gammas.len() as f64;
        println!("mean_spec_gamma: {mean_gamma:.4}");
    }
    if options.cache_stats {
        let stats = engine.cache_stats();
        println!("{}", format_cache_stats(&engine, &stats));
    }
    if let Some(rss) = peak_rss_kib() {
        println!("peak_rss_kib: {rss}");
    }
    if let Some(barriers) = engine.model().gpu_last_compute_barriers() {
        println!("compute_barriers_last_token: {barriers}");
    }
    Ok(())
}

/// Deterministic synthetic dense weights in `[-1, 1]` for the ternary bench.
fn synthetic_dense(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let count = rows * cols;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = (state >> 40) as f32 / 16_777_216.0_f32;
        out.push(unit * 2.0_f32 - 1.0_f32);
    }
    out
}

fn synthetic_activation(cols: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(cols);
    for _ in 0..cols {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = (state >> 40) as f32 / 16_777_216.0_f32;
        out.push(unit * 2.0_f32 - 1.0_f32);
    }
    out
}

fn quantize_q8_0_synthetic(weights: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks = cols / Q8_0_BLOCK_SIZE;
    let mut out = Vec::with_capacity(rows * blocks * Q8_0_TYPE_SIZE);
    for row in 0..rows {
        for block in 0..blocks {
            let start = row * cols + block * Q8_0_BLOCK_SIZE;
            let src = &weights[start..start + Q8_0_BLOCK_SIZE];
            let mut absmax = 0.0_f32;
            for &value in src {
                absmax = absmax.max(value.abs());
            }
            let scale = if absmax > 0.0_f32 {
                absmax / 127.0_f32
            } else {
                0.0
            };
            out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
            for &value in src {
                let quant = if scale > 0.0_f32 {
                    (value / scale).round().clamp(-127.0_f32, 127.0_f32) as i8
                } else {
                    0
                };
                out.push(quant as u8);
            }
        }
    }
    out
}

fn quantize_q4_k_synthetic(weights: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    let blocks = cols / Q4_K_BLOCK_SIZE;
    let mut out = Vec::with_capacity(rows * blocks * Q4_K_TYPE_SIZE);
    for row in 0..rows {
        for block in 0..blocks {
            let base = row * cols + block * Q4_K_BLOCK_SIZE;
            let mut sub_scales = [0.0_f32; 8];
            let mut sub_mins = [0.0_f32; 8];
            for sub in 0..8 {
                let group = sub / 2;
                let half = sub % 2;
                let start = base + group * 64 + half * 32;
                let mut lo = f32::MAX;
                let mut hi = f32::MIN;
                for i in 0..32 {
                    let value = weights[start + i];
                    lo = lo.min(value);
                    hi = hi.max(value);
                }
                sub_mins[sub] = lo;
                sub_scales[sub] = (hi - lo) / 15.0_f32;
            }
            let max_scale = sub_scales.iter().fold(0.0_f32, |acc, &v| acc.max(v));
            let max_min = sub_mins.iter().fold(0.0_f32, |acc, &v| acc.max(-v));
            let d = if max_scale > 0.0_f32 {
                max_scale / 63.0_f32
            } else {
                0.0
            };
            let dmin = if max_min > 0.0_f32 {
                max_min / 63.0_f32
            } else {
                0.0
            };
            let mut quants = [[0u8; 32]; 8];
            let mut scales = [0u8; 8];
            let mut mins = [0u8; 8];
            for sub in 0..8 {
                scales[sub] = if d > 0.0_f32 {
                    (sub_scales[sub] / d).round().clamp(0.0_f32, 63.0_f32) as u8
                } else {
                    0
                };
                mins[sub] = if dmin > 0.0_f32 {
                    ((-sub_mins[sub]).max(0.0_f32) / dmin)
                        .round()
                        .clamp(0.0_f32, 63.0_f32) as u8
                } else {
                    0
                };
                let scale_term = d * f32::from(scales[sub]);
                let min_term = dmin * f32::from(mins[sub]);
                let group = sub / 2;
                let half = sub % 2;
                let start = base + group * 64 + half * 32;
                for i in 0..32 {
                    let value = weights[start + i];
                    quants[sub][i] = if scale_term > 0.0_f32 {
                        ((value + min_term) / scale_term)
                            .round()
                            .clamp(0.0_f32, 15.0_f32) as u8
                    } else {
                        0
                    };
                }
            }
            out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
            out.extend_from_slice(&f32_to_f16(dmin).to_le_bytes());
            let mut packed_scales = [0u8; 12];
            for j in 0..4 {
                packed_scales[j] = (scales[j] & 0x3f) | (((scales[j + 4] >> 4) & 3) << 6);
                packed_scales[j + 4] = (mins[j] & 0x3f) | (((mins[j + 4] >> 4) & 3) << 6);
                packed_scales[j + 8] = (scales[j + 4] & 0x0f) | ((mins[j + 4] & 0x0f) << 4);
            }
            out.extend_from_slice(&packed_scales);
            for group in 0..4 {
                for (lo, hi) in quants[group * 2].iter().zip(quants[group * 2 + 1].iter()) {
                    out.push((lo & 0x0f) | ((hi & 0x0f) << 4));
                }
            }
        }
    }
    out
}

fn reference_dot(weights: &[f32], x: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (a, b) in weights.iter().zip(x.iter()) {
        sum += *a * *b;
    }
    sum
}

fn dense_matvec_reference(weights: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut y = Vec::with_capacity(rows);
    for row in 0..rows {
        y.push(reference_dot(&weights[row * cols..(row + 1) * cols], x));
    }
    y
}

fn quantized_errors(
    ty: QuantType,
    packed: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &[f32],
    dense: &[f32],
) -> Result<(f32, f32), InferError> {
    let row_bytes = ty
        .row_bytes(cols)
        .ok_or_else(|| InferError::InvalidTensor("bench shape misaligned".to_string()))?;
    let mut dequantized = vec![0.0_f32; cols];
    let mut err_ref = 0.0_f32;
    let mut err_dense = 0.0_f32;
    for row in 0..rows {
        dequantize_row(
            ty,
            &packed[row * row_bytes..(row + 1) * row_bytes],
            &mut dequantized,
        )?;
        let reference = reference_dot(&dequantized, x);
        err_ref = err_ref.max((y[row] - reference).abs());
        err_dense = err_dense.max((y[row] - dense[row]).abs());
    }
    Ok((err_ref, err_dense))
}

fn ternary_errors(
    matrix: &TernaryMatrix,
    x: &[f32],
    y: &[f32],
    dense: &[f32],
) -> Result<(f32, f32), InferError> {
    let mut dequantized = vec![0.0_f32; matrix.cols()];
    let mut err_ref = 0.0_f32;
    let mut err_dense = 0.0_f32;
    for row in 0..matrix.rows() {
        matrix.dequantize_row(row, &mut dequantized)?;
        let reference = reference_dot(&dequantized, x);
        err_ref = err_ref.max((y[row] - reference).abs());
        err_dense = err_dense.max((y[row] - dense[row]).abs());
    }
    Ok((err_ref, err_dense))
}

fn time_best_ms(
    runs: usize,
    mut op: impl FnMut() -> Result<(), InferError>,
) -> Result<f64, InferError> {
    op()?;
    let mut best = f64::MAX;
    for _ in 0..runs.max(1) {
        let start = Instant::now();
        op()?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
        }
    }
    Ok(best)
}

fn relative_l2(y: &[f32], dense: &[f32]) -> f32 {
    let mut diff = 0.0_f32;
    let mut norm = 0.0_f32;
    for (a, b) in y.iter().zip(dense.iter()) {
        let d = a - b;
        diff += d * d;
        norm += b * b;
    }
    if norm > 0.0_f32 {
        (diff / norm).sqrt()
    } else if diff > 0.0_f32 {
        f32::INFINITY
    } else {
        0.0_f32
    }
}

#[allow(clippy::too_many_arguments)]
fn print_bench_row(
    name: &str,
    scale: &str,
    bytes_per_weight: f32,
    bytes: usize,
    ms: f64,
    err_ref: f32,
    err_dense: f32,
    rel_l2: f32,
) {
    let gbs = if ms > 0.0 {
        bytes as f64 / (ms * 1.0e6)
    } else {
        0.0
    };
    println!(
        "{name:<22} {scale:<6} {bytes_per_weight:>12.4} {:<10.2} {ms:>10.3} {gbs:>8.1} {err_ref:>19.6} {err_dense:>12.4} {rel_l2:>12.4}",
        bytes as f64 / 1.0e6,
    );
}

fn cmd_bench_ternary(args: &[String]) -> Result<(), InferError> {
    let mut runs = 3usize;
    let mut index = 0usize;
    while index < args.len() {
        match args[index].as_str() {
            "--runs" => {
                let raw = flag_value(args, &mut index, "--runs")?;
                runs = raw
                    .parse::<usize>()
                    .map_err(|_| InferError::InvalidArgument(format!("invalid --runs `{raw}`")))?;
                if runs == 0 {
                    return Err(InferError::InvalidArgument(
                        "--runs must be greater than zero".to_string(),
                    ));
                }
            }
            other => {
                return Err(InferError::InvalidArgument(format!(
                    "unknown bench-ternary argument `{other}`"
                )));
            }
        }
        index += 1;
    }
    let kernel = Kernel::detect();
    let avx2_available = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    println!("kernel: avx2={avx2_available} runs={runs}");
    println!(
        "ternary footprint: f16 scale = {:.6} B/weight, f32 scale = {:.6} B/weight",
        54.0_f32 / 256.0,
        56.0_f32 / 256.0
    );
    for (rows, cols) in [(4096usize, 4096usize), (11008, 4096)] {
        println!("shape: {rows}x{cols} (cols={cols}, rows={rows})");
        println!(
            "{:<22} {:<6} {:>12} {:<10} {:>10} {:>8} {:>19} {:>12} {:>12}",
            "format",
            "scale",
            "bytes/weight",
            "bytes_MB",
            "ms/matvec",
            "GB/s",
            "err_vs_quant_ref",
            "err_vs_dense",
            "rel_l2_dense"
        );
        let weights = synthetic_dense(rows, cols, 0x5eed_1234);
        let x = synthetic_activation(cols, 0xfeed_beef);
        let dense = dense_matvec_reference(&weights, rows, cols, &x);

        // Q8_0
        let q8 = quantize_q8_0_synthetic(&weights, rows, cols);
        let mut y = vec![0.0_f32; rows];
        let ms = time_best_ms(runs, || {
            kernel.matvec(QuantType::Q8_0, rows, cols, &q8, &x, &mut y)
        })?;
        let (err_ref, err_dense) =
            quantized_errors(QuantType::Q8_0, &q8, rows, cols, &x, &y, &dense)?;
        let bpb = QuantType::Q8_0.type_size() as f32 / QuantType::Q8_0.block_size() as f32;
        print_bench_row(
            "Q8_0_avx2",
            "-",
            bpb,
            q8.len(),
            ms,
            err_ref,
            err_dense,
            relative_l2(&y, &dense),
        );

        // Q4_K
        let q4 = quantize_q4_k_synthetic(&weights, rows, cols);
        let ms = time_best_ms(runs, || {
            kernel.matvec(QuantType::Q4K, rows, cols, &q4, &x, &mut y)
        })?;
        let (err_ref, err_dense) =
            quantized_errors(QuantType::Q4K, &q4, rows, cols, &x, &y, &dense)?;
        let bpb = QuantType::Q4K.type_size() as f32 / QuantType::Q4K.block_size() as f32;
        print_bench_row(
            "Q4_K_avx2",
            "-",
            bpb,
            q4.len(),
            ms,
            err_ref,
            err_dense,
            relative_l2(&y, &dense),
        );

        // 1.58-bit ternary (f16 block scale)
        let ternary = TernaryMatrix::from_dense(&weights, rows, cols, TernaryScale::F16)?;
        let mut y_ternary = vec![0.0_f32; rows];
        let ms = time_best_ms(runs, || ternary.matvec_scalar(&x, &mut y_ternary))?;
        let (err_ref, err_dense) = ternary_errors(&ternary, &x, &y_ternary, &dense)?;
        print_bench_row(
            "ternary_1.58_scalar",
            "f16",
            ternary.bytes_per_weight(),
            ternary.packed_len(),
            ms,
            err_ref,
            err_dense,
            relative_l2(&y_ternary, &dense),
        );
        if avx2_available {
            let ms = time_best_ms(runs, || ternary.matvec_avx2(&x, &mut y_ternary))?;
            let (err_ref, err_dense) = ternary_errors(&ternary, &x, &y_ternary, &dense)?;
            print_bench_row(
                "ternary_1.58_avx2",
                "f16",
                ternary.bytes_per_weight(),
                ternary.packed_len(),
                ms,
                err_ref,
                err_dense,
                relative_l2(&y_ternary, &dense),
            );
        } else {
            println!("ternary_1.58_avx2      unavailable (host lacks AVX2)");
        }
    }
    Ok(())
}

fn peak_rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let value = rest.split_whitespace().next()?;
            return value.parse::<u64>().ok();
        }
    }
    None
}
