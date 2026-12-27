//! `helios-infer` CLI: `info`, `tokenize`, `generate`, `bench`.

use helios_infer::{
    CacheStats, DeviceMode, Engine, EngineOptions, GenerateParams, GpuLayers, InferError, KvQuant,
    DEFAULT_CTX_LIMIT, DEFAULT_VRAM_BUDGET_BYTES,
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
            "missing subcommand (expected info, tokenize, generate or bench)".to_string(),
        ));
    };
    let rest = &args[1..];
    match command {
        "info" => cmd_info(rest),
        "tokenize" => cmd_tokenize(rest),
        "generate" => cmd_generate(rest),
        "bench" => cmd_bench(rest),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(InferError::InvalidArgument(format!(
            "unknown subcommand `{other}` (expected info, tokenize, generate or bench)"
        ))),
    }
}

fn print_usage() {
    println!(
        "helios-infer — zero-dependency GGUF loader and CPU quantized inference

USAGE:
  helios-infer info <model.gguf>
  helios-infer tokenize <model.gguf> [--prompt <text> | <text>...]
  helios-infer generate <model.gguf> [--prompt <text>] [--max-tokens <n>] [--temp <f>] [--seed <n>]
      [--prefix-file <path>] [--ctx-limit <n>] [--kv-quant q8_0|f16|f32]
      [--device cpu|vulkan|auto] [--gpu-layers <n|auto>] [--cache-stats]
  helios-infer bench <model.gguf> [--prompt <text>]... [--max-tokens <n>] [--temp <f>]
      [--seed <n>] [--runs <n>] [--prefix-file <path>] [--ctx-limit <n>]
      [--kv-quant q8_0|f16|f32] [--device cpu|vulkan|auto] [--gpu-layers <n|auto>]
      [--cache-stats]

DEFAULTS:
  generate: max-tokens=16 temp=0 seed=42 ctx-limit=4096 kv-quant=f32
            device=cpu gpu-layers=auto
  bench:    max-tokens=32 temp=0 seed=42 runs=3 ctx-limit=4096 kv-quant=f32
            device=cpu gpu-layers=auto
  repeat --prompt in bench to run a prompt suite in one process.
  --device vulkan forces the dlopen Vulkan backend (fails if unavailable);
  --device auto falls back to CPU when Vulkan is unavailable.
  --gpu-layers auto offloads all layers; <N> offloads the first N layers.

PREFIX CACHE:
  --prefix-file pins a shared prefix at slot 0. Prompts that do not already
  start with that exact text are treated as variable tails and receive the
  pinned prefix prepended."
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
    gpu_layers: Option<GpuLayers>,
    cache_stats: bool,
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
            "--gpu-layers" => {
                let raw = flag_value(args, &mut index, arg)?;
                options.gpu_layers = Some(GpuLayers::parse(raw)?);
            }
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

fn open_engine(
    model: &str,
    options: &Options,
    prefix_text: Option<&str>,
) -> Result<(Engine, Option<usize>), InferError> {
    let engine_options = EngineOptions {
        ctx_limit: options.ctx_limit.unwrap_or(DEFAULT_CTX_LIMIT),
        kv_quant: options.kv_quant.unwrap_or_default(),
        device: options.device.unwrap_or_default(),
        gpu_layers: options.gpu_layers.unwrap_or_default(),
        vram_budget_bytes: DEFAULT_VRAM_BUDGET_BYTES,
    };
    let engine = Engine::open_with_options(model, engine_options)?;
    let pinned = match prefix_text {
        Some(text) => Some(engine.pin_prefix(text)?),
        None => None,
    };
    Ok((engine, pinned))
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
        || options.gpu_layers.is_some()
        || options.cache_stats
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
    let prefix_text = read_prefix_file(&options)?;
    let prompt = apply_pinned_prefix(resolve_prompt(&options, None)?, prefix_text.as_deref());
    let params = GenerateParams {
        max_tokens: options.max_tokens.unwrap_or(16),
        temperature: options.temp.unwrap_or(0.0),
        seed: options.seed.unwrap_or(42),
    };
    let (engine, _pinned) = open_engine(model, &options, prefix_text.as_deref())?;

    let stdout = io::stdout();
    let mut out = stdout.lock();
    let _ = write!(out, "{prompt}");
    let _ = out.flush();
    let result = engine.generate(&prompt, &params, |piece| {
        let _ = write!(out, "{piece}");
        let _ = out.flush();
    })?;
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
    if options.cache_stats {
        let stats = engine.cache_stats();
        eprintln!("{}", format_cache_stats(&engine, &stats));
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), InferError> {
    let model = model_path(args)?;
    let options = parse_options(&args[1..])?;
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
    println!("model: {model}");
    println!("load_ms: {load_ms:.3}");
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
    for run in 1..=runs {
        for (prompt_index, prompt) in prompts.iter().enumerate() {
            let result = engine.generate(prompt, &params, |_| {})?;
            let rate = result.tokens_per_second();
            rates.push(rate);
            if prompts.len() == 1 {
                println!(
                    "run {run}: prompt_tokens={} generated_tokens={} prefill_ms={:.3} \
                     decode_ms={:.3} tok_per_s={:.3} prefix_reused_tokens={} prefix_hit={}",
                    result.prompt_tokens,
                    result.tokens.len(),
                    result.prefill.as_secs_f64() * 1000.0,
                    result.decode.as_secs_f64() * 1000.0,
                    rate,
                    result.prefix_reused_tokens,
                    result.prefix_hit
                );
            } else {
                println!(
                    "run {run} prompt {}/{}: prompt_tokens={} generated_tokens={} \
                     prefill_ms={:.3} decode_ms={:.3} tok_per_s={:.3} \
                     prefix_reused_tokens={} prefix_hit={}",
                    prompt_index + 1,
                    prompts.len(),
                    result.prompt_tokens,
                    result.tokens.len(),
                    result.prefill.as_secs_f64() * 1000.0,
                    result.decode.as_secs_f64() * 1000.0,
                    rate,
                    result.prefix_reused_tokens,
                    result.prefix_hit
                );
            }
        }
    }
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    println!("mean_tok_per_s: {mean:.3}");
    if options.cache_stats {
        let stats = engine.cache_stats();
        println!("{}", format_cache_stats(&engine, &stats));
    }
    if let Some(rss) = peak_rss_kib() {
        println!("peak_rss_kib: {rss}");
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
