//! `helios-infer` CLI: `info`, `tokenize`, `generate`, `bench`.

use helios_infer::{Engine, GenerateParams, InferError};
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
  helios-infer bench <model.gguf> [--prompt <text>] [--max-tokens <n>] [--temp <f>] [--seed <n>] [--runs <n>]

DEFAULTS:
  generate: max-tokens=16 temp=0 seed=42
  bench:    max-tokens=32 temp=0 seed=42 runs=3"
    );
}

#[derive(Default)]
struct Options {
    positional: Vec<String>,
    prompt: Option<String>,
    max_tokens: Option<usize>,
    temp: Option<f32>,
    seed: Option<u64>,
    runs: Option<usize>,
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
                options.prompt = Some(flag_value(args, &mut index, arg)?.to_string());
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

fn resolve_prompt(options: &Options, default_prompt: Option<&str>) -> Result<String, InferError> {
    match (&options.prompt, options.positional.is_empty()) {
        (Some(prompt), true) => Ok(prompt.clone()),
        (Some(_), false) => Err(InferError::InvalidArgument(
            "provide the prompt either with --prompt or positionally, not both".to_string(),
        )),
        (None, false) => Ok(options.positional.join(" ")),
        (None, true) => default_prompt
            .map(str::to_string)
            .ok_or_else(|| InferError::InvalidArgument("missing prompt".to_string())),
    }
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
    let prompt = resolve_prompt(&options, None)?;
    let params = GenerateParams {
        max_tokens: options.max_tokens.unwrap_or(16),
        temperature: options.temp.unwrap_or(0.0),
        seed: options.seed.unwrap_or(42),
    };
    let engine = Engine::open(model)?;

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
        "stats: prompt_tokens={} generated_tokens={} prefill_ms={:.3} decode_ms={:.3} tok_per_s={:.3}",
        result.prompt_tokens,
        result.tokens.len(),
        result.prefill.as_secs_f64() * 1000.0,
        result.decode.as_secs_f64() * 1000.0,
        result.tokens_per_second()
    );
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), InferError> {
    let model = model_path(args)?;
    let options = parse_options(&args[1..])?;
    let prompt = resolve_prompt(&options, Some("The capital of France is"))?;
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
    let engine = Engine::open(model)?;
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    println!("model: {model}");
    println!("load_ms: {load_ms:.3}");

    let mut rates = Vec::with_capacity(runs);
    for run in 1..=runs {
        let result = engine.generate(&prompt, &params, |_| {})?;
        let rate = result.tokens_per_second();
        rates.push(rate);
        println!(
            "run {run}: prompt_tokens={} generated_tokens={} prefill_ms={:.3} decode_ms={:.3} tok_per_s={:.3}",
            result.prompt_tokens,
            result.tokens.len(),
            result.prefill.as_secs_f64() * 1000.0,
            result.decode.as_secs_f64() * 1000.0,
            rate
        );
    }
    let mean = rates.iter().sum::<f64>() / rates.len() as f64;
    println!("mean_tok_per_s: {mean:.3}");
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
