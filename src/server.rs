//! Zero-dependency local inference server: HTTP/1.1 (`serve`) and JSONL
//! `stdio` (`stdio`).
//!
//! The HTTP listener is loopback-only by default (`127.0.0.1:8081`), requests
//! are handled sequentially so single-engine access needs no locking across
//! threads (the Vulkan backend is `!Send`), and every protocol limit is
//! fail-closed: headers `<= 16 KiB`, body `<= 4 MiB`, JSON nesting depth
//! `<= 32`, and `max_tokens <= ctx_limit`. Malformed input, truncated bodies
//! and client disconnects produce error responses or a clean close, never a
//! panic.

use crate::error::InferError;
use crate::json::Json;
use crate::tokenizer::Tokenizer;
use crate::{Engine, GenerateParams, GenerateResult, SpecParams, SpecStats};
use std::io::{self, BufRead, Read, Write};
use std::net::{IpAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Default bind address (loopback only).
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default bind port.
pub const DEFAULT_PORT: u16 = 8081;
/// Maximum HTTP request header block in bytes (`16 KiB`).
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
/// Maximum HTTP request body / `stdio` JSONL line in bytes (`4 MiB`).
pub const MAX_BODY_BYTES: usize = crate::json::MAX_JSON_BYTES;
/// Default `max_tokens` when the request omits it.
pub const DEFAULT_MAX_TOKENS: usize = 128;

const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

/// Options for [`serve`].
#[derive(Debug, Clone)]
pub struct ServeOptions {
    /// Bind address (loopback unless explicitly overridden).
    pub host: String,
    /// Bind port (`0` requests an ephemeral port).
    pub port: u16,
    /// Pinned immutable prefix text (`--prefix-file`).
    pub prefix_text: Option<String>,
    /// Token count of the pinned prefix.
    pub pinned_tokens: Option<usize>,
    /// Initial speculative draft burst length.
    pub draft_k: usize,
}

/// Options for [`stdio`].
#[derive(Debug, Clone)]
pub struct StdioOptions {
    /// Pinned immutable prefix text (`--prefix-file`).
    pub prefix_text: Option<String>,
    /// Token count of the pinned prefix.
    pub pinned_tokens: Option<usize>,
    /// Initial speculative draft burst length.
    pub draft_k: usize,
}

#[derive(Default)]
struct SpecTotals {
    requests: u64,
    drafted: u64,
    accepted: u64,
    bursts: u64,
    last_gamma: f64,
    last_final_k: usize,
    last_fallback: bool,
    last_draft_ms: f64,
    last_verify_ms: f64,
}

impl SpecTotals {
    fn record(&mut self, stats: &SpecStats) {
        self.requests += 1;
        self.drafted += stats.drafted;
        self.accepted += stats.accepted;
        self.bursts += stats.bursts;
        self.last_gamma = stats.gamma();
        self.last_final_k = stats.final_k;
        self.last_fallback = stats.fallback;
        self.last_draft_ms = stats.draft_time.as_secs_f64() * 1000.0;
        self.last_verify_ms = stats.verify_time.as_secs_f64() * 1000.0;
    }

    fn gamma(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

/// Single-engine state shared by the HTTP and `stdio` front ends.
struct Core {
    engine: Engine,
    draft: Option<Engine>,
    model_id: String,
    device: String,
    prefix_text: Option<String>,
    pinned_tokens: Option<usize>,
    ctx_limit: usize,
    spec_params: SpecParams,
    spec_totals: SpecTotals,
    counter: u64,
}

impl Core {
    fn new(
        engine: Engine,
        draft: Option<Engine>,
        prefix_text: Option<String>,
        pinned_tokens: Option<usize>,
        draft_k: usize,
    ) -> Self {
        let model_id = model_identifier(&engine);
        let device = if engine.model().gpu_layers() > 0 {
            "vulkan".to_string()
        } else {
            "cpu".to_string()
        };
        let ctx_limit = engine.ctx_limit();
        Self {
            engine,
            draft,
            model_id,
            device,
            prefix_text,
            pinned_tokens,
            ctx_limit,
            spec_params: SpecParams {
                draft_k,
                ..SpecParams::default()
            },
            spec_totals: SpecTotals::default(),
            counter: 0,
        }
    }

    fn next_id(&mut self, prefix: &str) -> String {
        self.counter = self.counter.wrapping_add(1);
        format!("{prefix}-{:x}-{:x}", unix_seconds(), self.counter)
    }
}

fn model_identifier(engine: &Engine) -> String {
    let info = engine.info();
    if let Some(name) = info.name {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    let path = std::path::Path::new(engine.path());
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .filter(|stem| !stem.is_empty())
        .unwrap_or("helios-infer")
        .to_string()
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// Run the HTTP/1.1 local server until `SIGINT`/`SIGTERM`.
pub fn serve(
    engine: Engine,
    draft: Option<Engine>,
    options: ServeOptions,
) -> Result<(), InferError> {
    let address = format!("{}:{}", options.host, options.port);
    let listener = TcpListener::bind((options.host.as_str(), options.port)).map_err(|error| {
        InferError::Io {
            path: address.clone(),
            message: error.to_string(),
        }
    })?;
    let local_addr = listener.local_addr().map_err(|error| InferError::Io {
        path: address,
        message: error.to_string(),
    })?;
    listener
        .set_nonblocking(true)
        .map_err(|error| InferError::Io {
            path: local_addr.to_string(),
            message: error.to_string(),
        })?;

    let loopback = options.host.eq_ignore_ascii_case("localhost")
        || options
            .host
            .parse::<IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false);
    if !loopback {
        eprintln!("warning: listening on non-loopback address {local_addr}");
    }

    let mut core = Core::new(
        engine,
        draft,
        options.prefix_text,
        options.pinned_tokens,
        options.draft_k,
    );
    eprintln!("helios-infer serve listening on http://{local_addr}");
    eprintln!(
        "model: {} device: {} speculative: {} ctx_limit: {} kv_quant: {} pinned_prefix_tokens: {}",
        core.model_id,
        core.device,
        core.draft.is_some(),
        core.ctx_limit,
        core.engine.kv_quant().name(),
        core.pinned_tokens.unwrap_or(0),
    );
    install_signal_handlers();

    let mut consecutive_errors = 0_u32;
    loop {
        if SHUTDOWN.load(Ordering::SeqCst) {
            break;
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                consecutive_errors = 0;
                handle_connection(&mut core, stream);
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => {
                consecutive_errors = consecutive_errors.saturating_add(1);
                if consecutive_errors <= 5 {
                    eprintln!("accept error: {error}");
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    eprintln!("helios-infer serve shutting down");
    Ok(())
}

#[cfg(unix)]
fn install_signal_handlers() {
    extern "C" fn handle_signal(_: i32) {
        SHUTDOWN.store(true, Ordering::SeqCst);
    }
    unsafe extern "C" {
        fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
    }
    // SIGINT = 2, SIGTERM = 15 on Linux/Unix.
    unsafe {
        signal(2, handle_signal);
        signal(15, handle_signal);
    }
}

#[cfg(not(unix))]
fn install_signal_handlers() {}

/// Run the zero-network JSONL loop on `stdin`/`stdout`.
///
/// No TCP sockets are opened. Each non-empty input line is one JSON request;
/// the response is one JSON line (or a sequence of streamed JSON lines when
/// `"stream": true`).
pub fn stdio(
    engine: Engine,
    draft: Option<Engine>,
    options: StdioOptions,
) -> Result<(), InferError> {
    let mut core = Core::new(
        engine,
        draft,
        options.prefix_text,
        options.pinned_tokens,
        options.draft_k,
    );
    eprintln!(
        "helios-infer stdio ready: model={} device={} speculative={} ctx_limit={}",
        core.model_id,
        core.device,
        core.draft.is_some(),
        core.ctx_limit,
    );
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let stdout = io::stdout();
    let mut output = stdout.lock();
    loop {
        match read_line_bounded(&mut input, MAX_BODY_BYTES)? {
            LineOutcome::Eof => break,
            LineOutcome::TooLong => {
                let body = error_body(
                    413,
                    error_kind(413),
                    "request line exceeds the 4 MiB protocol limit",
                );
                if write_json_line(&mut output, &body).is_err() {
                    break;
                }
            }
            LineOutcome::Line(line) => {
                if line.iter().all(|byte| byte.is_ascii_whitespace()) {
                    continue;
                }
                if !process_stdio_line(&mut core, &line, &mut output) {
                    break;
                }
            }
        }
    }
    Ok(())
}

enum LineOutcome {
    Eof,
    Line(Vec<u8>),
    TooLong,
}

fn read_line_bounded<R: BufRead>(reader: &mut R, limit: usize) -> Result<LineOutcome, InferError> {
    let mut line = Vec::new();
    let mut too_long = false;
    loop {
        let (consumed, found_newline) = {
            let available = reader.fill_buf().map_err(|error| InferError::Io {
                path: "stdin".to_string(),
                message: error.to_string(),
            })?;
            if available.is_empty() {
                if too_long {
                    return Ok(LineOutcome::TooLong);
                }
                if line.is_empty() {
                    return Ok(LineOutcome::Eof);
                }
                trim_line_end(&mut line);
                return Ok(LineOutcome::Line(line));
            }
            let (consumed, found_newline) = match available.iter().position(|&byte| byte == b'\n') {
                Some(position) => (position + 1, true),
                None => (available.len(), false),
            };
            if !too_long {
                let data = if found_newline {
                    &available[..consumed - 1]
                } else {
                    &available[..consumed]
                };
                if line.len() + data.len() > limit {
                    too_long = true;
                    line.clear();
                } else {
                    line.extend_from_slice(data);
                }
            }
            (consumed, found_newline)
        };
        reader.consume(consumed);
        if found_newline {
            if too_long {
                return Ok(LineOutcome::TooLong);
            }
            trim_line_end(&mut line);
            return Ok(LineOutcome::Line(line));
        }
    }
}

fn trim_line_end(line: &mut Vec<u8>) {
    if line.last() == Some(&b'\r') {
        line.pop();
    }
}

fn write_json_line<W: Write>(out: &mut W, value: &Json) -> io::Result<()> {
    let line = value.to_json_string();
    out.write_all(line.as_bytes())?;
    out.write_all(b"\n")?;
    out.flush()
}

fn write_error_line<W: Write>(out: &mut W, id: &Json, status: u16, message: &str) -> bool {
    let body = Json::object(vec![
        ("id", id.clone()),
        (
            "error",
            Json::object(vec![
                ("message", Json::from(message)),
                ("type", Json::from(error_kind(status))),
                ("code", Json::from(u64::from(status))),
            ]),
        ),
    ]);
    write_json_line(out, &body).is_ok()
}

fn process_stdio_line<W: Write>(core: &mut Core, line: &[u8], out: &mut W) -> bool {
    let default_id = core.next_id("req");
    let parsed = match parse_json_object(line) {
        Ok(value) => value,
        Err(error) => {
            return write_error_line(out, &Json::Str(default_id), error.status, &error.message);
        }
    };
    let id = match parsed.get("id") {
        None | Some(Json::Null) => Json::Str(default_id),
        Some(value @ (Json::Str(_) | Json::Uint(_) | Json::Int(_))) => value.clone(),
        Some(_) => {
            return write_error_line(
                out,
                &Json::Null,
                400,
                "field `id` must be a string or a number",
            );
        }
    };
    let request = match parse_stdio_request(core, &parsed) {
        Ok(request) => request,
        Err(error) => return write_error_line(out, &id, error.status, &error.message),
    };
    let model_id = core.model_id.clone();
    if request.stream {
        let mut failed = false;
        let result = run_generation(core, &request, |piece| {
            if failed {
                return;
            }
            let chunk = Json::object(vec![
                ("id", id.clone()),
                ("model", Json::from(model_id.clone())),
                ("text", Json::from(piece)),
                ("stop", Json::from(false)),
            ]);
            if write_json_line(out, &chunk).is_err() {
                failed = true;
            }
        });
        if failed {
            return false;
        }
        match result {
            Ok(result) => {
                let response = stdio_response_json(&id, &model_id, &request, &result, true);
                write_json_line(out, &response).is_ok()
            }
            Err(error) => {
                let mapped = map_infer_error(error);
                write_error_line(out, &id, mapped.status, &mapped.message)
            }
        }
    } else {
        match run_generation(core, &request, |_| {}) {
            Ok(result) => {
                let response = stdio_response_json(&id, &model_id, &request, &result, false);
                write_json_line(out, &response).is_ok()
            }
            Err(error) => {
                let mapped = map_infer_error(error);
                write_error_line(out, &id, mapped.status, &mapped.message)
            }
        }
    }
}

fn stdio_response_json(
    id: &Json,
    model_id: &str,
    request: &GenerationRequest,
    result: &GenerateResult,
    streamed_final: bool,
) -> Json {
    let (stop_type, _) = stop_type(result, request.max_tokens);
    let text = if streamed_final {
        String::new()
    } else {
        result.text.clone()
    };
    let mut fields = vec![
        ("id", id.clone()),
        ("model", Json::from(model_id)),
        ("text", Json::from(text)),
        ("stop", Json::from(true)),
        ("stop_type", Json::from(stop_type)),
        ("tokens", tokens_json(&result.tokens)),
        ("prompt_tokens", Json::from(result.prompt_tokens)),
        ("generated_tokens", Json::from(result.tokens.len())),
        ("cache_n", Json::from(result.prefix_reused_tokens)),
        ("prefix_hit", Json::from(result.prefix_hit)),
        ("timings", timings_json(result)),
    ];
    if let Some(spec) = &result.spec {
        fields.push(("spec", spec_json(spec)));
    }
    Json::object(fields)
}

fn parse_json_object(line: &[u8]) -> ApiResult<Json> {
    let text = std::str::from_utf8(line).map_err(|_| bad("request body is not valid UTF-8"))?;
    let value = Json::parse(text).map_err(|error| RequestError {
        status: 400,
        message: error.to_string(),
    })?;
    if value.as_object().is_none() {
        return Err(bad("request body must be a JSON object"));
    }
    Ok(value)
}

fn parse_stdio_request(core: &Core, value: &Json) -> ApiResult<GenerationRequest> {
    let prompt = opt_string_field(value, "prompt")?;
    let has_messages = matches!(value.get("messages"), Some(message) if !message.is_null());
    let input = match (prompt, has_messages) {
        (Some(_), true) => {
            return Err(bad("provide either `prompt` or `messages`, not both"));
        }
        (Some(prompt), false) => {
            PromptInput::Text(apply_pinned_prefix(prompt, core.prefix_text.as_deref()))
        }
        (None, true) => {
            let messages = parse_messages(value)?;
            chat_prompt_input(core, &messages)?
        }
        (None, false) => return Err(bad("missing required field `prompt`")),
    };
    let budget = if let Some(raw) = value.get("n_predict") {
        if raw.is_null() {
            None
        } else {
            Some(parse_budget_value(raw, "n_predict", core.ctx_limit, true)?)
        }
    } else {
        parse_budget_keys(value, &["max_tokens"], core.ctx_limit, false)?
    };
    let temperature = opt_f64_field(value, "temperature")?.unwrap_or(0.0);
    let seed = opt_u64_field(value, "seed")?.unwrap_or(42);
    let stream = opt_bool_field(value, "stream")?.unwrap_or(false);
    finalize_request(core, input, budget, temperature, seed, stream)
}

struct RequestHead {
    method: String,
    path: String,
    expect_continue: bool,
    content_length: usize,
}

enum HttpError {
    Io,
    TooLargeHeaders,
    TooLargeBody {
        content_length: usize,
        buffered: usize,
    },
    BadRequest(String),
}

fn read_http_request(stream: &mut TcpStream) -> Result<(RequestHead, Vec<u8>), HttpError> {
    let mut raw = Vec::with_capacity(1024);
    let mut buf = [0_u8; 4096];
    let header_end;
    loop {
        if let Some(position) = find_header_end(&raw) {
            if position + 4 > MAX_HEADER_BYTES {
                return Err(HttpError::TooLargeHeaders);
            }
            header_end = position + 4;
            break;
        }
        if raw.len() >= MAX_HEADER_BYTES + 4 {
            return Err(HttpError::TooLargeHeaders);
        }
        let remaining = (MAX_HEADER_BYTES + 4).saturating_sub(raw.len());
        let want = buf.len().min(remaining);
        match stream.read(&mut buf[..want]) {
            Ok(0) => {
                return Err(HttpError::BadRequest(
                    "connection closed before request headers completed".to_string(),
                ));
            }
            Ok(count) => raw.extend_from_slice(&buf[..count]),
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(HttpError::Io),
        }
    }
    let head = parse_head(&raw[..header_end - 4]).map_err(HttpError::BadRequest)?;
    let mut body = raw[header_end..].to_vec();
    if head.content_length > MAX_BODY_BYTES {
        return Err(HttpError::TooLargeBody {
            content_length: head.content_length,
            buffered: body.len(),
        });
    }
    if head.expect_continue && head.content_length > 0 {
        stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|_| HttpError::Io)?;
        stream.flush().map_err(|_| HttpError::Io)?;
    }
    if body.len() > head.content_length {
        body.truncate(head.content_length);
    }
    if body.len() < head.content_length {
        let needed = head.content_length - body.len();
        body.try_reserve(needed)
            .map_err(|_| HttpError::BadRequest("cannot allocate request body".to_string()))?;
        let mut chunk = [0_u8; 8192];
        let mut remaining = needed;
        while remaining > 0 {
            let want = remaining.min(chunk.len());
            match stream.read(&mut chunk[..want]) {
                Ok(0) => {
                    return Err(HttpError::BadRequest(
                        "connection closed before request body completed".to_string(),
                    ));
                }
                Ok(count) => {
                    body.extend_from_slice(&chunk[..count]);
                    remaining -= count;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(HttpError::Io),
            }
        }
    }
    Ok((head, body))
}

fn find_header_end(raw: &[u8]) -> Option<usize> {
    raw.windows(4).position(|window| window == b"\r\n\r\n")
}

fn parse_head(raw: &[u8]) -> Result<RequestHead, String> {
    let text =
        std::str::from_utf8(raw).map_err(|_| "request headers are not valid UTF-8".to_string())?;
    let mut lines = text.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| "missing request line".to_string())?;
    if request_line.contains('\n') || request_line.contains('\r') {
        return Err("bare CR/LF in request line".to_string());
    }
    let mut parts = request_line.split(' ');
    let method = parts.next().ok_or_else(|| "missing method".to_string())?;
    let target = parts
        .next()
        .ok_or_else(|| "missing request target".to_string())?;
    let version = parts
        .next()
        .ok_or_else(|| "missing HTTP version".to_string())?;
    if parts.next().is_some() {
        return Err("too many fields in request line".to_string());
    }
    if method.is_empty() || !method.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        return Err("invalid HTTP method".to_string());
    }
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err("unsupported HTTP version".to_string());
    }
    if !target.starts_with('/')
        || target.bytes().any(|byte| byte < 0x21 || byte == 0x7f)
        || target.len() > 4096
    {
        return Err("invalid request target".to_string());
    }
    let path = target.split('?').next().unwrap_or(target).to_string();
    if path.is_empty() {
        return Err("empty request path".to_string());
    }
    let mut content_length: Option<usize> = None;
    let mut expect_continue = false;
    for line in lines {
        if line.is_empty() {
            return Err("unexpected empty header line".to_string());
        }
        if line.contains('\n') || line.contains('\r') {
            return Err("bare CR/LF in header line".to_string());
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| "malformed header line".to_string())?;
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
        {
            return Err("invalid header name".to_string());
        }
        let value = value.trim();
        if name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return Err("duplicate Content-Length header".to_string());
            }
            if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                return Err("invalid Content-Length header".to_string());
            }
            let parsed = value
                .parse::<usize>()
                .map_err(|_| "Content-Length out of range".to_string())?;
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            return Err("Transfer-Encoding is not supported".to_string());
        } else if name.eq_ignore_ascii_case("expect") && value.eq_ignore_ascii_case("100-continue")
        {
            expect_continue = true;
        }
    }
    Ok(RequestHead {
        method: method.to_string(),
        path,
        expect_continue,
        content_length: content_length.unwrap_or(0),
    })
}

fn handle_connection(core: &mut Core, mut stream: TcpStream) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    match read_http_request(&mut stream) {
        Ok((head, body)) => dispatch(core, &mut stream, &head, body),
        Err(HttpError::TooLargeHeaders) => {
            let _ =
                write_error_response(&mut stream, 431, "request headers exceed the 16 KiB limit");
        }
        Err(HttpError::TooLargeBody {
            content_length,
            buffered,
        }) => {
            let _ = write_error_response(&mut stream, 413, "request body exceeds the 4 MiB limit");
            drain_body(&mut stream, content_length.saturating_sub(buffered));
        }
        Err(HttpError::BadRequest(message)) => {
            let _ = write_error_response(&mut stream, 400, &message);
        }
        Err(HttpError::Io) => {}
    }
}

fn drain_body(stream: &mut TcpStream, remaining: usize) {
    if remaining == 0 || remaining > MAX_BODY_BYTES * 4 {
        return;
    }
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut left = remaining;
    let mut buf = [0_u8; 8192];
    while left > 0 {
        let want = left.min(buf.len());
        match stream.read(&mut buf[..want]) {
            Ok(0) | Err(_) => break,
            Ok(count) => left -= count,
        }
    }
}

fn is_known_path(path: &str) -> bool {
    matches!(
        path,
        "/health"
            | "/v1/models"
            | "/stats"
            | "/completion"
            | "/v1/completions"
            | "/v1/chat/completions"
    )
}

fn dispatch(core: &mut Core, stream: &mut TcpStream, head: &RequestHead, body: Vec<u8>) {
    match (head.method.as_str(), head.path.as_str()) {
        ("GET", "/health") => {
            let _ = write_json_response(stream, 200, &health_json(core));
        }
        ("GET", "/v1/models") => {
            let _ = write_json_response(stream, 200, &models_json(core));
        }
        ("GET", "/stats") => {
            let _ = write_json_response(stream, 200, &stats_json(core));
        }
        ("POST", "/completion") => handle_completion(core, stream, &body),
        ("POST", "/v1/completions") => handle_openai_completions(core, stream, &body),
        ("POST", "/v1/chat/completions") => handle_chat_completions(core, stream, &body),
        _ => {
            if is_known_path(&head.path) {
                let _ = write_error_response(stream, 405, "method not allowed for this path");
            } else {
                let _ = write_error_response(stream, 404, "not found");
            }
        }
    }
}

fn health_json(core: &Core) -> Json {
    Json::object(vec![
        ("status", Json::from("ok")),
        ("model", Json::from(core.model_id.clone())),
        ("device", Json::from(core.device.clone())),
        ("speculative", Json::from(core.draft.is_some())),
    ])
}

fn models_json(core: &Core) -> Json {
    let created = unix_seconds();
    let model = Json::object(vec![
        ("id", Json::from(core.model_id.clone())),
        ("object", Json::from("model")),
        ("created", Json::from(created)),
        ("owned_by", Json::from("helios-infer")),
        ("root", Json::from(core.model_id.clone())),
    ]);
    Json::object(vec![
        ("object", Json::from("list")),
        ("data", Json::Array(vec![model])),
    ])
}

fn optional_u64(value: Option<u64>) -> Json {
    match value {
        Some(number) => Json::from(number),
        None => Json::Null,
    }
}

fn optional_usize(value: Option<usize>) -> Json {
    match value {
        Some(number) => Json::from(number),
        None => Json::Null,
    }
}

fn optional_string(value: Option<String>) -> Json {
    match value {
        Some(text) => Json::from(text),
        None => Json::Null,
    }
}

fn stats_json(core: &Core) -> Json {
    let cache = core.engine.cache_stats();
    let model = core.engine.model();
    let prefix_cache = Json::object(vec![
        ("requests", Json::from(cache.requests)),
        ("hits", Json::from(cache.hits)),
        ("reused_tokens", Json::from(cache.reused_tokens)),
        ("prompt_tokens", Json::from(cache.prompt_tokens)),
        ("evictions", Json::from(cache.evictions)),
        ("token_hit_rate", Json::from(cache.token_hit_rate())),
        ("request_hit_rate", Json::from(cache.request_hit_rate())),
        ("pinned_tokens", optional_usize(core.pinned_tokens)),
        ("capacity_pages", Json::from(cache.capacity_pages)),
        ("free_pages", Json::from(cache.free_pages)),
        ("resident_pages", Json::from(cache.resident_pages)),
        ("resident_bytes", Json::from(cache.resident_bytes)),
        ("budget_bytes", Json::from(cache.budget_bytes)),
    ]);
    let draft = core.draft.as_ref();
    let speculative = Json::object(vec![
        ("enabled", Json::from(core.draft.is_some())),
        ("draft_k", Json::from(core.spec_params.draft_k)),
        ("requests", Json::from(core.spec_totals.requests)),
        ("drafted", Json::from(core.spec_totals.drafted)),
        ("accepted", Json::from(core.spec_totals.accepted)),
        ("bursts", Json::from(core.spec_totals.bursts)),
        ("gamma", Json::from(core.spec_totals.gamma())),
        ("last_gamma", Json::from(core.spec_totals.last_gamma)),
        ("last_final_k", Json::from(core.spec_totals.last_final_k)),
        ("fallback", Json::from(core.spec_totals.last_fallback)),
        ("last_draft_ms", Json::from(core.spec_totals.last_draft_ms)),
        (
            "last_verify_ms",
            Json::from(core.spec_totals.last_verify_ms),
        ),
        (
            "draft_device",
            optional_string(draft.and_then(|engine| engine.model().gpu_device_name())),
        ),
        (
            "draft_vram_allocated_bytes",
            optional_u64(draft.and_then(|engine| engine.model().gpu_allocated_bytes())),
        ),
        (
            "draft_vram_budget_bytes",
            optional_u64(draft.and_then(|engine| engine.model().gpu_budget_bytes())),
        ),
    ]);
    let memory = Json::object(vec![
        ("kv_quant", Json::from(core.engine.kv_quant().name())),
        ("ctx_limit", Json::from(core.ctx_limit)),
        ("kv_total_bytes", Json::from(cache.budget_bytes)),
        ("kv_resident_bytes", Json::from(cache.resident_bytes)),
        ("kv_capacity_pages", Json::from(cache.capacity_pages)),
        ("kv_resident_pages", Json::from(cache.resident_pages)),
        ("kv_free_pages", Json::from(cache.free_pages)),
        ("gpu_layers", Json::from(model.gpu_layers())),
        ("total_layers", Json::from(core.engine.config().n_layers)),
        ("gpu_device", optional_string(model.gpu_device_name())),
        (
            "vram_allocated_bytes",
            optional_u64(model.gpu_allocated_bytes()),
        ),
        ("vram_budget_bytes", optional_u64(model.gpu_budget_bytes())),
    ]);
    Json::object(vec![
        ("status", Json::from("ok")),
        ("model", Json::from(core.model_id.clone())),
        ("device", Json::from(core.device.clone())),
        ("speculative_enabled", Json::from(core.draft.is_some())),
        ("prefix_cache", prefix_cache),
        ("speculative", speculative),
        ("memory", memory),
    ])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StreamKind {
    Completion,
    OpenAiCompletions,
    Chat,
}

fn start_sse<W: Write>(writer: &mut W) -> io::Result<()> {
    writer.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    )?;
    writer.flush()
}

fn write_sse<W: Write>(writer: &mut W, value: &Json) -> io::Result<()> {
    let payload = value.to_json_string();
    writer.write_all(b"data: ")?;
    writer.write_all(payload.as_bytes())?;
    writer.write_all(b"\n\n")?;
    writer.flush()
}

fn write_sse_done<W: Write>(writer: &mut W) {
    let _ = writer.write_all(b"data: [DONE]\n\n");
    let _ = writer.flush();
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    }
}

fn error_kind(status: u16) -> &'static str {
    match status {
        400 | 413 | 431 => "invalid_request_error",
        404 => "not_found_error",
        405 => "method_not_allowed",
        _ => "server_error",
    }
}

fn error_body(status: u16, kind: &str, message: &str) -> Json {
    Json::object(vec![(
        "error",
        Json::object(vec![
            ("message", Json::from(message)),
            ("type", Json::from(kind)),
            ("code", Json::from(u64::from(status))),
        ]),
    )])
}

fn write_http_response<W: Write>(
    writer: &mut W,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    write!(
        writer,
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\n\r\n",
        reason_phrase(status),
        body.len()
    )?;
    writer.write_all(body)?;
    writer.flush()
}

fn write_json_response<W: Write>(writer: &mut W, status: u16, value: &Json) -> io::Result<()> {
    let body = value.to_json_string();
    write_http_response(writer, status, "application/json", body.as_bytes())
}

fn write_error_response<W: Write>(writer: &mut W, status: u16, message: &str) -> io::Result<()> {
    let body = error_body(status, error_kind(status), message);
    write_json_response(writer, status, &body)
}

#[derive(Debug)]
struct RequestError {
    status: u16,
    message: String,
}

type ApiResult<T> = Result<T, RequestError>;

fn bad(message: impl Into<String>) -> RequestError {
    RequestError {
        status: 400,
        message: message.into(),
    }
}

fn map_infer_error(error: InferError) -> RequestError {
    match error {
        InferError::InvalidArgument(message) => bad(message),
        InferError::KvBudgetExceeded { .. } => bad(error.to_string()),
        InferError::Tokenizer(message) => bad(format!("tokenizer error: {message}")),
        InferError::Protocol(message) => bad(message),
        other => RequestError {
            status: 500,
            message: other.to_string(),
        },
    }
}

enum TokenBudget {
    Fixed(usize),
    Auto,
}

enum PromptInput {
    Text(String),
    TokenIds(Vec<u32>),
}

struct GenerationRequest {
    input: PromptInput,
    max_tokens: usize,
    temperature: f32,
    seed: u64,
    stream: bool,
}

fn apply_pinned_prefix(prompt: String, prefix: Option<&str>) -> String {
    match prefix {
        Some(prefix) if !prompt.starts_with(prefix) => format!("{prefix}{prompt}"),
        _ => prompt,
    }
}

fn opt_string_field(object: &Json, key: &str) -> ApiResult<Option<String>> {
    match object.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Str(value)) => Ok(Some(value.clone())),
        Some(_) => Err(bad(format!("field `{key}` must be a string"))),
    }
}

fn opt_u64_field(object: &Json, key: &str) -> ApiResult<Option<u64>> {
    match object.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Uint(value)) => Ok(Some(*value)),
        Some(Json::Int(value)) if *value >= 0 => Ok(Some(*value as u64)),
        Some(_) => Err(bad(format!("field `{key}` must be a non-negative integer"))),
    }
}

fn opt_f64_field(object: &Json, key: &str) -> ApiResult<Option<f64>> {
    match object.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Uint(value)) => Ok(Some(*value as f64)),
        Some(Json::Int(value)) => Ok(Some(*value as f64)),
        Some(Json::Float(value)) => Ok(Some(*value)),
        Some(_) => Err(bad(format!("field `{key}` must be a number"))),
    }
}

fn opt_bool_field(object: &Json, key: &str) -> ApiResult<Option<bool>> {
    match object.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(bad(format!("field `{key}` must be a boolean"))),
    }
}

fn validate_optional_model(object: &Json) -> ApiResult<()> {
    match object.get("model") {
        None | Some(Json::Null) | Some(Json::Str(_)) => Ok(()),
        Some(_) => Err(bad("field `model` must be a string")),
    }
}

fn parse_budget_keys(
    value: &Json,
    keys: &[&str],
    ctx_limit: usize,
    allow_auto: bool,
) -> ApiResult<Option<TokenBudget>> {
    for key in keys {
        if let Some(raw) = value.get(key) {
            if raw.is_null() {
                continue;
            }
            return parse_budget_value(raw, key, ctx_limit, allow_auto).map(Some);
        }
    }
    Ok(None)
}

fn parse_budget_value(
    value: &Json,
    key: &str,
    ctx_limit: usize,
    allow_auto: bool,
) -> ApiResult<TokenBudget> {
    let limit_error = || {
        bad(format!(
            "field `{key}` must be between 1 and ctx_limit ({ctx_limit})"
        ))
    };
    match value {
        Json::Uint(number) => {
            let number = usize::try_from(*number).map_err(|_| limit_error())?;
            if number == 0 || number > ctx_limit {
                return Err(limit_error());
            }
            Ok(TokenBudget::Fixed(number))
        }
        Json::Int(number) => {
            if allow_auto && *number == -1 {
                return Ok(TokenBudget::Auto);
            }
            if *number < 1 {
                return Err(limit_error());
            }
            let number = usize::try_from(*number).map_err(|_| limit_error())?;
            if number > ctx_limit {
                return Err(limit_error());
            }
            Ok(TokenBudget::Fixed(number))
        }
        _ => Err(bad(format!("field `{key}` must be an integer"))),
    }
}

fn prompt_token_count(core: &Core, input: &PromptInput) -> ApiResult<usize> {
    match input {
        PromptInput::Text(text) => core
            .engine
            .tokenize(text)
            .map(|tokens| tokens.len())
            .map_err(map_infer_error),
        PromptInput::TokenIds(ids) => Ok(ids.len()),
    }
}

fn finalize_request(
    core: &Core,
    input: PromptInput,
    budget: Option<TokenBudget>,
    temperature: f64,
    seed: u64,
    stream: bool,
) -> ApiResult<GenerationRequest> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(bad("field `temperature` must be finite and non-negative"));
    }
    let temperature_f32 = temperature as f32;
    if !temperature_f32.is_finite() || temperature_f32 < 0.0 {
        return Err(bad(format!(
            "field `temperature` {temperature} is out of range"
        )));
    }
    let prompt_tokens = prompt_token_count(core, &input)?;
    if prompt_tokens == 0 {
        return Err(bad("prompt tokenized to zero tokens"));
    }
    if prompt_tokens > core.ctx_limit {
        return Err(bad(format!(
            "prompt tokens {prompt_tokens} exceed ctx_limit {}",
            core.ctx_limit
        )));
    }
    let remaining = core.ctx_limit - prompt_tokens + 1;
    let max_tokens = match budget {
        None => DEFAULT_MAX_TOKENS.min(remaining),
        Some(TokenBudget::Fixed(number)) => {
            if number == 0 || number > core.ctx_limit {
                return Err(bad(format!(
                    "max_tokens must be between 1 and ctx_limit ({})",
                    core.ctx_limit
                )));
            }
            number
        }
        Some(TokenBudget::Auto) => remaining,
    };
    if max_tokens == 0 {
        return Err(bad("max_tokens must be greater than zero"));
    }
    let needed = prompt_tokens
        .checked_add(max_tokens - 1)
        .ok_or_else(|| bad("prompt + max_tokens overflow"))?;
    if needed > core.ctx_limit {
        return Err(bad(format!(
            "prompt tokens {prompt_tokens} + max_tokens {max_tokens} exceed ctx_limit {}",
            core.ctx_limit
        )));
    }
    Ok(GenerationRequest {
        input,
        max_tokens,
        temperature: temperature_f32,
        seed,
        stream,
    })
}

struct ChatMessage {
    role: String,
    content: String,
}

const ALLOWED_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

fn parse_messages(value: &Json) -> ApiResult<Vec<ChatMessage>> {
    let messages = value
        .get("messages")
        .ok_or_else(|| bad("missing required field `messages`"))?;
    let items = messages
        .as_array()
        .ok_or_else(|| bad("field `messages` must be an array"))?;
    if items.is_empty() {
        return Err(bad("field `messages` must not be empty"));
    }
    let mut out = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        if item.as_object().is_none() {
            return Err(bad(format!("messages[{index}] must be an object")));
        }
        let role = opt_string_field(item, "role")?
            .ok_or_else(|| bad(format!("messages[{index}].role is required")))?;
        if !ALLOWED_ROLES.contains(&role.as_str()) {
            return Err(bad(format!(
                "messages[{index}].role `{role}` is not supported"
            )));
        }
        let content = opt_string_field(item, "content")?
            .ok_or_else(|| bad(format!("messages[{index}].content is required")))?;
        out.push(ChatMessage { role, content });
    }
    Ok(out)
}

fn render_chatml(messages: &[ChatMessage]) -> String {
    let mut out = String::new();
    for message in messages {
        out.push_str("<|im_start|>");
        out.push_str(&message.role);
        out.push('\n');
        out.push_str(&message.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

fn encode_chatml_ids(
    tokenizer: &Tokenizer,
    messages: &[ChatMessage],
) -> ApiResult<Option<Vec<u32>>> {
    let (Some(im_start), Some(im_end)) = (
        tokenizer.token_id("<|im_start|>"),
        tokenizer.token_id("<|im_end|>"),
    ) else {
        return Ok(None);
    };
    if tokenizer.add_bos_token {
        return Ok(None);
    }
    let newline = tokenizer.encode("\n").map_err(map_infer_error)?;
    if newline.len() != 1 {
        return Ok(None);
    }
    let mut ids = Vec::new();
    for message in messages {
        ids.push(im_start);
        ids.extend(tokenizer.encode(&message.role).map_err(map_infer_error)?);
        ids.extend_from_slice(&newline);
        ids.extend(
            tokenizer
                .encode(&message.content)
                .map_err(map_infer_error)?,
        );
        ids.push(im_end);
        ids.extend_from_slice(&newline);
    }
    ids.push(im_start);
    ids.extend(tokenizer.encode("assistant").map_err(map_infer_error)?);
    ids.extend_from_slice(&newline);
    Ok(Some(ids))
}

fn chat_prompt_input(core: &Core, messages: &[ChatMessage]) -> ApiResult<PromptInput> {
    match encode_chatml_ids(core.engine.tokenizer(), messages)? {
        Some(ids) => Ok(PromptInput::TokenIds(ids)),
        None => Ok(PromptInput::Text(render_chatml(messages))),
    }
}

fn parse_completion_request(core: &Core, body: &[u8]) -> ApiResult<GenerationRequest> {
    let value = parse_json_object(body)?;
    let prompt = opt_string_field(&value, "prompt")?
        .ok_or_else(|| bad("missing required field `prompt`"))?;
    let prompt = apply_pinned_prefix(prompt, core.prefix_text.as_deref());
    let budget = if let Some(raw) = value.get("n_predict") {
        if raw.is_null() {
            parse_budget_keys(&value, &["max_tokens"], core.ctx_limit, false)?
        } else {
            Some(parse_budget_value(raw, "n_predict", core.ctx_limit, true)?)
        }
    } else {
        parse_budget_keys(&value, &["max_tokens"], core.ctx_limit, false)?
    };
    let temperature = opt_f64_field(&value, "temperature")?.unwrap_or(0.0);
    let seed = opt_u64_field(&value, "seed")?.unwrap_or(42);
    let stream = opt_bool_field(&value, "stream")?.unwrap_or(false);
    finalize_request(
        core,
        PromptInput::Text(prompt),
        budget,
        temperature,
        seed,
        stream,
    )
}

fn parse_openai_completions_request(core: &Core, body: &[u8]) -> ApiResult<GenerationRequest> {
    let value = parse_json_object(body)?;
    validate_optional_model(&value)?;
    let prompt = opt_string_field(&value, "prompt")?
        .ok_or_else(|| bad("missing required field `prompt`"))?;
    let prompt = apply_pinned_prefix(prompt, core.prefix_text.as_deref());
    let budget = parse_budget_keys(
        &value,
        &["max_tokens", "max_completion_tokens"],
        core.ctx_limit,
        false,
    )?;
    let temperature = opt_f64_field(&value, "temperature")?.unwrap_or(0.0);
    let seed = opt_u64_field(&value, "seed")?.unwrap_or(42);
    let stream = opt_bool_field(&value, "stream")?.unwrap_or(false);
    finalize_request(
        core,
        PromptInput::Text(prompt),
        budget,
        temperature,
        seed,
        stream,
    )
}

fn parse_chat_request(core: &Core, body: &[u8]) -> ApiResult<GenerationRequest> {
    let value = parse_json_object(body)?;
    validate_optional_model(&value)?;
    let messages = parse_messages(&value)?;
    let budget = parse_budget_keys(
        &value,
        &["max_tokens", "max_completion_tokens"],
        core.ctx_limit,
        false,
    )?;
    let temperature = opt_f64_field(&value, "temperature")?.unwrap_or(0.0);
    let seed = opt_u64_field(&value, "seed")?.unwrap_or(42);
    let stream = opt_bool_field(&value, "stream")?.unwrap_or(false);
    let input = chat_prompt_input(core, &messages)?;
    finalize_request(core, input, budget, temperature, seed, stream)
}

fn run_generation<F: FnMut(&str)>(
    core: &mut Core,
    request: &GenerationRequest,
    mut on_text: F,
) -> Result<GenerateResult, InferError> {
    let params = GenerateParams {
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        seed: request.seed,
    };
    let result = {
        let Core {
            engine,
            draft,
            spec_params,
            ..
        } = &*core;
        match (&request.input, draft) {
            (PromptInput::Text(prompt), Some(draft)) => {
                engine.generate_speculative(draft, prompt, &params, spec_params, &mut on_text)?
            }
            (PromptInput::Text(prompt), None) => engine.generate(prompt, &params, &mut on_text)?,
            (PromptInput::TokenIds(ids), Some(draft)) => engine.generate_token_ids_speculative(
                draft,
                ids,
                &params,
                spec_params,
                &mut on_text,
            )?,
            (PromptInput::TokenIds(ids), None) => {
                engine.generate_token_ids(ids, &params, &mut on_text)?
            }
        }
    };
    if let Some(stats) = &result.spec {
        core.spec_totals.record(stats);
    }
    Ok(result)
}

fn ratio(count: f64, seconds: f64) -> f64 {
    if seconds > 0.0 {
        count / seconds
    } else {
        0.0
    }
}

fn timings_json(result: &GenerateResult) -> Json {
    let cache_n = result.prefix_reused_tokens;
    let prompt_n = result.prompt_tokens.saturating_sub(cache_n);
    let prompt_seconds = result.prefill.as_secs_f64();
    let predicted_seconds = result.decode.as_secs_f64();
    Json::object(vec![
        ("prompt_n", Json::from(prompt_n)),
        ("prompt_ms", Json::from(prompt_seconds * 1000.0)),
        (
            "prompt_per_second",
            Json::from(ratio(prompt_n as f64, prompt_seconds)),
        ),
        ("predicted_n", Json::from(result.tokens.len())),
        ("predicted_ms", Json::from(predicted_seconds * 1000.0)),
        (
            "predicted_per_second",
            Json::from(result.tokens_per_second()),
        ),
        ("cache_n", Json::from(cache_n)),
    ])
}

fn spec_json(stats: &SpecStats) -> Json {
    Json::object(vec![
        ("drafted", Json::from(stats.drafted)),
        ("accepted", Json::from(stats.accepted)),
        ("gamma", Json::from(stats.gamma())),
        ("initial_k", Json::from(stats.initial_k)),
        ("final_k", Json::from(stats.final_k)),
        ("bursts", Json::from(stats.bursts)),
        ("fallback_bursts", Json::from(stats.fallback_bursts)),
        ("fallback", Json::from(stats.fallback)),
        (
            "draft_ms",
            Json::from(stats.draft_time.as_secs_f64() * 1000.0),
        ),
        (
            "verify_ms",
            Json::from(stats.verify_time.as_secs_f64() * 1000.0),
        ),
        (
            "catchup_ms",
            Json::from(stats.catchup_time.as_secs_f64() * 1000.0),
        ),
    ])
}

fn tokens_json(tokens: &[u32]) -> Json {
    Json::Array(tokens.iter().map(|&token| Json::from(token)).collect())
}

fn usage_json(result: &GenerateResult) -> Json {
    let completion_tokens = result.tokens.len();
    let total_tokens = result.prompt_tokens.saturating_add(completion_tokens);
    Json::object(vec![
        ("prompt_tokens", Json::from(result.prompt_tokens)),
        ("completion_tokens", Json::from(completion_tokens)),
        ("total_tokens", Json::from(total_tokens)),
    ])
}

fn stop_type(result: &GenerateResult, max_tokens: usize) -> (&'static str, &'static str) {
    if result.tokens.len() >= max_tokens {
        ("limit", "length")
    } else {
        ("eos", "stop")
    }
}

fn completion_response(
    core: &Core,
    id: &str,
    request: &GenerationRequest,
    result: &GenerateResult,
) -> Json {
    let (stop_type, _) = stop_type(result, request.max_tokens);
    let mut fields = vec![
        ("id", Json::from(id)),
        ("object", Json::from("text_completion")),
        ("model", Json::from(core.model_id.clone())),
        ("content", Json::from(result.text.clone())),
        ("tokens", tokens_json(&result.tokens)),
        ("tokens_predicted", Json::from(result.tokens.len())),
        (
            "tokens_evaluated",
            Json::from(
                result
                    .prompt_tokens
                    .saturating_sub(result.prefix_reused_tokens),
            ),
        ),
        ("stop", Json::from(true)),
        ("stop_type", Json::from(stop_type)),
        ("truncated", Json::from(false)),
        ("cache_n", Json::from(result.prefix_reused_tokens)),
        ("prefix_hit", Json::from(result.prefix_hit)),
        ("timings", timings_json(result)),
    ];
    if let Some(spec) = &result.spec {
        fields.push(("spec", spec_json(spec)));
    }
    Json::object(fields)
}

fn openai_completions_response(
    core: &Core,
    id: &str,
    created: u64,
    request: &GenerationRequest,
    result: &GenerateResult,
) -> Json {
    let (_, finish_reason) = stop_type(result, request.max_tokens);
    let mut fields = vec![
        ("id", Json::from(id)),
        ("object", Json::from("text_completion")),
        ("created", Json::from(created)),
        ("model", Json::from(core.model_id.clone())),
        (
            "choices",
            Json::Array(vec![Json::object(vec![
                ("text", Json::from(result.text.clone())),
                ("index", Json::from(0_u64)),
                ("logprobs", Json::Null),
                ("finish_reason", Json::from(finish_reason)),
            ])]),
        ),
        ("usage", usage_json(result)),
        ("timings", timings_json(result)),
        ("cache_n", Json::from(result.prefix_reused_tokens)),
        ("prefix_hit", Json::from(result.prefix_hit)),
    ];
    if let Some(spec) = &result.spec {
        fields.push(("spec", spec_json(spec)));
    }
    Json::object(fields)
}

fn chat_completions_response(
    core: &Core,
    id: &str,
    created: u64,
    request: &GenerationRequest,
    result: &GenerateResult,
) -> Json {
    let (_, finish_reason) = stop_type(result, request.max_tokens);
    let mut fields = vec![
        ("id", Json::from(id)),
        ("object", Json::from("chat.completion")),
        ("created", Json::from(created)),
        ("model", Json::from(core.model_id.clone())),
        (
            "choices",
            Json::Array(vec![Json::object(vec![
                ("index", Json::from(0_u64)),
                (
                    "message",
                    Json::object(vec![
                        ("role", Json::from("assistant")),
                        ("content", Json::from(result.text.clone())),
                    ]),
                ),
                ("finish_reason", Json::from(finish_reason)),
            ])]),
        ),
        ("usage", usage_json(result)),
        ("timings", timings_json(result)),
        ("cache_n", Json::from(result.prefix_reused_tokens)),
        ("prefix_hit", Json::from(result.prefix_hit)),
    ];
    if let Some(spec) = &result.spec {
        fields.push(("spec", spec_json(spec)));
    }
    Json::object(fields)
}

fn stream_chunk(kind: StreamKind, model_id: &str, id: &str, created: u64, piece: &str) -> Json {
    match kind {
        StreamKind::Completion => Json::object(vec![
            ("id", Json::from(id)),
            ("object", Json::from("text_completion")),
            ("model", Json::from(model_id)),
            ("content", Json::from(piece)),
            ("stop", Json::from(false)),
        ]),
        StreamKind::OpenAiCompletions => Json::object(vec![
            ("id", Json::from(id)),
            ("object", Json::from("text_completion")),
            ("created", Json::from(created)),
            ("model", Json::from(model_id)),
            (
                "choices",
                Json::Array(vec![Json::object(vec![
                    ("text", Json::from(piece)),
                    ("index", Json::from(0_u64)),
                    ("logprobs", Json::Null),
                    ("finish_reason", Json::Null),
                ])]),
            ),
        ]),
        StreamKind::Chat => Json::object(vec![
            ("id", Json::from(id)),
            ("object", Json::from("chat.completion.chunk")),
            ("created", Json::from(created)),
            ("model", Json::from(model_id)),
            (
                "choices",
                Json::Array(vec![Json::object(vec![
                    ("index", Json::from(0_u64)),
                    ("delta", Json::object(vec![("content", Json::from(piece))])),
                    ("finish_reason", Json::Null),
                ])]),
            ),
        ]),
    }
}

fn stream_final(
    kind: StreamKind,
    model_id: &str,
    id: &str,
    created: u64,
    request: &GenerationRequest,
    result: &GenerateResult,
) -> Json {
    let (stop_type, finish_reason) = stop_type(result, request.max_tokens);
    let mut fields = match kind {
        StreamKind::Completion => vec![
            ("id", Json::from(id)),
            ("object", Json::from("text_completion")),
            ("model", Json::from(model_id)),
            ("content", Json::from("")),
            ("stop", Json::from(true)),
            ("stop_type", Json::from(stop_type)),
            ("tokens_predicted", Json::from(result.tokens.len())),
            (
                "tokens_evaluated",
                Json::from(
                    result
                        .prompt_tokens
                        .saturating_sub(result.prefix_reused_tokens),
                ),
            ),
            ("cache_n", Json::from(result.prefix_reused_tokens)),
            ("prefix_hit", Json::from(result.prefix_hit)),
            ("timings", timings_json(result)),
        ],
        StreamKind::OpenAiCompletions => vec![
            ("id", Json::from(id)),
            ("object", Json::from("text_completion")),
            ("created", Json::from(created)),
            ("model", Json::from(model_id)),
            (
                "choices",
                Json::Array(vec![Json::object(vec![
                    ("text", Json::from("")),
                    ("index", Json::from(0_u64)),
                    ("logprobs", Json::Null),
                    ("finish_reason", Json::from(finish_reason)),
                ])]),
            ),
            ("usage", usage_json(result)),
            ("timings", timings_json(result)),
            ("cache_n", Json::from(result.prefix_reused_tokens)),
            ("prefix_hit", Json::from(result.prefix_hit)),
        ],
        StreamKind::Chat => vec![
            ("id", Json::from(id)),
            ("object", Json::from("chat.completion.chunk")),
            ("created", Json::from(created)),
            ("model", Json::from(model_id)),
            (
                "choices",
                Json::Array(vec![Json::object(vec![
                    ("index", Json::from(0_u64)),
                    ("delta", Json::Object(Vec::new())),
                    ("finish_reason", Json::from(finish_reason)),
                ])]),
            ),
            ("usage", usage_json(result)),
            ("timings", timings_json(result)),
            ("cache_n", Json::from(result.prefix_reused_tokens)),
            ("prefix_hit", Json::from(result.prefix_hit)),
        ],
    };
    if let Some(spec) = &result.spec {
        fields.push(("spec", spec_json(spec)));
    }
    Json::object(fields)
}

fn stream_generation(
    core: &mut Core,
    stream: &mut TcpStream,
    request: &GenerationRequest,
    id: &str,
    created: u64,
    kind: StreamKind,
) {
    if start_sse(stream).is_err() {
        return;
    }
    let model_id = core.model_id.clone();
    if kind == StreamKind::Chat {
        let role_chunk = Json::object(vec![
            ("id", Json::from(id)),
            ("object", Json::from("chat.completion.chunk")),
            ("created", Json::from(created)),
            ("model", Json::from(model_id.clone())),
            (
                "choices",
                Json::Array(vec![Json::object(vec![
                    ("index", Json::from(0_u64)),
                    (
                        "delta",
                        Json::object(vec![("role", Json::from("assistant"))]),
                    ),
                    ("finish_reason", Json::Null),
                ])]),
            ),
        ]);
        if write_sse(stream, &role_chunk).is_err() {
            return;
        }
    }
    let mut failed = false;
    let result = run_generation(core, request, |piece| {
        if failed {
            return;
        }
        let chunk = stream_chunk(kind, &model_id, id, created, piece);
        if write_sse(stream, &chunk).is_err() {
            failed = true;
        }
    });
    if failed {
        return;
    }
    match result {
        Ok(result) => {
            let final_event = stream_final(kind, &model_id, id, created, request, &result);
            if write_sse(stream, &final_event).is_ok() {
                write_sse_done(stream);
            }
        }
        Err(error) => {
            let mapped = map_infer_error(error);
            let body = error_body(mapped.status, error_kind(mapped.status), &mapped.message);
            if write_sse(stream, &body).is_ok() {
                write_sse_done(stream);
            }
        }
    }
}

fn handle_completion(core: &mut Core, stream: &mut TcpStream, body: &[u8]) {
    let request = match parse_completion_request(core, body) {
        Ok(request) => request,
        Err(error) => {
            let _ = write_error_response(stream, error.status, &error.message);
            return;
        }
    };
    let id = core.next_id("cmpl");
    let created = unix_seconds();
    if request.stream {
        stream_generation(core, stream, &request, &id, created, StreamKind::Completion);
        return;
    }
    match run_generation(core, &request, |_| {}) {
        Ok(result) => {
            let response = completion_response(core, &id, &request, &result);
            let _ = write_json_response(stream, 200, &response);
        }
        Err(error) => {
            let mapped = map_infer_error(error);
            let _ = write_error_response(stream, mapped.status, &mapped.message);
        }
    }
}

fn handle_openai_completions(core: &mut Core, stream: &mut TcpStream, body: &[u8]) {
    let request = match parse_openai_completions_request(core, body) {
        Ok(request) => request,
        Err(error) => {
            let _ = write_error_response(stream, error.status, &error.message);
            return;
        }
    };
    let id = core.next_id("cmpl");
    let created = unix_seconds();
    if request.stream {
        stream_generation(
            core,
            stream,
            &request,
            &id,
            created,
            StreamKind::OpenAiCompletions,
        );
        return;
    }
    match run_generation(core, &request, |_| {}) {
        Ok(result) => {
            let response = openai_completions_response(core, &id, created, &request, &result);
            let _ = write_json_response(stream, 200, &response);
        }
        Err(error) => {
            let mapped = map_infer_error(error);
            let _ = write_error_response(stream, mapped.status, &mapped.message);
        }
    }
}

fn handle_chat_completions(core: &mut Core, stream: &mut TcpStream, body: &[u8]) {
    let request = match parse_chat_request(core, body) {
        Ok(request) => request,
        Err(error) => {
            let _ = write_error_response(stream, error.status, &error.message);
            return;
        }
    };
    let id = core.next_id("chatcmpl");
    let created = unix_seconds();
    if request.stream {
        stream_generation(core, stream, &request, &id, created, StreamKind::Chat);
        return;
    }
    match run_generation(core, &request, |_| {}) {
        Ok(result) => {
            let response = chat_completions_response(core, &id, created, &request, &result);
            let _ = write_json_response(stream, 200, &response);
        }
        Err(error) => {
            let mapped = map_infer_error(error);
            let _ = write_error_response(stream, mapped.status, &mapped.message);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn head(request: &str) -> Result<RequestHead, String> {
        // Production slices the header block before the final CRLFCRLF.
        let block = request.strip_suffix("\r\n\r\n").unwrap_or(request);
        parse_head(block.as_bytes())
    }

    #[test]
    fn parses_get_health_request_and_strips_query() {
        let parsed =
            head("GET /health?verbose=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").expect("head");
        assert_eq!(parsed.method, "GET");
        assert_eq!(parsed.path, "/health");
        assert_eq!(parsed.content_length, 0);
        assert!(!parsed.expect_continue);
    }

    #[test]
    fn parses_post_content_length_and_expect_continue() {
        let parsed = head(
            "POST /completion HTTP/1.1\r\nHost: x\r\nContent-Length: 42\r\nExpect: 100-continue\r\n\r\n",
        )
        .expect("head");
        assert_eq!(parsed.method, "POST");
        assert_eq!(parsed.path, "/completion");
        assert_eq!(parsed.content_length, 42);
        assert!(parsed.expect_continue);
    }

    #[test]
    fn rejects_malformed_heads() {
        for bad_head in [
            "GET /health\r\n\r\n",
            "GET /health HTTP/2.0\r\n\r\n",
            "GET health HTTP/1.1\r\n\r\n",
            "GET /health HTTP/1.1 extra\r\n\r\n",
            "GET /health HTTP/1.1\r\nContent-Length: -1\r\n\r\n",
            "GET /health HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\n",
            "POST /completion HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n",
            "GET /health HTTP/1.1\r\nBad Header: x\r\n\r\n",
            "GET /health HTTP/1.1\r\nNoColon\r\n\r\n",
        ] {
            assert!(
                head(bad_head).is_err(),
                "expected rejection for {bad_head:?}"
            );
        }
    }

    #[test]
    fn applies_pinned_prefix_only_when_missing() {
        let prefix = "STATIC PREFIX\n";
        assert_eq!(
            apply_pinned_prefix("tail".to_string(), Some(prefix)),
            "STATIC PREFIX\ntail"
        );
        assert_eq!(
            apply_pinned_prefix("STATIC PREFIX\ntail".to_string(), Some(prefix)),
            "STATIC PREFIX\ntail"
        );
        assert_eq!(apply_pinned_prefix("tail".to_string(), None), "tail");
    }

    #[test]
    fn renders_chatml_qwen_template() {
        let messages = vec![
            ChatMessage {
                role: "system".to_string(),
                content: "You are helpful.".to_string(),
            },
            ChatMessage {
                role: "user".to_string(),
                content: "Hi".to_string(),
            },
        ];
        assert_eq!(
            render_chatml(&messages),
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn parses_messages_and_rejects_bad_shapes() {
        let value = Json::parse(
            r#"{"messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}]}"#,
        )
        .expect("json");
        let messages = parse_messages(&value).expect("messages");
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        for bad in [
            r#"{"messages":[]}"#,
            r#"{"messages":{}}"#,
            r#"{"messages":[{"role":"user"}]}"#,
            r#"{"messages":[{"role":"hacker","content":"x"}]}"#,
            r#"{"messages":[{"role":"user","content":5}]}"#,
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"x"}]}]}"#,
        ] {
            let value = Json::parse(bad).expect("json");
            assert!(
                parse_messages(&value).is_err(),
                "expected rejection for {bad}"
            );
        }
    }

    #[test]
    fn timings_include_required_fields_and_cache_split() {
        let result = GenerateResult {
            prompt_tokens: 100,
            tokens: vec![1, 2, 3],
            text: "abc".to_string(),
            prefill: Duration::from_millis(50),
            decode: Duration::from_millis(100),
            prefix_reused_tokens: 80,
            prefix_hit: true,
            spec: None,
        };
        let timings = timings_json(&result);
        assert_eq!(timings.get("prompt_n"), Some(&Json::Uint(20)));
        assert_eq!(timings.get("predicted_n"), Some(&Json::Uint(3)));
        assert_eq!(timings.get("cache_n"), Some(&Json::Uint(80)));
        let prompt_ms = match timings.get("prompt_ms") {
            Some(Json::Float(value)) => *value,
            other => panic!("missing prompt_ms: {other:?}"),
        };
        assert!((prompt_ms - 50.0).abs() < 1e-9);
        let rate = match timings.get("predicted_per_second") {
            Some(Json::Float(value)) => *value,
            other => panic!("missing predicted_per_second: {other:?}"),
        };
        assert!((rate - 30.0).abs() < 1e-9);
    }

    #[test]
    fn budget_parsing_is_bounded_by_ctx_limit() {
        let ctx = 64;
        let cases: [(&str, bool); 7] = [
            (r#"{"n_predict":-1}"#, true),
            (r#"{"n_predict":64}"#, true),
            (r#"{"n_predict":65}"#, false),
            (r#"{"n_predict":0}"#, false),
            (r#"{"n_predict":1.5}"#, false),
            (r#"{"n_predict":"8"}"#, false),
            (r#"{"n_predict":-2}"#, false),
        ];
        for (source, ok) in cases {
            let value = Json::parse(source).expect("json");
            let parsed = parse_budget_keys(&value, &["n_predict"], ctx, true);
            assert_eq!(parsed.is_ok(), ok, "source {source}");
        }
        let value = Json::parse(r#"{"max_tokens":-1}"#).expect("json");
        assert!(parse_budget_keys(&value, &["max_tokens"], ctx, false).is_err());
    }

    #[test]
    fn read_line_bounded_caps_and_recovers() {
        let data = "first\nsecond\r\n".as_bytes();
        let mut reader = io::BufReader::with_capacity(4, data);
        match read_line_bounded(&mut reader, 64).expect("line") {
            LineOutcome::Line(line) => assert_eq!(line, b"first"),
            _ => panic!("expected first line"),
        }
        match read_line_bounded(&mut reader, 64).expect("line") {
            LineOutcome::Line(line) => assert_eq!(line, b"second"),
            _ => panic!("expected second line"),
        }
        assert!(matches!(
            read_line_bounded(&mut reader, 64).expect("eof"),
            LineOutcome::Eof
        ));

        let long = "x".repeat(128);
        let data = format!("{long}\nok\n");
        let mut reader = io::BufReader::new(data.as_bytes());
        assert!(matches!(
            read_line_bounded(&mut reader, 16).expect("limit"),
            LineOutcome::TooLong
        ));
        match read_line_bounded(&mut reader, 16).expect("recover") {
            LineOutcome::Line(line) => assert_eq!(line, b"ok"),
            _ => panic!("expected recovery line"),
        }
    }
}
