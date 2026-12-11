//! Serving policy and sampling defaults, independent of the inference backend.
use crate::{logging, sampler::{SamplingParams, SamplingPipeline, Stage}};
use anyhow::{Context, Result, bail, ensure};
use clap::Args;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

#[derive(Args, Debug)]
pub struct ServiceArgs {
    /// Bearer API keys; repeat the flag for rotation. BLAZE_API_KEY also supported
    #[arg(long, env = "BLAZE_API_KEY", hide_env_values = true)]
    pub api_key: Vec<String>,
    /// File with one API key per line (blank lines ignored)
    #[arg(long)]
    pub api_key_file: Option<PathBuf>,
    /// Maximum accepted generations, including queued ones; overload returns HTTP 429
    #[arg(long, default_value_t = 256)]
    pub max_queued_requests: usize,
    /// Maximum concurrent HTTP requests including their streaming bodies
    #[arg(long, default_value_t = 256)]
    pub max_concurrent_requests: usize,
    /// End-to-end request deadline, including queue/prefill/decode; 0 disables it
    #[arg(long, default_value_t = 1800.0)]
    pub request_timeout: f64,
    /// Maximum graceful shutdown drain time after SIGINT/SIGTERM, in seconds
    #[arg(long, default_value_t = 30.0)]
    pub shutdown_timeout: f64,
    /// Maximum request body in MiB
    #[arg(long, default_value_t = 64)]
    pub max_request_body_mib: usize,
    /// Allowed CORS origins, comma separated; '*' allows all, 'none' disables CORS
    #[arg(long, default_value = "*")]
    pub allowed_origins: String,
    /// Error, warn, info (important events), debug (every step), trace (every token)
    #[arg(long, value_enum, default_value = "info")]
    pub log_level: logging::Level,
    #[arg(long, value_enum, default_value = "text")]
    pub log_format: logging::Format,
    #[arg(long, value_enum, default_value = "auto")]
    pub log_color: logging::Color,
    /// Disable per-request lifecycle logs (metrics continue)
    #[arg(long)]
    pub disable_log_requests: bool,
    /// Log bounded request payload previews (control characters are escaped)
    #[arg(long, alias = "enable-log-requests")]
    pub log_inputs: bool,
    /// Log bounded response payload previews
    #[arg(long, alias = "enable-log-outputs")]
    pub log_outputs: bool,
    /// Maximum characters in payload previews
    #[arg(long, default_value_t = 1000)]
    pub max_log_len: usize,
    /// Scheduler summary interval in seconds; 0 disables periodic summaries
    #[arg(long, default_value_t = 5.0, env = "BLAZE_STATS_SECS")]
    pub log_stats_interval: f64,
    /// Per-request progress interval in seconds; 0 only logs start/first-token/end
    #[arg(long, default_value_t = 5.0)]
    pub request_log_interval: f64,
    /// Instrument prefill GPU phases (adds CUDA events); debug mode also enables it
    #[arg(long)]
    pub profile_prefill: bool,
    /// Generation defaults: auto reads model/generation_config.json; none uses Blaze defaults; or a JSON path
    #[arg(long, default_value = "auto")]
    pub generation_config: String,
    /// JSON sampling defaults over generation_config (explicit CLI and request parameters take precedence)
    #[arg(long, alias = "preferred-sampling-params")]
    pub override_generation_config: Option<String>,
    /// JSON sampling defaults for chat requests with thinking off, for example
    /// {"temperature":0.7,"top_p":0.8,"presence_penalty":1.5}. Request parameters take precedence.
    #[arg(long)]
    pub instruct_sampling: Option<String>,
    /// Ignore per-request sampling distribution overrides (samplers, temperature, top_p, top_k, min_p, penalties,
    /// top_nsigma, top_h) and always enforce server defaults (or --instruct-sampling when thinking is off).
    #[arg(long)]
    pub lock_sampling: bool,
    /// Ordered sampling stages, as a comma-separated list or JSON array
    #[arg(long)]
    pub samplers: Option<SamplingPipeline>,
    #[arg(long)]
    pub top_nsigma: Option<f32>,
    #[arg(long)]
    pub top_h: Option<f32>,
    #[arg(long, allow_hyphen_values = true)]
    pub frequency_penalty: Option<f32>,
    #[arg(long)]
    pub repetition_penalty: Option<f32>,
    #[arg(long)]
    pub seed: Option<u64>,
    #[arg(long)]
    pub min_tokens: Option<usize>,
}

impl ServiceArgs {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.max_queued_requests > 0, "--max-queued-requests must be positive");
        ensure!(self.max_concurrent_requests > 0, "--max-concurrent-requests must be positive");
        ensure!(self.max_concurrent_requests <= tokio::sync::Semaphore::MAX_PERMITS, "--max-concurrent-requests is too large");
        ensure!(self.max_log_len <= 1_000_000, "--max-log-len is at most 1000000 characters");
        ensure!(
            self.frequency_penalty.is_none_or(|v| v.is_finite() && (-2.0..=2.0).contains(&v)),
            "--frequency-penalty must be finite and in [-2,2]"
        );
        ensure!(self.repetition_penalty.is_none_or(|v| v.is_finite() && v > 0.), "--repetition-penalty must be finite and positive");
        ensure!((1..=4096).contains(&self.max_request_body_mib), "--max-request-body-mib must be in 1..=4096");
        for (k, x) in [
            ("request-timeout", self.request_timeout),
            ("shutdown-timeout", self.shutdown_timeout),
            ("log-stats-interval", self.log_stats_interval),
            ("request-log-interval", self.request_log_interval),
        ] {
            ensure!(x.is_finite() && (0.0..=31_536_000.0).contains(&x), "--{k} must be finite, nonnegative, and at most one year");
        }
        Ok(())
    }

    pub fn logging(&self) -> logging::Options {
        logging::Options {
            level: self.log_level,
            format: self.log_format,
            color: self.log_color,
            requests: !self.disable_log_requests,
            inputs: self.log_inputs,
            outputs: self.log_outputs,
            max_len: self.max_log_len,
            stats_secs: self.log_stats_interval,
            progress_secs: self.request_log_interval,
            profile_prefill: self.profile_prefill || self.log_level >= logging::Level::Debug,
        }
    }

    pub fn keys(&self) -> Result<Vec<String>> {
        let mut keys = self.api_key.clone();
        if let Some(path) = &self.api_key_file {
            keys.extend(
                std::fs::read_to_string(path)
                    .with_context(|| format!("API key file {}", path.display()))?
                    .lines()
                    .map(str::trim)
                    .filter(|x| !x.is_empty())
                    .map(str::to_owned),
            );
        }
        ensure!(
            keys.iter().all(|k| !k.trim().is_empty() && !k.chars().any(char::is_control)),
            "API keys must be nonempty and contain no control characters"
        );
        keys.sort();
        keys.dedup();
        Ok(keys)
    }

    pub fn sampling(&self, model: &Path, overrides: &Value) -> Result<SamplingParams> {
        Ok(params_of(&self.sampling_value(model, overrides)?))
    }

    /// Defaults of chat requests with thinking off: --instruct-sampling over `sampling` (None without the flag).
    pub fn instruct_sampling(&self, model: &Path, overrides: &Value) -> Result<Option<SamplingParams>> {
        let Some(s) = &self.instruct_sampling else { return Ok(None) };
        let mut defaults = self.sampling_value(model, overrides)?;
        merge_sampling(&mut defaults, &serde_json::from_str(s).context("--instruct-sampling must be a JSON object")?, true)?;
        validate_sampling(&defaults).map_err(anyhow::Error::msg)?;
        let params = params_of(&defaults);
        validate_pipeline_fields(&serde_json::from_str::<Value>(s)?, &params.samplers)?;
        Ok(Some(params))
    }

    fn sampling_value(&self, model: &Path, overrides: &Value) -> Result<Value> {
        let mut defaults = json!({"temperature": 0.8, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "presence_penalty": 0.5, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "min_tokens": 0});
        let path = match self.generation_config.as_str() {
            "auto" => Some(model.join("generation_config.json")).filter(|p| p.exists()),
            "none" => None,
            value => {
                let p = PathBuf::from(value);
                Some(if p.is_dir() { p.join("generation_config.json") } else { p })
            }
        };
        if let Some(path) = path {
            let value: Value =
                serde_json::from_str(&std::fs::read_to_string(&path).with_context(|| format!("generation config {}", path.display()))?)?;
            merge_sampling(&mut defaults, &value, false)?;
        }
        if let Some(s) = &self.override_generation_config {
            merge_sampling(&mut defaults, &serde_json::from_str(s).context("--override-generation-config must be a JSON object")?, true)?;
        }
        merge_sampling(&mut defaults, overrides, true)?;
        if let Some(x) = self.frequency_penalty {
            defaults["frequency_penalty"] = json!(x);
        }
        if let Some(x) = self.repetition_penalty {
            defaults["repetition_penalty"] = json!(x);
        }
        if let Some(x) = self.seed {
            defaults["seed"] = json!(x);
        }
        if let Some(x) = self.min_tokens {
            defaults["min_tokens"] = json!(x);
        }
        if let Some(stages) = &self.samplers { defaults["samplers"] = json!(stages); }
        if let Some(n) = self.top_nsigma { defaults["top_nsigma"] = json!(n); }
        if let Some(h) = self.top_h { defaults["top_h"] = json!(h); }
        validate_sampling(&defaults).map_err(anyhow::Error::msg)?;
        let pipeline = params_of(&defaults).samplers;
        let mut explicit = overrides.clone();
        if let Some(s) = &self.override_generation_config {
            let mut merged: Value = serde_json::from_str(s)?;
            merge_sampling(&mut merged, &explicit, true)?;
            explicit = merged;
        }
        for (key, value) in [
            ("frequency_penalty", self.frequency_penalty.map(|v| json!(v))),
            ("repetition_penalty", self.repetition_penalty.map(|v| json!(v))),
            ("top_nsigma", self.top_nsigma.map(|v| json!(v))),
            ("top_h", self.top_h.map(|v| json!(v))),
        ] {
            if let Some(v) = value { explicit[key] = v; }
        }
        validate_pipeline_fields(&explicit, &pipeline)?;
        Ok(defaults)
    }
}

/// Sampling parameters of validated defaults.
fn params_of(defaults: &Value) -> SamplingParams {
    SamplingParams {
        samplers: defaults.get("samplers").filter(|v| !v.is_null()).map(|v| SamplingPipeline::from_value(v).expect("validated pipeline")).unwrap_or_default(),
        top_nsigma: defaults["top_nsigma"].as_f64().unwrap_or(1.0) as f32,
        top_h: defaults["top_h"].as_f64().unwrap_or(0.4) as f32,
        temperature: defaults["temperature"].as_f64().unwrap() as f32,
        top_p: defaults["top_p"].as_f64().unwrap() as f32,
        top_k: defaults["top_k"].as_i64().unwrap() as i32,
        min_p: defaults["min_p"].as_f64().unwrap() as f32,
        presence_penalty: defaults["presence_penalty"].as_f64().unwrap() as f32,
        frequency_penalty: defaults["frequency_penalty"].as_f64().unwrap() as f32,
        repetition_penalty: defaults["repetition_penalty"].as_f64().unwrap() as f32,
        min_tokens: defaults["min_tokens"].as_u64().unwrap() as usize,
        seed: defaults.get("seed").and_then(Value::as_u64),
        ..Default::default()
    }
}

const SAMPLING_KEYS: &[&str] =
    &["temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "min_tokens", "seed", "samplers", "top_nsigma", "top_h"];

fn merge_sampling(out: &mut Value, value: &Value, strict: bool) -> Result<()> {
    let obj = value.as_object().context("generation defaults must be a JSON object")?;
    for (k, v) in obj {
        if SAMPLING_KEYS.contains(&k.as_str()) {
            if !v.is_null() {
                out[k] = v.clone();
            }
        } else if strict {
            bail!("unsupported sampling default '{k}'");
        }
    }
    Ok(())
}

/// Used for defaults and requests alike; wrong types must never silently fall back to defaults.
#[derive(Debug)]
pub struct SamplingError {
    pub field: &'static str,
    pub message: String,
}

impl std::fmt::Display for SamplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

pub fn validate_sampling(value: &Value) -> std::result::Result<(), SamplingError> {
    let error = |field, message| SamplingError { field, message };
    if let Some(v) = value.get("samplers").filter(|v| !v.is_null()) {
        SamplingPipeline::from_value(v).map_err(|e| error("samplers", e.to_string()))?;
    }
    for k in ["temperature", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "top_nsigma", "top_h"] {
        let Some(v) = value.get(k).filter(|v| !v.is_null()) else { continue };
        let x = v
            .as_f64()
            .filter(|x| x.is_finite() && (*x as f32).is_finite())
            .ok_or_else(|| error(k, format!("{k} must be a finite number")))?;
        let valid = match k {
            "temperature" | "top_nsigma" => x >= 0.,
            "top_h" => (x as f32) > 0. && x <= 1.,
            "top_p" => x > 0. && x <= 1.,
            "min_p" => (0. ..=1.).contains(&x),
            "repetition_penalty" => x > 0.,
            _ => (-2. ..=2.).contains(&x),
        };
        if !valid {
            return Err(error(k, format!("{k} is outside its supported range")));
        }
    }
    if let Some(v) = value.get("top_k").filter(|v| !v.is_null()) {
        if v.as_i64().is_none_or(|n| n < -1 || n > i32::MAX as i64) {
            return Err(error("top_k", "top_k must be an integer in [-1, 2147483647] (0 and -1 disable the cutoff)".into()));
        }
    }
    for k in ["seed", "min_tokens"] {
        if value.get(k).is_some_and(|v| !v.is_null() && v.as_u64().is_none()) {
            return Err(error(k, format!("{k} must be a nonnegative integer")));
        }
    }
    Ok(())
}

pub fn validate_pipeline_fields(value: &Value, pipeline: &SamplingPipeline) -> Result<()> {
    for (key, stage, neutral) in [
        ("temperature", Stage::Temperature, 1.0), ("top_k", Stage::TopK, 0.0),
        ("top_p", Stage::TopP, 1.0), ("min_p", Stage::MinP, 0.0),
        ("presence_penalty", Stage::Penalties, 0.0), ("frequency_penalty", Stage::Penalties, 0.0),
        ("repetition_penalty", Stage::Penalties, 1.0), ("top_nsigma", Stage::TopNsigma, -1.0),
        ("top_h", Stage::TopH, 1.0),
    ] {
        if let Some(x) = value.get(key).and_then(Value::as_f64) {
            let disabled = x == neutral || (key == "top_k" && x <= 0.0);
            ensure!(disabled || pipeline.contains(stage), "{key} is active but its stage is missing from samplers");
        }
    }
    if value.get("logit_bias").and_then(Value::as_object).is_some_and(|v| !v.is_empty()) {
        ensure!(pipeline.contains(Stage::LogitBias), "logit_bias is active but its stage is missing from samplers");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(clap::Parser)]
    struct TestCli {
        #[command(flatten)]
        args: ServiceArgs,
    }
    #[test]
    fn sampling_pipeline_defaults_and_explicit_omitted_stages() {
        use clap::Parser;
        let cli = TestCli::parse_from(["test", "--generation-config", "none", "--samplers", "top_nsigma,temperature"]);
        let p = cli.args.sampling(Path::new("."), &json!({})).unwrap();
        assert_eq!(p.samplers.0, vec![Stage::TopNsigma, Stage::Temperature]);
        assert_eq!(p.top_nsigma, 1.0);
        assert!(cli.args.sampling(Path::new("."), &json!({"top_p":0.8})).is_err());
        assert!(validate_pipeline_fields(&json!({"top_k":-1, "top_p":1.0}), &p.samplers).is_ok());
        for value in [json!({"samplers":["unknown"]}), json!({"samplers":["top_h","top_h"]}),
            json!({"top_h":0}), json!({"top_h":1.1}), json!({"top_nsigma":-0.1})] {
            assert!(validate_sampling(&value).is_err(), "{value}");
        }
    }

    #[test]
    fn invalid_types_never_become_defaults() {
        for v in [json!({"temperature":"cold"}), json!({"top_k":1.2}), json!({"seed":-1}), json!({"min_p":2}), json!({"temperature":1e300})]
        {
            assert!(validate_sampling(&v).is_err(), "{v}");
        }
        assert!(validate_sampling(&json!({"temperature":0, "top_k":-1, "seed":0})).is_ok());
        assert_eq!(validate_sampling(&json!({"temperature":-1})).unwrap_err().field, "temperature");
    }
    #[test]
    fn unsupported_model_metadata_is_ignored_but_overrides_are_strict() {
        let mut out = json!({"temperature":1.0});
        merge_sampling(&mut out, &json!({"temperature":0.7,"eos_token_id":[1,2]}), false).unwrap();
        assert_eq!(out["temperature"], 0.7);
        assert!(merge_sampling(&mut out, &json!({"temperatur":0.7}), true).is_err());
    }
    #[test]
    fn defaults_follow_model_then_json_then_cli_and_preserve_zeroes() {
        use clap::Parser;
        let dir = std::env::temp_dir().join(format!("blaze-generation-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("generation_config.json"), r#"{"temperature":0.6,"top_p":0.9,"presence_penalty":0.2,"eos_token_id":123}"#)
            .unwrap();
        let cli = TestCli::parse_from([
            "test",
            "--override-generation-config",
            r#"{"temperature":0.7,"top_p":0.8}"#,
            "--frequency-penalty",
            "-0.1",
            "--seed",
            "0",
        ]);
        let defaults = cli.args.sampling(&dir, &json!({"temperature":0.0,"presence_penalty":0.0})).unwrap();
        assert_eq!(defaults.temperature, 0.0);
        assert_eq!(defaults.top_p, 0.8);
        assert_eq!(defaults.presence_penalty, 0.0);
        assert_eq!(defaults.frequency_penalty, -0.1);
        assert_eq!(defaults.seed, Some(0));
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn instruct_defaults_go_over_the_thinking_ones() {
        use clap::Parser;
        let none = TestCli::parse_from(["test", "--generation-config", "none"]);
        assert!(none.args.instruct_sampling(Path::new("."), &json!({})).unwrap().is_none());
        let cli = TestCli::parse_from([
            "test",
            "--generation-config",
            "none",
            "--instruct-sampling",
            r#"{"temperature":0.7,"top_p":0.8,"presence_penalty":1.5}"#,
        ]);
        let cli_flags = json!({"temperature":0.6,"top_k":20,"presence_penalty":0.0});
        let thinking = cli.args.sampling(Path::new("."), &cli_flags).unwrap();
        let instruct = cli.args.instruct_sampling(Path::new("."), &cli_flags).unwrap().unwrap();
        assert_eq!((thinking.temperature, thinking.presence_penalty), (0.6, 0.0));
        assert_eq!((instruct.temperature, instruct.top_p, instruct.top_k, instruct.presence_penalty), (0.7, 0.8, 20, 1.5));
        let bad = TestCli::parse_from(["test", "--instruct-sampling", r#"{"temperatur":0.7}"#]);
        assert!(bad.args.instruct_sampling(Path::new("."), &json!({})).is_err());
    }
}
