//! Parser names SGLang ports from Python, where Dynamo's parsers split output
//! differently. Every other name goes to Dynamo.

mod deepseek_v4;
mod glm45;
mod kimi_k3;
mod qwen3;

pub(crate) use self::kimi_k3::KimiK3Detector;
use super::ThinkConfig;

const MISTRAL_THINK: crate::think::TagConfig = crate::think::TagConfig {
    start: "[THINK]",
    end: "[/THINK]",
    tool_start: Some("[TOOL_CALLS]"),
    tool_start_at_line_start: false,
};

/// The detector a `--reasoning-parser` name selects.
pub(crate) fn think_config(reasoning_parser: &str) -> Option<ThinkConfig> {
    match reasoning_parser {
        "deepseek-v4" => Some(ThinkConfig::Tags(deepseek_v4::THINK)),
        "deepseek-v41" => Some(ThinkConfig::Tags(deepseek_v4::THINK_V41)),
        "glm45" => Some(ThinkConfig::Tags(glm45::THINK)),
        "kimi_k3" => Some(ThinkConfig::KimiK3),
        "mistral" => Some(ThinkConfig::Tags(MISTRAL_THINK)),
        "qwen3" => Some(ThinkConfig::Tags(qwen3::THINK)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::think::{ReasoningOptions, TagDetector};

    #[test]
    fn mistral_think_streaming_and_tool_interruption() {
        let opts = ReasoningOptions { stream_reasoning: true, ..Default::default() };
        let input = "[THINK]step 1\nstep 2[/THINK]Answer";
        let mut d = TagDetector::new(MISTRAL_THINK, &opts);
        let (mut r, mut c) = (String::new(), String::new());
        for ch in input.chars() {
            let (a, b) = d.push(&ch.to_string());
            r.push_str(&a);
            c.push_str(&b);
        }
        let (a, b) = d.finish();
        assert_eq!((r + &a, c + &b), ("step 1\nstep 2".into(), "Answer".into()));

        let mut d2 = TagDetector::new(MISTRAL_THINK, &opts);
        assert_eq!(d2.parse("[THINK]plan[TOOL_CALLS]fn[ARGS]{}"), ("plan".into(), "[TOOL_CALLS]fn[ARGS]{}".into()));
    }
}
