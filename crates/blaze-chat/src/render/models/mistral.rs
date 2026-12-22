//! Tekken v15 instruction format.
use crate::py::python_json;
use serde_json::{Value, json};
use std::collections::HashMap;

fn content(message: &Value) -> Result<String, String> {
    match &message["content"] {
        Value::String(s) => Ok(s.clone()),
        Value::Null => Ok(String::new()),
        Value::Array(parts) => parts
            .iter()
            .map(|p| match p["type"].as_str() {
                Some("text") => p["text"]
                    .as_str()
                    .map(str::to_owned)
                    .ok_or("missing text".into()),
                Some("image_url" | "input_image" | "image") => Ok("[IMG]".into()),
                _ => Err("unsupported Mistral content part".into()),
            })
            .collect(),
        _ => Err("expected Mistral text or content parts".into()),
    }
}

pub(in crate::render) fn render(
    request: Value,
    defaults: &HashMap<String, Value>,
) -> Result<(String, String), String> {
    let effort = request["chat_template_kwargs"]["reasoning_effort"]
        .as_str()
        .or(request["reasoning_effort"].as_str())
        .or_else(|| defaults.get("reasoning_effort").and_then(Value::as_str))
        .unwrap_or("high");
    if !matches!(effort, "low" | "high" | "max") {
        return Err("reasoning_effort must be low, high or max".into());
    }
    let mut prompt = String::from("<s>");
    let messages = request["messages"].as_array().ok_or("missing messages")?;
    let mut start = 0;
    if let Some(first) = messages.first().filter(|x| x["role"] == "system") {
        prompt += &format!("[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]", content(first)?);
        start += 1;
    }
    if let Some(tools) = request["tools"].as_array().filter(|v| !v.is_empty()) {
        let mut normalized = Vec::new();
        for tool in tools {
            let fun = &tool["function"];
            let mut f = json!({"name":fun["name"].as_str().ok_or("missing tool name")?});
            if !fun["description"].is_null() {
                f["description"] = fun["description"].clone();
            }
            f["parameters"] = fun["parameters"].clone();
            normalized.push(json!({"type":"function","function":f}));
        }
        prompt += &format!(
            "[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]",
            python_json(&Value::Array(normalized), false)
        );
    }
    prompt += &format!("[MODEL_SETTINGS]{{\"reasoning_effort\": \"{effort}\"}}[/MODEL_SETTINGS]");
    for (i, m) in messages.iter().enumerate().skip(start) {
        let text = content(m)?;
        match m["role"].as_str() {
            Some("user") => prompt += &format!("[INST]{text}[/INST]"),
            Some("assistant") => {
                if request["continue_final_message"] == true && i + 1 == messages.len() {
                    return Ok((prompt, text));
                }
                prompt += &text;
                for call in m["tool_calls"].as_array().into_iter().flatten() {
                    let f = &call["function"];
                    let name = f["name"].as_str().ok_or("missing tool call name")?;
                    let args = match &f["arguments"] {
                        Value::String(s) => serde_json::from_str(s)
                            .map_err(|e| format!("bad tool arguments: {e}"))?,
                        v => v.clone(),
                    };
                    prompt += &format!("[TOOL_CALLS]{name}[ARGS]{}", python_json(&args, false));
                }
                prompt += "</s>";
            }
            Some("tool") => prompt += &format!("[TOOL_RESULTS]{text}[/TOOL_RESULTS]"),
            _ => return Err("unsupported role or misplaced system turn".into()),
        }
    }
    Ok((prompt, String::new()))
}

#[test]
fn tekken_history() {
    let (prompt, _) = render(
        json!({"reasoning_effort":"low","messages":[{"role":"user","content":"Hi."},
        {"role":"assistant","tool_calls":[{"function":{"name":"foo","arguments":"{\"a\":1}"}}]},
        {"role":"tool","content":"42"}]}),
        &HashMap::new(),
    )
    .unwrap();
    assert_eq!(
        prompt,
        r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Hi.[/INST][TOOL_CALLS]foo[ARGS]{"a": 1}</s>[TOOL_RESULTS]42[/TOOL_RESULTS]"#
    );
}
