use super::TemplateError;
use crate::ProcessorError;
use minijinja::{Environment, Error, ErrorKind, context, value::Kwargs};
use serde_json::Value;
use std::path::Path;
use std::sync::LazyLock;

static GENERATION_TAGS: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\{%(-?)\s*(?:end)?generation\s*(-?)%\}").expect("generation tag pattern")
});

pub struct MessageTemplate(Environment<'static>);

impl MessageTemplate {
    pub fn load(path: &Path) -> Result<Self, TemplateError> {
        let source = std::fs::read_to_string(path).map_err(|source| TemplateError::Read {
            kind: "chat template",
            path: path.to_owned(),
            source,
        })?;
        Self::compile(&source)
    }

    fn compile(source: &str) -> Result<Self, TemplateError> {
        let source = GENERATION_TAGS.replace_all(source, "{%$1 set _unused = none $2%}");
        let mut env = Environment::new();
        env.add_filter(
            "tojson",
            |value: minijinja::Value, options: Kwargs| -> Result<String, Error> {
                let _: Option<bool> = options.get("sort_keys")?;
                let _: Option<minijinja::Value> = options.get("separators")?;
                options.assert_all_used()?;
                serde_json::to_string(&value)
                    .map_err(|err| Error::new(ErrorKind::InvalidOperation, err.to_string()))
            },
        );
        env.add_function("raise_exception", |message: String| -> Result<(), Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        env.add_template_owned("chat", source.into_owned())
            .map_err(|err| TemplateError::Renderer {
                message: err.to_string(),
            })?;
        Ok(Self(env))
    }

    pub fn render(&self, body: &Value) -> Result<String, ProcessorError> {
        let mut messages = body["messages"].clone();
        let messages = messages.as_array_mut().ok_or("messages must be an array")?;
        if messages.is_empty() {
            return Err("messages must not be empty".into());
        }
        for msg in messages.iter_mut() {
            if !msg.is_object() {
                return Err("each chat message must be an object".into());
            }
            if msg["role"] == "developer" {
                msg["role"] = Value::from("system");
            }
            if let Some(calls) = msg["tool_calls"].as_array_mut() {
                for call in calls {
                    if let Some(args) = call["function"]["arguments"].as_str() {
                        call["function"]["arguments"] = serde_json::from_str(args)
                            .map_err(|err| format!("tool call arguments must be JSON: {err}"))?;
                    }
                }
            }
        }
        let effort = body["chat_template_kwargs"]
            .get("reasoning_effort")
            .filter(|value| !value.is_null())
            .or_else(|| body.get("reasoning_effort"))
            .unwrap_or(&Value::Null);
        self.0.get_template("chat").and_then(|template| template.render(context! {
            messages => messages, tools => body["tools"], reasoning_effort => effort, add_generation_prompt => true,
        })).map_err(|err| ProcessorError::InvalidRequest(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn message_template_preserves_tool_history_and_can_be_reused() {
        let template = MessageTemplate::compile(concat!(
            "{%- generation -%}{{messages[0].role}}:",
            "{{messages[1].tool_calls[0].function.arguments.city}}:",
            "{{messages[2].tool_call_id}}:{{reasoning_effort}}{%- endgeneration -%}"
        ))
        .unwrap();
        let mut body = json!({
            "messages": [
                {"role": "developer", "content": "Policy"},
                {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {
                    "name": "lookup", "arguments": "{\"city\":\"Helsinki\"}"
                }}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Result"}
            ],
            "reasoning_effort": "low",
            "chat_template_kwargs": {"reasoning_effort": "high"}
        });
        assert_eq!(
            template.render(&body).unwrap(),
            "system:Helsinki:call_1:high"
        );
        body["messages"][1]["tool_calls"][0]["function"]["arguments"] =
            json!("{\"city\":\"Oslo\"}");
        assert_eq!(template.render(&body).unwrap(), "system:Oslo:call_1:high");
        body["messages"][1]["tool_calls"][0]["function"]["arguments"] = json!("{");
        assert!(
            template
                .render(&body)
                .unwrap_err()
                .to_string()
                .contains("tool call arguments")
        );
    }
}
