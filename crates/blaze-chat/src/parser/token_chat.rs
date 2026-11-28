use super::{ChatEvent, ChatFinishReason, ChatToolCallDelta};
use serde_json::Value;

#[derive(Clone, Copy)]
pub struct TokenChatMarkers {
    pub assistant: u32,
    pub reasoning: u32,
    pub content: u32,
    pub invoke: u32,
    pub end: u32,
}

pub struct TokenChatOutput<'a> {
    markers: TokenChatMarkers,
    names: &'a [String],
    calls: Vec<ChatToolCallDelta>,
    header: bool,
    invocation: bool,
    reasoning: bool,
    pending: Vec<u8>,
}

impl<'a> TokenChatOutput<'a> {
    pub fn new(markers: TokenChatMarkers, names: &'a [String]) -> Self {
        Self {
            markers,
            names,
            calls: Vec::new(),
            header: false,
            invocation: false,
            reasoning: false,
            pending: Vec::new(),
        }
    }

    pub fn push(&mut self, id: u32, bytes: impl FnOnce() -> Vec<u8>) -> Option<ChatEvent> {
        let markers = self.markers;
        if id == markers.invoke {
            self.pending.clear();
            self.header = false;
            self.invocation = true;
            return None;
        }
        if self.invocation {
            if id == markers.end {
                self.finish_call();
            } else {
                self.pending.extend(bytes());
            }
            return None;
        }
        if id == markers.assistant {
            let last = self.flush();
            self.header = !self.names.is_empty();
            return last;
        }
        if id == markers.reasoning || id == markers.content || id == markers.end {
            if self.header {
                self.pending.clear();
                self.header = false;
            }
            let last = self.flush();
            self.reasoning = id == markers.reasoning;
            return last;
        }
        self.pending.extend(bytes());
        if self.header {
            return None;
        }
        match std::str::from_utf8(&self.pending) {
            Ok(_) => self.flush(),
            Err(e) if e.error_len().is_some() => self.flush(),
            Err(_) => None,
        }
    }

    fn finish_call(&mut self) {
        if let Ok(call) = serde_json::from_slice::<Value>(&self.pending)
            && let Some(name) = call["name"].as_str()
            && self.names.iter().any(|item| item == name)
            && call["args"].is_object()
        {
            self.calls.push(ChatToolCallDelta {
                index: self.calls.len() as u32,
                id: Some(format!("call_{}", uuid::Uuid::new_v4().simple())),
                name: Some(name.to_owned()),
                arguments: Some(call["args"].to_string()),
            });
        }
        self.pending.clear();
        self.invocation = false;
        self.reasoning = false;
    }

    pub fn flush(&mut self) -> Option<ChatEvent> {
        if self.pending.is_empty() || self.invocation || self.header {
            return None;
        }
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        let (content, reasoning_content) = if self.reasoning {
            (None, Some(text))
        } else {
            (Some(text), None)
        };
        Some(ChatEvent::Delta {
            choice: 0,
            content,
            reasoning_content,
            tool_calls: None,
            finish_reason: None,
            logprobs: None,
        })
    }

    pub fn finish(self, reason: ChatFinishReason) -> ChatEvent {
        let calls = (!self.calls.is_empty()).then_some(self.calls);
        let reason = if calls.is_some() {
            ChatFinishReason::ToolCalls
        } else {
            reason
        };
        ChatEvent::Delta {
            choice: 0,
            content: None,
            reasoning_content: None,
            tool_calls: calls,
            finish_reason: Some(reason),
            logprobs: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_chat_routes_utf8_and_buffers_multiple_tool_calls() {
        let markers = TokenChatMarkers {
            assistant: 1,
            reasoning: 2,
            content: 3,
            invoke: 4,
            end: 5,
        };
        let names = ["lookup".into()];
        let mut parser = TokenChatOutput::new(markers, &names);
        assert!(parser.push(markers.assistant, Vec::new).is_none());
        assert!(parser.push(0, || b"header".to_vec()).is_none());
        assert!(parser.push(markers.reasoning, Vec::new).is_none());
        assert!(parser.push(0, || vec![0xd0]).is_none());
        assert!(matches!(parser.push(0, || vec![0x90]),
            Some(ChatEvent::Delta { reasoning_content: Some(s), content: None, .. }) if s == "А"));
        for (name, n) in [("lookup", 1), ("unknown", 2), ("lookup", 3)] {
            assert!(parser.push(markers.invoke, Vec::new).is_none());
            assert!(
                parser
                    .push(0, || format!(r#"{{"name":"{name}","args":{{"n":{n}}}}}"#)
                        .into_bytes())
                    .is_none()
            );
            assert!(parser.push(markers.end, Vec::new).is_none());
        }
        let ChatEvent::Delta {
            tool_calls: Some(calls),
            finish_reason: Some(ChatFinishReason::ToolCalls),
            ..
        } = parser.finish(ChatFinishReason::Length)
        else {
            panic!("expected tool calls")
        };
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments.as_deref(), Some(r#"{"n":1}"#));
        assert_eq!(calls[1].arguments.as_deref(), Some(r#"{"n":3}"#));
        assert_eq!((calls[0].index, calls[1].index), (0, 1));
        assert_ne!(calls[0].id, calls[1].id);
    }
}
