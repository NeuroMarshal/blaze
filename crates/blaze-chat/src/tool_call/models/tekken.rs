use crate::tool_call::{Parsed, ToolCallItem, ToolDetector};
use serde_json::Value;

const OPEN: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";
#[derive(Default)]
pub(super) struct Tekken {
    pending: String,
    next: i64,
}
impl ToolDetector for Tekken {
    fn has_tool_call(&self, text: &str) -> bool {
        text.contains(OPEN)
    }
    fn parse_non_stream(&self, text: &str) -> Parsed {
        Self::default().parse_stream(text, true)
    }
    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        self.pending.push_str(text);
        let mut normal = String::new();
        let mut calls = Vec::new();
        loop {
            let Some(pos) = self.pending.find(OPEN) else {
                let keep = if flush {
                    0
                } else {
                    (1..OPEN.len())
                        .rev()
                        .find(|&n| self.pending.ends_with(&OPEN[..n]))
                        .unwrap_or(0)
                };
                normal.extend(self.pending.drain(..self.pending.len() - keep));
                break;
            };
            normal.extend(self.pending.drain(..pos));
            let Some((name, body)) = self.pending[OPEN.len()..].split_once(ARGS) else {
                break;
            };
            let mut json = serde_json::Deserializer::from_str(body).into_iter::<Value>();
            let Some(Ok(Value::Object(_))) = json.next() else {
                break;
            };
            if name.trim().is_empty() {
                break;
            }
            let n = json.byte_offset();
            let consumed = OPEN.len() + name.len() + ARGS.len() + n;
            calls.push(ToolCallItem {
                tool_index: self.next,
                name: name.trim().to_owned(),
                parameters: body[..n].to_owned(),
            });
            self.next += 1;
            self.pending.drain(..consumed);
        }
        if flush {
            normal.push_str(&std::mem::take(&mut self.pending));
        }
        (normal, calls)
    }
}
#[test]
fn split_markers() {
    let input = r#"Да[TOOL_CALLS]foo[ARGS]{"a":"🙂"}[TOOL_CALLS]bar[ARGS]{}"#;
    let (s, c) = Tekken::default().parse_non_stream(input);
    assert_eq!(s, "Да");
    assert_eq!(c.len(), 2);
    for (i, _) in input.char_indices() {
        let mut parser = Tekken::default();
        let (mut text, mut calls) = parser.parse_stream(&input[..i], false);
        let (tail, last) = parser.parse_stream(&input[i..], true);
        text += &tail;
        calls.extend(last);
        assert_eq!((text, calls), (s.clone(), c.clone()));
    }
}
