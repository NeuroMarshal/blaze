//! Tokenizers (native multi-threaded Tekken v15 and Hugging Face `tokenizer.json`) and stop tokens.

pub(crate) mod tekken;
use anyhow::{Result, anyhow};
use rayon::prelude::*;
use serde_json::Value;
use std::path::Path;
use std::sync::Arc;

enum Codec {
    Tekken(Arc<tekken::TekkenCodec>),
    Hf {
        tok: tokenizers::Tokenizer,
        /// True when splitting long prompts on `\n` + ASCII alphanumeric is bit-exact for this HF BPE.
        parallel_safe: bool,
    },
}

pub struct Text {
    codec: Codec,
    pub eos: Vec<u32>,
    pub(crate) image_placeholder: Option<u32>,
    /// the raw bytes of every token (built on first use for HF tokenizers)
    bytes: std::sync::OnceLock<Vec<Box<[u8]>>>,
}

/// Natural Unicode-block token clustering (zero hardcoded language presets): maps every vocab token to its coarse
/// Unicode block (0 = ASCII/byte-level, non-ASCII folded by contiguous block) and keeps per-block token IDs in
/// ascending BPE merge-rank (corpus frequency) order.
#[derive(Clone, Default)]
pub struct VocabClusters {
    pub token_cluster: Vec<u16>,
    pub ranked: std::collections::HashMap<u16, Vec<i32>>,
}

impl VocabClusters {
    pub fn cluster_of(&self, id: i32) -> u16 {
        if id >= 0 && (id as usize) < self.token_cluster.len() {
            self.token_cluster[id as usize]
        } else {
            0
        }
    }
}

fn char_cluster(c: char) -> u16 {
    let u = c as u32;
    if u < 0x80 {
        0
    } else if (0x4E00..=0x9FFF).contains(&u) {
        0x004E // CJK Unified Ideographs (contiguous script)
    } else if (0xAC00..=0xD7AF).contains(&u) {
        0x00AC // Hangul Syllables (contiguous script)
    } else if u < 0x10000 {
        (u >> 8) as u16
    } else {
        (0x0100 + ((u - 0x10000) >> 10)) as u16
    }
}

/// Check whether an HF `tokenizer.json` can be split on `\n` + ASCII alphanumeric for bit-exact
/// multi-threaded encoding across the bounded tokenizer thread pool.
fn hf_supports_parallel_line_split(tok: &tokenizers::Tokenizer) -> bool {
    let is_byte_level = matches!(tok.get_decoder(), Some(tokenizers::DecoderWrapper::ByteLevel(_)));
    if !is_byte_level {
        return false;
    }
    // Check that no added/special token spans a newline and no ByteLevel pre-tokenizer injects a prefix space.
    if tok.get_added_tokens_decoder().values().any(|t| t.content.contains('\n')) {
        return false;
    }
    if let Ok(v) = serde_json::to_value(tok.get_pre_tokenizer()) {
        fn has_prefix_space(v: &Value) -> bool {
            match v {
                Value::Object(map) => {
                    if map.get("type").and_then(Value::as_str) == Some("ByteLevel")
                        && map.get("add_prefix_space").and_then(Value::as_bool) == Some(true)
                    {
                        return true;
                    }
                    map.values().any(has_prefix_space)
                }
                Value::Array(arr) => arr.iter().any(has_prefix_space),
                _ => false,
            }
        }
        if has_prefix_space(&v) {
            return false;
        }
    }
    true
}

impl Text {
    /// Locate `tokenizer.json` at checkpoint root, falling back to `tokenizer-compat/tokenizer.json` (Qwen4 HF layout)
    /// and `tekken.json` (Mistral Large 5 layout).
    pub(crate) fn tokenizer_json_path(dir: &Path) -> std::path::PathBuf {
        let root = dir.join("tokenizer.json");
        if root.is_file() {
            return root;
        }
        let compat = dir.join("tokenizer-compat").join("tokenizer.json");
        if compat.is_file() {
            return compat;
        }
        let tekken = dir.join("tekken.json");
        if tekken.is_file() {
            return tekken;
        }
        root
    }

    /// Build the valid-token bitmask (`vocab.div_ceil(32)` u32 words) without re-building heavy BPE tables for Tekken.
    pub(crate) fn valid_token_ids(path: &Path, vocab: usize) -> Result<Vec<u32>> {
        let mut valid_ids = vec![0u32; vocab.div_ceil(32)];
        if path.file_name().is_some_and(|s| s == "tekken.json") {
            let n = tekken::TekkenCodec::quick_vocab_size(path)?.min(vocab);
            for id in 0..n {
                valid_ids[id / 32] |= 1u32 << (id % 32);
            }
            return Ok(valid_ids);
        }
        let tok = tokenizers::Tokenizer::from_file(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        for &id in tok.get_vocab(true).values() {
            if (id as usize) < vocab {
                valid_ids[id as usize / 32] |= 1u32 << (id % 32);
            }
        }
        Ok(valid_ids)
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let path = Self::tokenizer_json_path(dir);
        let codec = if path.file_name().is_some_and(|s| s == "tekken.json") {
            Codec::Tekken(tekken::TekkenCodec::load(&path)?)
        } else {
            let mut tok = tokenizers::Tokenizer::from_file(&path)
                .map_err(|e| anyhow!("{}: {e}", path.display()))?;
            // some checkpoints ship a training-time truncation (e.g. max_length 2048) that would cut long prompts
            tok.with_truncation(None).map_err(|e| anyhow!("tokenizer.json: {e}"))?;
            tok.with_padding(None);
            let parallel_safe = hf_supports_parallel_line_split(&tok);
            Codec::Hf { tok, parallel_safe }
        };

        let token_id_of = |name: &str| match &codec {
            Codec::Tekken(t) => t.token_id(name),
            Codec::Hf { tok, .. } => tok.token_to_id(name),
        };

        let mut eos = Vec::new();
        // generation_config.json: eos_token_id (int or list); tokenizer_config.json: eos_token (string).
        if let Ok(s) = std::fs::read_to_string(dir.join("generation_config.json")) {
            let v: Value = serde_json::from_str(&s)?;
            match v.get("eos_token_id") {
                Some(Value::Number(n)) => eos.extend(n.as_u64().map(|x| x as u32)),
                Some(Value::Array(a)) => eos.extend(a.iter().filter_map(Value::as_u64).map(|x| x as u32)),
                _ => {}
            }
        }
        let mut image_placeholder = None;
        if matches!(codec, Codec::Tekken(_)) {
            image_placeholder = token_id_of("[IMG]");
            if eos.is_empty() {
                eos.extend(token_id_of("</s>"));
            }
        }
        let image_token = |v: &Value| {
            v.get("image_token_id")
                .and_then(Value::as_u64)
                .and_then(|id| u32::try_from(id).ok())
                .or_else(|| v.get("image_token").and_then(Value::as_str).and_then(token_id_of))
        };
        if let Ok(s) = std::fs::read_to_string(dir.join("tokenizer_config.json")) {
            let v: Value = serde_json::from_str(&s)?;
            image_placeholder = image_token(&v);
            if let Some(id) = v.get("eos_token").and_then(Value::as_str).and_then(token_id_of) {
                if !eos.contains(&id) {
                    eos.push(id);
                }
            }
        }
        for file in ["processor_config.json", "config.json"] {
            if let Ok(s) = std::fs::read_to_string(dir.join(file))
                && let Ok(v) = serde_json::from_str::<Value>(&s)
            {
                image_placeholder = image_token(&v).or(image_placeholder);
            }
        }
        Ok(Self { codec, eos, image_placeholder, bytes: Default::default() })
    }

    pub(crate) fn tekken(&self) -> Option<Arc<tekken::TekkenCodec>> {
        match &self.codec {
            Codec::Tekken(t) => Some(Arc::clone(t)),
            Codec::Hf { .. } => None,
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        match &self.codec {
            Codec::Tekken(t) => Ok(t.encode(text)),
            Codec::Hf { tok, parallel_safe } => {
                if *parallel_safe && text.len() >= 16384 {
                    let mut segs: Vec<&str> = Vec::new();
                    tekken::split_safe_lines(text, &mut segs);
                    if segs.len() > 1 {
                        let chunks: Result<Vec<Vec<u32>>> = tekken::pool().install(|| {
                            segs.into_par_iter()
                                .map(|seg| {
                                    tok.encode(seg, false)
                                        .map(|e| e.get_ids().to_vec())
                                        .map_err(|e| anyhow!("encode: {e}"))
                                })
                                .collect()
                        });
                        let chunks = chunks?;
                        let total: usize = chunks.iter().map(Vec::len).sum();
                        let mut out = Vec::with_capacity(total);
                        for c in chunks {
                            out.extend_from_slice(&c);
                        }
                        return Ok(out);
                    }
                }
                Ok(tok.encode(text, false).map_err(|e| anyhow!("encode: {e}"))?.get_ids().to_vec())
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        match &self.codec {
            Codec::Tekken(t) => Ok(t.decode(ids, false)),
            Codec::Hf { tok, .. } => tok.decode(ids, false).map_err(|e| anyhow!("decode: {e}")),
        }
    }

    pub(crate) fn stream_decoder(&self) -> Box<dyn FnMut(u32) -> Result<Option<String>> + '_> {
        match &self.codec {
            Codec::Tekken(t) => {
                let mut stream = t.stream_decoder();
                Box::new(move |id| Ok(stream.step(id)))
            }
            Codec::Hf { tok, .. } => {
                let mut stream = tok.decode_stream(false);
                Box::new(move |id| stream.step(id).map_err(|e| anyhow!("decode: {e}")))
            }
        }
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        match &self.codec {
            Codec::Tekken(t) => t.token_id(token),
            Codec::Hf { tok, .. } => tok.token_to_id(token),
        }
    }

    /// The ids a draft head should always consider, a bit per id: the lowest ids of each script of the vocabulary (the BPE
    /// merges are ordered by frequency within a script): `latin` ASCII tokens, `cyrillic`, `cjk` and `other` ones.
    pub fn frequent_ids(&self, vocab: usize, latin: usize, cyrillic: usize, cjk: usize, other: usize) -> Vec<u64> {
        let mut bits = vec![0u64; vocab.div_ceil(64)];
        let mut left = [latin, cyrillic, cjk, other];
        for id in 0..vocab {
            if left.iter().all(|&l| l == 0) {
                break;
            }
            let Ok(s) = self.decode(&[id as u32]) else { continue };
            if s.is_empty() || s.contains('\u{fffd}') {
                continue;
            }
            let class = if s.chars().any(|c| ('\u{400}'..='\u{4ff}').contains(&c)) {
                1
            } else if s.chars().any(|c| matches!(c, '\u{4e00}'..='\u{9fff}' | '\u{3040}'..='\u{30ff}' | '\u{ac00}'..='\u{d7af}')) {
                2
            } else if s.is_ascii() {
                0
            } else {
                3
            };
            if left[class] > 0 {
                left[class] -= 1;
                bits[id / 64] |= 1 << (id % 64);
            }
        }
        bits
    }

    /// Build natural Unicode-block clusters across `0..vocab` in BPE merge-rank (ascending ID) order, with no
    /// hardcoded language presets or ratios.
    pub fn vocab_clusters(&self, vocab: usize, max_per_cluster: usize) -> VocabClusters {
        let mut token_cluster = vec![0u16; vocab];
        let mut ranked: std::collections::HashMap<u16, Vec<i32>> = std::collections::HashMap::new();
        for id in 0..vocab {
            let Ok(s) = self.decode(&[id as u32]) else { continue };
            if s.is_empty() || s.contains('\u{fffd}') {
                continue;
            }
            let cl = s.chars().find(|c| !c.is_ascii()).map_or(0u16, char_cluster);
            token_cluster[id] = cl;
            let list = ranked.entry(cl).or_default();
            if list.len() < max_per_cluster {
                list.push(id as i32);
            }
        }
        VocabClusters { token_cluster, ranked }
    }

    /// Bitset of special / added token IDs `< vocab` (e.g. `</think>`, `<|im_end|>`, tool tokens) so speculative
    /// candidate shortlists prioritize them above generic frequent tokens.
    pub fn special_ids(&self, vocab: usize) -> Vec<u64> {
        let mut bits = vec![0u64; vocab.div_ceil(64)];
        match &self.codec {
            Codec::Tekken(t) => {
                let n = (t.special_count() as usize).min(vocab);
                for i in 0..n {
                    bits[i / 64] |= 1u64 << (i % 64);
                }
            }
            Codec::Hf { tok, .. } => {
                for &id in tok.get_added_tokens_decoder().keys() {
                    let i = id as usize;
                    if i < vocab {
                        bits[i / 64] |= 1u64 << (i % 64);
                    }
                }
            }
        }
        for &id in &self.eos {
            let i = id as usize;
            if i < vocab {
                bits[i / 64] |= 1u64 << (i % 64);
            }
        }
        bits
    }

    /// The raw bytes of token `id`: a byte-level BPE token may hold part of a UTF-8 character, which decoding it
    /// alone turns into U+FFFD.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        if let Codec::Tekken(t) = &self.codec {
            return t.token_bytes(id).to_vec();
        }
        let Codec::Hf { tok, .. } = &self.codec else { unreachable!() };
        let table = self.bytes.get_or_init(|| {
            let byte_level = matches!(tok.get_decoder(), Some(tokenizers::DecoderWrapper::ByteLevel(_)));
            // GPT-2's byte-to-character map, inverted
            let mut of_char = std::collections::HashMap::new();
            let mut n = 0u32;
            for b in 0..=255u8 {
                let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
                let c = if printable { b as u32 } else { n += 1; 255 + n };
                of_char.insert(char::from_u32(c).unwrap(), b);
            }
            let added = tok.get_added_tokens_decoder();
            (0..tok.get_vocab_size(true) as u32)
                .map(|id| {
                    if let Some(a) = added.get(&id) {
                        return a.content.as_bytes().into();
                    }
                    let mapped = byte_level
                        .then(|| tok.id_to_token(id))
                        .flatten()
                        .and_then(|t| t.chars().map(|c| of_char.get(&c).copied()).collect::<Option<Vec<u8>>>());
                    mapped.unwrap_or_else(|| self.decode(&[id]).unwrap_or_default().into_bytes()).into_boxed_slice()
                })
                .collect()
        });
        match table.get(id as usize) {
            Some(b) => b.to_vec(),
            None => self.decode(&[id]).unwrap_or_default().into_bytes(),
        }
    }

    /// Token `id` as logprobs show it: its text, the bytes of a partial UTF-8 character written as `\xNN` (as OpenAI
    /// does), so different partial tokens stay different strings.
    pub fn token_str(&self, id: u32) -> (String, Vec<u8>) {
        let b = self.token_bytes(id);
        let mut s = String::new();
        for chunk in b.utf8_chunks() {
            s.push_str(chunk.valid());
            for x in chunk.invalid() {
                s.push_str(&format!("\\x{x:02x}"));
            }
        }
        (s, b)
    }

    /// Decode without the special tokens (chat output: the stop token is not part of the text).
    pub fn decode_skip(&self, ids: &[u32]) -> Result<String> {
        match &self.codec {
            Codec::Tekken(t) => Ok(t.decode(ids, true)),
            Codec::Hf { tok, .. } => tok.decode(ids, true).map_err(|e| anyhow!("decode: {e}")),
        }
    }

    /// Whether `token` exists in the vocabulary and is flagged `special: true` in the tokenizer.
    pub fn is_special_token(&self, token: &str) -> bool {
        match &self.codec {
            Codec::Tekken(t) => t.is_special_token(token),
            Codec::Hf { tok, .. } => self
                .token_id(token)
                .and_then(|id| tok.get_added_tokens_decoder().get(&id).map(|t| t.special))
                .unwrap_or(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires BLAZE_HF_MODEL pointing to a tokenizer.json checkpoint"]
    fn hf_parallel_encode_matches_serial() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("BLAZE_HF_MODEL")?);
        let text = Text::load(&dir)?;
        let Codec::Hf { tok, parallel_safe } = &text.codec else {
            anyhow::bail!("expected HF tokenizer");
        };
        assert!(*parallel_safe, "expected parallel_safe on {}", dir.display());
        let sample = concat!(
            "<|im_start|>user\n",
            "def compute(x, y):\n    # Привет мир 1234567890 🧪🙂\n    return x + y\n",
            "   indented\t\t++\n<|im_end|>\n",
        )
        .repeat(600);
        let t0 = std::time::Instant::now();
        let par = text.encode(&sample)?;
        let par_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = std::time::Instant::now();
        let ser = tok.encode(sample.as_str(), false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec();
        let ser_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert_eq!(par, ser);
        eprintln!(
            "{}: {} B -> {} tok: serial {:.2} ms -> parallel {:.2} ms ({:.1}x)",
            dir.file_name().unwrap_or_default().to_string_lossy(),
            sample.len(),
            par.len(),
            ser_ms,
            par_ms,
            ser_ms / par_ms.max(0.01)
        );
        Ok(())
    }
}
