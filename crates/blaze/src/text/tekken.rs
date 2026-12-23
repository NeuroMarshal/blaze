//! Native, multi-threaded Rust Tekken v15 byte-level BPE codec.
//!
//! Replaces the slow single-threaded HuggingFace `BPE` merge-table wrapper and backtracking
//! `fancy-regex` engine with:
//! - Direct tiktoken-style rank lookup (`FxHashMap<Box<[u8]>, u32>`) — zero merge-table explosion.
//! - Guaranteed O(N) linear DFA pre-tokenization (`regex::Regex`) with exact Tekken v15 right-aligned
//!   3-digit grouping and trailing horizontal-whitespace rewind.
//! - Flat byte trie with 256-entry fast-skip LUT for O(N) leftmost-longest special-token splitting.
//! - Bounded `rayon` thread pool (`available_parallelism().clamp(2, 16)`) parallelizing large prompts
//!   at proven-exact newline+alphanumeric and special-token boundaries (plus piece-level parallelism
//!   for giant single-line inputs).

use anyhow::{Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use rayon::prelude::*;
use regex::Regex;
use serde::Deserialize;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::{Arc, OnceLock};

/// Exact Tekken v15 pre-tokenization pattern shipped in Mistral Large 5 checkpoints.
const TEKKEN_V15_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    r"|\p{N}{1,2}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Linear-time O(N) DFA equivalent of `TEKKEN_V15_PATTERN`:
/// - `\p{N}+` is split right-aligned into groups of 3 (`((k - 1) % 3) + 1`, then `3, 3, ...`).
/// - Pure horizontal `\s+` of > 1 char before a non-whitespace char emits all but its final char
///   and rewinds by that 1 char so the next match can attach it as a leading space (exact match
///   to `\s+(?!\S)|\s+`).
const TEKKEN_V15_DFA_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}+",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

/// Minimum prompt byte length before fanning out across the bounded rayon pool.
const PARALLEL_MIN_BYTES: usize = 4096;
/// Target byte size per parallel segment when splitting on proven-safe `\n` boundaries.
const PARALLEL_SEGMENT_BYTES: usize = 8192;
/// Minimum byte length of a single line (without safe `\n` breaks) to parallelize piece-level BPE.
const PARALLEL_SINGLE_LINE_BYTES: usize = 32768;
/// Switch from flat L1-resident BPE merge to O(L log L) indexed heap for unusually long pieces.
const LARGE_PIECE_BPE_THRESHOLD: usize = 128;

/// Fast non-cryptographic FxHash for hot BPE byte-slice lookups (zero external crate).
#[derive(Default)]
struct FxHasher(u64);

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;

    #[inline]
    fn add_word(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_word(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add_word(w);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            self.add_word(w);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_word(b as u64);
        }
    }
}

type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Shared bounded thread pool for parallel tokenization: scales with host cores while leaving
/// headroom for CPU MoE workers and async I/O.
pub(super) fn pool() -> &'static rayon::ThreadPool {
    tokenize_pool()
}

/// Split `plain` into ~8 KiB segments at proven-exact `\n` + ASCII-alphanumeric boundaries.
pub(super) fn split_safe_lines<'a>(plain: &'a str, out: &mut Vec<&'a str>) {
    TekkenCodec::push_split_plain(plain, out, |s| s);
}

fn tokenize_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .clamp(2, 16);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("blaze-tok-{i}"))
            .build()
            .expect("failed to build tokenizer thread pool")
    })
}

/// Compact byte trie for O(len) leftmost-longest special-token matching.
struct TrieNode {
    edges: Vec<(u8, u32)>,
    token_id: Option<u32>,
}

struct SpecialTrie {
    nodes: Vec<TrieNode>,
    starts: [bool; 256],
}

impl SpecialTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode {
                edges: Vec::new(),
                token_id: None,
            }],
            starts: [false; 256],
        }
    }

    fn insert(&mut self, bytes: &[u8], id: u32) {
        if bytes.is_empty() {
            return;
        }
        self.starts[bytes[0] as usize] = true;
        let mut cur = 0usize;
        for &b in bytes {
            let next = match self.nodes[cur].edges.iter().find(|&&(eb, _)| eb == b) {
                Some(&(_, idx)) => idx as usize,
                None => {
                    let idx = self.nodes.len() as u32;
                    self.nodes[cur].edges.push((b, idx));
                    self.nodes.push(TrieNode {
                        edges: Vec::new(),
                        token_id: None,
                    });
                    idx as usize
                }
            };
            cur = next;
        }
        self.nodes[cur].token_id = Some(id);
    }

    /// Match the longest special token starting at `bytes[0]`, returning `(id, byte_len)`.
    #[inline]
    fn longest_match(&self, bytes: &[u8]) -> Option<(u32, usize)> {
        let mut cur = 0usize;
        let mut best: Option<(u32, usize)> = None;
        for (i, &b) in bytes.iter().enumerate() {
            let Some(&(_, next)) = self.nodes[cur].edges.iter().find(|&&(eb, _)| eb == b) else {
                break;
            };
            cur = next as usize;
            if let Some(id) = self.nodes[cur].token_id {
                best = Some((id, i + 1));
            }
        }
        best
    }
}

#[derive(Deserialize)]
struct Config {
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    version: String,
}

#[derive(Deserialize)]
struct Piece {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
}

#[derive(Deserialize)]
struct TekkenFile {
    config: Config,
    vocab: Vec<Piece>,
    special_tokens: Vec<Special>,
}

/// Fast, native multi-threaded Tekken v15 tokenizer.
pub(crate) struct TekkenCodec {
    /// Raw byte sequence -> token ID (`special_count + rank`), strictly monotonic with BPE rank.
    encoder: FxHashMap<Box<[u8]>, u32>,
    /// Fast path for 1-byte pieces (`0..=255`).
    single_byte: [u32; 256],
    /// Token ID -> raw bytes (`0..special_count` are UTF-8 special strings, rest are BPE bytes).
    decoder: Vec<Box<[u8]>>,
    /// Number of reserved special token IDs (`0..special_count`).
    special_count: u32,
    /// Special token string -> token ID.
    special_to_id: FxHashMap<String, u32>,
    /// Byte trie + 256-entry first-byte filter for special tokens.
    special_trie: SpecialTrie,
    /// Guaranteed-O(N) DFA pre-tokenizer.
    pre_re: Regex,
}

impl TekkenCodec {
    pub(crate) fn load(path: &Path) -> Result<Arc<Self>> {
        let raw = std::fs::read(path)?;
        Self::from_json_bytes(&raw)
    }

    pub(crate) fn from_json_bytes(raw: &[u8]) -> Result<Arc<Self>> {
        let TekkenFile {
            config,
            vocab,
            special_tokens,
        } = serde_json::from_slice(raw)?;
        let base = config.default_num_special_tokens;
        ensure!(
            config.version == "v15"
                && special_tokens.len() == base
                && config.default_vocab_size == vocab.len() + base
                && vocab.len() >= 256
                && u32::try_from(config.default_vocab_size).is_ok(),
            "unsupported Tekken vocabulary or version"
        );
        ensure!(
            config.pattern == TEKKEN_V15_PATTERN,
            "unsupported Tekken pre-tokenization pattern"
        );

        let total_vocab = config.default_vocab_size;
        let mut decoder: Vec<Box<[u8]>> = vec![Box::new([]); total_vocab];
        let mut special_to_id: FxHashMap<String, u32> =
            HashMap::with_capacity_and_hasher(base, Default::default());
        let mut special_trie = SpecialTrie::new();

        for (i, s) in special_tokens.into_iter().enumerate() {
            ensure!(s.rank == i, "bad Tekken special rank {i}");
            let id = i as u32;
            special_trie.insert(s.token_str.as_bytes(), id);
            decoder[i] = s.token_str.as_bytes().to_vec().into_boxed_slice();
            ensure!(
                special_to_id.insert(s.token_str, id).is_none(),
                "duplicate Tekken special token at rank {i}"
            );
        }

        // Parallel base64 decode of the 261k vocab entries across the bounded pool.
        let decoded: Vec<Vec<u8>> = tokenize_pool().install(|| {
            vocab
                .into_par_iter()
                .enumerate()
                .map(|(i, p)| {
                    let bytes = STANDARD.decode(p.token_bytes)?;
                    ensure!(
                        p.rank == i && !bytes.is_empty() && (i >= 256 || bytes == [i as u8]),
                        "bad Tekken rank {i}"
                    );
                    Ok(bytes)
                })
                .collect::<Result<Vec<_>>>()
        })?;

        let mut encoder: FxHashMap<Box<[u8]>, u32> =
            HashMap::with_capacity_and_hasher(decoded.len(), Default::default());
        let mut single_byte = [0u32; 256];

        for (i, bytes) in decoded.into_iter().enumerate() {
            let id = (base + i) as u32;
            if i < 256 {
                single_byte[i] = id;
            }
            let boxed = bytes.into_boxed_slice();
            decoder[base + i] = boxed.clone();
            ensure!(
                encoder.insert(boxed, id).is_none(),
                "duplicate Tekken bytes at rank {i}"
            );
        }

        let pre_re = Regex::new(TEKKEN_V15_DFA_PATTERN)?;

        Ok(Arc::new(Self {
            encoder,
            single_byte,
            decoder,
            special_count: base as u32,
            special_to_id,
            special_trie,
            pre_re,
        }))
    }

    /// Fast vocab-size check for `valid_token_ids` without decoding all 261k base64 entries.
    pub(crate) fn quick_vocab_size(path: &Path) -> Result<usize> {
        #[derive(Deserialize)]
        struct HeaderOnly {
            config: Config,
        }
        let raw = std::fs::read(path)?;
        let HeaderOnly { config } = serde_json::from_slice(&raw)?;
        ensure!(
            config.version == "v15" && u32::try_from(config.default_vocab_size).is_ok(),
            "unsupported Tekken vocabulary or version"
        );
        Ok(config.default_vocab_size)
    }

    #[inline]
    pub(crate) fn vocab_size(&self) -> usize {
        self.decoder.len()
    }

    #[inline]
    pub(crate) fn special_count(&self) -> u32 {
        self.special_count
    }

    #[inline]
    pub(crate) fn token_id(&self, token: &str) -> Option<u32> {
        if let Some(&id) = self.special_to_id.get(token) {
            return Some(id);
        }
        self.encoder.get(token.as_bytes()).copied()
    }

    #[inline]
    pub(crate) fn is_special_token(&self, token: &str) -> bool {
        self.special_to_id.contains_key(token)
    }

    #[inline]
    pub(crate) fn token_bytes(&self, id: u32) -> &[u8] {
        self.decoder
            .get(id as usize)
            .map(|b| b.as_ref())
            .unwrap_or(&[])
    }

    /// Encode text into Tekken token IDs. Automatically uses the bounded multi-threaded pool for
    /// large prompts while staying zero-overhead single-threaded for short inputs.
    pub(crate) fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if text.len() < PARALLEL_MIN_BYTES {
            let mut out = Vec::with_capacity(text.len() / 3 + 8);
            self.encode_serial_with_specials(text, &mut out);
            return out;
        }
        self.encode_parallel(text)
    }

    /// Encode text strictly on the calling thread (used for short prompts and deterministic tests).
    fn encode_serial_with_specials(&self, text: &str, out: &mut Vec<u32>) {
        let mut scratch = Vec::with_capacity(64);
        let bytes = text.as_bytes();
        let mut plain_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if self.special_trie.starts[bytes[i] as usize]
                && let Some((id, len)) = self.special_trie.longest_match(&bytes[i..])
            {
                if i > plain_start {
                    self.encode_plain(&text[plain_start..i], out, &mut scratch);
                }
                out.push(id);
                i += len;
                plain_start = i;
                continue;
            }
            i += 1;
        }
        if plain_start < bytes.len() {
            self.encode_plain(&text[plain_start..], out, &mut scratch);
        }
    }

    /// Multi-threaded encoding: splits on special tokens and proven-exact `\n` + ASCII-alphanumeric
    /// boundaries, then encodes every chunk in parallel on the bounded rayon pool.
    fn encode_parallel(&self, text: &str) -> Vec<u32> {
        enum Seg<'a> {
            Special(u32),
            Plain(&'a str),
        }

        let mut segs: Vec<Seg<'_>> = Vec::with_capacity(text.len() / PARALLEL_SEGMENT_BYTES + 16);
        let bytes = text.as_bytes();
        let mut plain_start = 0usize;
        let mut i = 0usize;
        while i < bytes.len() {
            if self.special_trie.starts[bytes[i] as usize]
                && let Some((id, len)) = self.special_trie.longest_match(&bytes[i..])
            {
                if i > plain_start {
                    Self::push_split_plain(&text[plain_start..i], &mut segs, Seg::Plain);
                }
                segs.push(Seg::Special(id));
                i += len;
                plain_start = i;
                continue;
            }
            i += 1;
        }
        if plain_start < bytes.len() {
            Self::push_split_plain(&text[plain_start..], &mut segs, Seg::Plain);
        }

        let chunks: Vec<Vec<u32>> = tokenize_pool().install(|| {
            segs.into_par_iter()
                .map(|seg| match seg {
                    Seg::Special(id) => vec![id],
                    Seg::Plain(s) if s.len() >= PARALLEL_SINGLE_LINE_BYTES => {
                        let pieces = self.pre_tokenize_vec(s);
                        let parts: Vec<Vec<u32>> = pieces
                            .par_chunks(256)
                            .map(|chunk| {
                                let mut local = Vec::with_capacity(chunk.len() * 2);
                                let mut scratch = Vec::with_capacity(64);
                                for &p in chunk {
                                    self.bpe_piece(p.as_bytes(), &mut local, &mut scratch);
                                }
                                local
                            })
                            .collect();
                        let total: usize = parts.iter().map(Vec::len).sum();
                        let mut out = Vec::with_capacity(total);
                        for part in parts {
                            out.extend_from_slice(&part);
                        }
                        out
                    }
                    Seg::Plain(s) => {
                        let mut local = Vec::with_capacity(s.len() / 3 + 8);
                        let mut scratch = Vec::with_capacity(64);
                        self.encode_plain(s, &mut local, &mut scratch);
                        local
                    }
                })
                .collect()
        });

        if chunks.len() == 1 {
            return chunks.into_iter().next().unwrap();
        }
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for chunk in chunks {
            out.extend_from_slice(&chunk);
        }
        out
    }

    /// Split `plain` at proven-exact Tekken v15 boundaries: right after `\n` when the next byte is
    /// ASCII alphanumeric (`[A-Za-z0-9]`). No branch of `TEKKEN_V15_PATTERN` can cross such a cut.
    fn push_split_plain<'a, T>(
        plain: &'a str,
        out: &mut Vec<T>,
        wrap: impl Fn(&'a str) -> T,
    ) {
        if plain.len() <= PARALLEL_SEGMENT_BYTES {
            out.push(wrap(plain));
            return;
        }
        let bytes = plain.as_bytes();
        let mut start = 0usize;
        while plain.len() - start > PARALLEL_SEGMENT_BYTES {
            let mut search = start + PARALLEL_SEGMENT_BYTES;
            let mut cut = None;
            while search < bytes.len() {
                if bytes[search - 1] == b'\n' && bytes[search].is_ascii_alphanumeric() {
                    cut = Some(search);
                    break;
                }
                search += 1;
            }
            match cut {
                Some(pos) => {
                    out.push(wrap(&plain[start..pos]));
                    start = pos;
                }
                None => break,
            }
        }
        if start < plain.len() {
            out.push(wrap(&plain[start..]));
        }
    }

    /// Run exact linear-time Tekken v15 pre-tokenization on `text` (which contains no special
    /// tokens), calling `emit` for each piece.
    #[inline]
    fn pre_tokenize<'a>(&self, text: &'a str, mut emit: impl FnMut(&'a str)) {
        let mut pos = 0usize;
        while pos < text.len() {
            let Some(m) = self.pre_re.find_at(text, pos) else {
                emit(&text[pos..]);
                break;
            };
            if m.start() > pos {
                emit(&text[pos..m.start()]);
            }
            let chunk = m.as_str();
            let end = m.end();

            // Case 1: Pure Unicode digit run (`\p{N}+`) -> right-aligned groups of 3 digits.
            let first = chunk.chars().next().unwrap();
            if first.is_numeric() {
                let n_chars = chunk.chars().count();
                if n_chars <= 3 {
                    emit(chunk);
                } else {
                    let first_len = ((n_chars - 1) % 3) + 1;
                    let mut group_start = 0usize;
                    let mut count = 0usize;
                    let mut target = first_len;
                    for (idx, _) in chunk.char_indices() {
                        if count == target {
                            emit(&chunk[group_start..idx]);
                            group_start = idx;
                            count = 0;
                            target = 3;
                        }
                        count += 1;
                    }
                    if group_start < chunk.len() {
                        emit(&chunk[group_start..]);
                    }
                }
                pos = end;
                continue;
            }

            // Case 2: Pure horizontal whitespace run (`\s+` with no `\r`/`\n`) of > 1 char
            // followed immediately by non-whitespace (`end < text.len()`): matches `\s+(?!\S)`
            // by emitting all but the last whitespace char and rewinding 1 char.
            if first.is_whitespace() && end < text.len() {
                let last_byte = *chunk.as_bytes().last().unwrap();
                if last_byte != b'\n' && last_byte != b'\r' {
                    if let Some((last_idx, _)) = chunk.char_indices().next_back()
                        && last_idx > 0
                        && chunk.chars().all(char::is_whitespace)
                    {
                        emit(&chunk[..last_idx]);
                        pos = m.start() + last_idx;
                        continue;
                    }
                }
            }

            emit(chunk);
            pos = end;
        }
    }

    fn pre_tokenize_vec<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut pieces = Vec::with_capacity(text.len() / 4 + 8);
        self.pre_tokenize(text, |p| pieces.push(p));
        pieces
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>, scratch: &mut Vec<(usize, u32)>) {
        self.pre_tokenize(text, |piece| {
            self.bpe_piece(piece.as_bytes(), out, scratch);
        });
    }

    /// Encode one pre-tokenized byte piece via tiktoken rank-based byte-pair merging.
    #[inline]
    fn bpe_piece(&self, piece: &[u8], out: &mut Vec<u32>, scratch: &mut Vec<(usize, u32)>) {
        let len = piece.len();
        if len == 0 {
            return;
        }
        if len == 1 {
            out.push(self.single_byte[piece[0] as usize]);
            return;
        }
        if let Some(&id) = self.encoder.get(piece) {
            out.push(id);
            return;
        }
        if len > LARGE_PIECE_BPE_THRESHOLD {
            self.bpe_piece_heap(piece, out);
            return;
        }
        self.bpe_piece_flat(piece, out, scratch);
    }

    /// L1-cache-resident flat tiktoken BPE merge for typical pieces (<= 128 bytes).
    fn bpe_piece_flat(&self, piece: &[u8], out: &mut Vec<u32>, parts: &mut Vec<(usize, u32)>) {
        let len = piece.len();
        parts.clear();
        parts.reserve(len + 1);

        let mut min_rank = (u32::MAX, usize::MAX);
        for i in 0..len - 1 {
            let rank = self.encoder.get(&piece[i..i + 2]).copied().unwrap_or(u32::MAX);
            if rank < min_rank.0 {
                min_rank = (rank, i);
            }
            parts.push((i, rank));
        }
        parts.push((len - 1, u32::MAX));
        parts.push((len, u32::MAX));

        while min_rank.0 != u32::MAX {
            let i = min_rank.1;
            // Remove boundary between part `i` and part `i + 1`.
            parts.remove(i + 1);
            // Recompute merge rank for `(i - 1, i)` and `(i, i + 1)`.
            if i > 0 {
                let start = parts[i - 1].0;
                let end = parts[i + 1].0;
                parts[i - 1].1 = self
                    .encoder
                    .get(&piece[start..end])
                    .copied()
                    .unwrap_or(u32::MAX);
            }
            if i + 2 < parts.len() {
                let start = parts[i].0;
                let end = parts[i + 2].0;
                parts[i].1 = self
                    .encoder
                    .get(&piece[start..end])
                    .copied()
                    .unwrap_or(u32::MAX);
            } else {
                parts[i].1 = u32::MAX;
            }

            min_rank = (u32::MAX, usize::MAX);
            for (j, &(_, r)) in parts[..parts.len() - 1].iter().enumerate() {
                if r < min_rank.0 {
                    min_rank = (r, j);
                }
            }
        }

        for w in parts.windows(2) {
            let span = &piece[w[0].0..w[1].0];
            if span.len() == 1 {
                out.push(self.single_byte[span[0] as usize]);
            } else {
                out.push(self.encoder[span]);
            }
        }
    }

    /// O(L log L) indexed doubly-linked-list + min-heap BPE merge for long pieces (> 128 bytes),
    /// ensuring pathological inputs (e.g. huge unspaced base64/hex blobs) stay fast.
    fn bpe_piece_heap(&self, piece: &[u8], out: &mut Vec<u32>) {
        let len = piece.len();
        let mut prev: Vec<usize> = (0..len).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (0..len).map(|i| i + 1).collect();
        let mut end: Vec<usize> = (1..=len).collect();
        let mut alive: Vec<bool> = vec![true; len];
        let mut heap: BinaryHeap<Reverse<(u32, usize, usize)>> = BinaryHeap::with_capacity(len);

        for i in 0..len - 1 {
            if let Some(&rank) = self.encoder.get(&piece[i..i + 2]) {
                heap.push(Reverse((rank, i, i + 2)));
            }
        }

        while let Some(Reverse((_, i, expected_end))) = heap.pop() {
            if !alive[i] {
                continue;
            }
            let r = next[i];
            if r >= len || !alive[r] || end[r] != expected_end {
                continue;
            }
            // Merge node `r` into node `i`.
            alive[r] = false;
            end[i] = end[r];
            let rr = next[r];
            next[i] = rr;
            if rr < len {
                prev[rr] = i;
                if let Some(&rank) = self.encoder.get(&piece[i..end[rr]]) {
                    heap.push(Reverse((rank, i, end[rr])));
                }
            }
            let l = prev[i];
            if l != usize::MAX && alive[l] {
                if let Some(&rank) = self.encoder.get(&piece[l..end[i]]) {
                    heap.push(Reverse((rank, l, end[i])));
                }
            }
        }

        let mut i = 0usize;
        while i < len {
            let span = &piece[i..end[i]];
            if span.len() == 1 {
                out.push(self.single_byte[span[0] as usize]);
            } else {
                out.push(self.encoder[span]);
            }
            i = next[i];
        }
    }

    pub(crate) fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if skip_special && id < self.special_count {
                continue;
            }
            if let Some(b) = self.decoder.get(id as usize) {
                bytes.extend_from_slice(b);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub(crate) fn stream_decoder(self: &Arc<Self>) -> TekkenStreamDecoder {
        TekkenStreamDecoder {
            codec: Arc::clone(self),
            buf: Vec::with_capacity(16),
        }
    }
}

/// Incremental UTF-8 streaming decoder that buffers partial multi-byte characters across tokens.
pub(crate) struct TekkenStreamDecoder {
    codec: Arc<TekkenCodec>,
    buf: Vec<u8>,
}

impl TekkenStreamDecoder {
    pub(crate) fn step(&mut self, id: u32) -> Option<String> {
        let bytes = self.codec.token_bytes(id);
        if bytes.is_empty() && self.buf.is_empty() {
            return None;
        }
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.buf.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `valid_up_to` is guaranteed valid UTF-8 by `std::str::from_utf8`.
                        out.push_str(unsafe {
                            std::str::from_utf8_unchecked(&self.buf[..valid_up_to])
                        });
                    }
                    match e.error_len() {
                        Some(invalid_len) => {
                            out.push('\u{FFFD}');
                            self.buf.drain(..valid_up_to + invalid_len);
                        }
                        None => {
                            // Incomplete trailing UTF-8 sequence: keep remaining 1..3 bytes for next token.
                            if valid_up_to > 0 {
                                self.buf.drain(..valid_up_to);
                            }
                            break;
                        }
                    }
                }
            }
        }
        (!out.is_empty()).then_some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_codec() -> Arc<TekkenCodec> {
        let specials = vec![
            (0, "<unk>"),
            (1, "<s>"),
            (2, "</s>"),
            (3, "[INST]"),
            (4, "[/INST]"),
        ];
        let mut vocab_json = Vec::new();
        for b in 0u8..=255 {
            vocab_json.push(serde_json::json!({
                "rank": b as usize,
                "token_bytes": STANDARD.encode([b]),
            }));
        }
        // Add a few multi-byte merges after the 256 byte tokens.
        for (idx, s) in ["he", "ll", "lo", "hell", "hello", "12", "123", "   "]
            .into_iter()
            .enumerate()
        {
            vocab_json.push(serde_json::json!({
                "rank": 256 + idx,
                "token_bytes": STANDARD.encode(s.as_bytes()),
            }));
        }
        let specials_json: Vec<_> = specials
            .iter()
            .map(|(r, s)| serde_json::json!({"rank": r, "token_str": s}))
            .collect();
        let file = serde_json::json!({
            "config": {
                "pattern": TEKKEN_V15_PATTERN,
                "default_vocab_size": specials.len() + vocab_json.len(),
                "default_num_special_tokens": specials.len(),
                "version": "v15",
            },
            "vocab": vocab_json,
            "special_tokens": specials_json,
        });
        TekkenCodec::from_json_bytes(file.to_string().as_bytes()).unwrap()
    }

    #[test]
    fn pre_tokenizer_matches_digits_and_whitespace_rewind() {
        let c = synthetic_codec();
        assert_eq!(c.pre_tokenize_vec("12345678901234"), vec!["12", "345", "678", "901", "234"]);
        assert_eq!(c.pre_tokenize_vec("123456"), vec!["123", "456"]);
        assert_eq!(c.pre_tokenize_vec("1234"), vec!["1", "234"]);
        assert_eq!(c.pre_tokenize_vec("1"), vec!["1"]);
        // Trailing horizontal whitespace rewinds 1 char before a word or symbol:
        assert_eq!(c.pre_tokenize_vec("  hello"), vec![" ", " hello"]);
        assert_eq!(c.pre_tokenize_vec("   hello"), vec!["  ", " hello"]);
        assert_eq!(c.pre_tokenize_vec("  123"), vec![" ", " ", "123"]);
        assert_eq!(c.pre_tokenize_vec("   "), vec!["   "]);
        assert_eq!(c.pre_tokenize_vec("  \n  hello"), vec!["  \n", " ", " hello"]);
        assert_eq!(c.pre_tokenize_vec("\t\t+"), vec!["\t", "\t", "+"]);
    }

    #[test]
    fn heap_bpe_matches_flat_bpe_and_parallel_matches_serial() {
        let c = synthetic_codec();
        let long_piece = "hello".repeat(40);
        let mut flat = Vec::new();
        let mut scratch = Vec::new();
        c.bpe_piece_flat(long_piece.as_bytes(), &mut flat, &mut scratch);
        let mut heap = Vec::new();
        c.bpe_piece_heap(long_piece.as_bytes(), &mut heap);
        assert_eq!(flat, heap);

        // Large mixed text crossing PARALLEL_MIN_BYTES and PARALLEL_SINGLE_LINE_BYTES:
        let sample = "<s>[INST]hello   world 12345678901234\nПривет мир 🧪🙂\n  indented\n[/INST]</s>\n"
            .repeat(200);
        let mut serial = Vec::new();
        c.encode_serial_with_specials(&sample, &mut serial);
        let parallel = c.encode_parallel(&sample);
        assert_eq!(serial, parallel);
        assert_eq!(c.decode(&parallel, false), sample);

        // Single huge line with no newlines:
        let one_line = "hello 1234567890   world Привет ".repeat(2000);
        let mut serial_line = Vec::new();
        c.encode_serial_with_specials(&one_line, &mut serial_line);
        let parallel_line = c.encode_parallel(&one_line);
        assert_eq!(serial_line, parallel_line);
    }

    #[test]
    fn streaming_decoder_handles_split_utf8_bytes() {
        let c = synthetic_codec();
        let text = "Привет 🧪🙂!";
        let ids = c.encode(text);
        let mut dec = c.stream_decoder();
        let mut out = String::new();
        for id in ids {
            if let Some(s) = dec.step(id) {
                out.push_str(&s);
            }
        }
        assert_eq!(out, text);
    }

    #[test]
    #[ignore = "requires BLAZE_TEKKEN_MODEL pointing to a Tekken v15 checkpoint"]
    fn tekken_v15_reference() -> Result<()> {
        let t = super::super::Text::load(Path::new(&std::env::var("BLAZE_TEKKEN_MODEL")?))?;
        assert_eq!(t.eos, [2]);
        for (s, ids) in [
            ("Привет, мир!", vec![18705, 3118, 1891, 1044, 41964, 1033]),
            ("test 🧪🙂", vec![5280, 14809, 1167, 1170, 9895, 1153, 1130]),
            (
                "fn main() { println!(\"hello\"); }",
                vec![22748, 4271, 1622, 1426, 45772, 50484, 35909, 26481, 1450],
            ),
            ("12345678901234", vec![1690, 20500, 26331, 22389, 16557]),
            (
                "<s>[INST][/INST][IMG][IMG_BREAK][IMG_END]</s>",
                vec![1, 3, 4, 10, 12, 13, 2],
            ),
        ] {
            assert_eq!(t.encode(s)?, ids);
            assert_eq!(t.decode(&ids)?, s);
            let mut decoder = t.stream_decoder();
            let mut out = String::new();
            for id in ids {
                if let Some(piece) = decoder(id)? {
                    out.push_str(&piece);
                }
            }
            assert_eq!(out, s);
        }
        // Verify serial == parallel parity on 200 KiB real mixed text and measure speed.
        let big = concat!(
            "<s>[SYSTEM_PROMPT]You are a helpful coding assistant.[/SYSTEM_PROMPT]",
            "[INST]Analyze 12345678901234567890:\n  def fast(x): return x + 1  # Привет 🧪🙂\n",
            "   leading spaces\t\t+++\n[/INST]",
        )
        .repeat(1200);
        let codec = t.tekken().expect("expected native Tekken codec");
        let mut serial = Vec::new();
        codec.encode_serial_with_specials(&big, &mut serial);
        let t0 = std::time::Instant::now();
        let parallel = t.encode(&big)?;
        let elapsed = t0.elapsed();
        assert_eq!(serial, parallel);
        assert_eq!(t.decode(&parallel)?, big);
        eprintln!(
            "Native multi-threaded Tekken: {} bytes -> {} tokens in {:.2} ms",
            big.len(),
            parallel.len(),
            elapsed.as_secs_f64() * 1e3
        );
        Ok(())
    }
}
