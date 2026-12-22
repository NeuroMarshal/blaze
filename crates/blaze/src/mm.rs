//! Image placeholder embeddings, prefix-cache keys and Qwen3-VL M-RoPE positions.
//! Text after an image advances by max(grid height, grid width), rather than its patch count.

use std::sync::Arc;

const EMBEDDING_CACHE_BYTES: usize = 256 << 20;

#[derive(Default)]
pub struct EmbedCache {
    entries: Vec<(u64, Arc<Vec<u16>>)>,
    bytes: usize,
}

impl EmbedCache {
    pub(crate) fn get(&mut self, key: u64) -> Option<Arc<Vec<u16>>> {
        let i = self.entries.iter().position(|e| e.0 == key)?;
        let e = self.entries.remove(i);
        let values = e.1.clone();
        self.entries.push(e);
        Some(values)
    }

    pub(crate) fn put(&mut self, key: u64, values: Arc<Vec<u16>>) {
        let bytes = values.len() * size_of::<u16>();
        if bytes > EMBEDDING_CACHE_BYTES {
            return;
        }
        if let Some(i) = self.entries.iter().position(|e| e.0 == key) {
            self.bytes -= self.entries.remove(i).1.len() * size_of::<u16>();
        }
        self.bytes += bytes;
        self.entries.push((key, values));
        while self.bytes > EMBEDDING_CACHE_BYTES {
            self.bytes -= self.entries.remove(0).1.len() * size_of::<u16>();
        }
    }
}

/// One image of a prompt.
#[derive(Clone)]
pub struct ImageEmbeds {
    /// token index of the first image placeholder token
    pub start: usize,
    /// merged grid (the image embeddings are gh * gw, row by row)
    pub grid_h: usize,
    pub grid_w: usize,
    /// content hash (prefix-cache key)
    pub hash: u64,
    /// [grid_h * grid_w, hidden] bf16, the encoder's output
    pub emb: Arc<Vec<u16>>,
}

impl std::fmt::Debug for ImageEmbeds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageEmbeds")
            .field("start", &self.start)
            .field("grid_h", &self.grid_h)
            .field("grid_w", &self.grid_w)
            .field("hash", &self.hash)
            .field("emb_len", &self.emb.len())
            .finish()
    }
}

impl ImageEmbeds {
    pub fn tokens(&self) -> usize {
        self.grid_h * self.grid_w
    }
}

/// The images of a prompt in token order, with position bookkeeping (M-RoPE or 1D sequential) and optional row-break
/// separators (`[IMG_BREAK]` / `[IMG_END]` after each grid row, as in Pixtral/Mistral).
#[derive(Debug)]
pub struct MmInput {
    pub images: Vec<ImageEmbeds>,
    pub hidden: usize,
    /// each merged grid row is followed by one text/special break or end token in the prompt
    row_breaks: bool,
    /// Qwen3-VL M-RoPE 3-stream positions (false: standard 1D sequential positions, e.g. NoPE)
    mrope: bool,
    /// position of each image's first token (temporal stream when `mrope` is true)
    pos0: Vec<i64>,
    /// position minus token index after each image (the tokens that follow it)
    shift_after: Vec<i64>,
}

/// A run of image rows inside one step: `count` rows of `emb` from row `row0` go to step rows `at..at + count`.
#[derive(Clone)]
pub struct ImgSeg {
    pub at: usize,
    pub emb: Arc<Vec<u16>>,
    pub row0: usize,
    pub count: usize,
}

impl MmInput {
    pub fn new(images: Vec<ImageEmbeds>, hidden: usize) -> Self {
        Self::with_layout(images, hidden, false, true)
    }

    pub fn with_layout(images: Vec<ImageEmbeds>, hidden: usize, row_breaks: bool, mrope: bool) -> Self {
        let mut pos0 = Vec::with_capacity(images.len());
        let mut shift_after = Vec::with_capacity(images.len());
        let mut shift = 0i64;
        for im in &images {
            let span = if row_breaks { im.grid_h * (im.grid_w + 1) } else { im.tokens() };
            pos0.push(im.start as i64 + shift);
            if mrope {
                shift += im.grid_h.max(im.grid_w) as i64 - span as i64;
            }
            shift_after.push(shift);
        }
        Self { images, hidden, row_breaks, mrope, pos0, shift_after }
    }

    /// Whether this multimodal input uses 3-stream M-RoPE positions.
    pub fn uses_mrope(&self) -> bool {
        self.mrope
    }

    fn span_tokens(&self, im: &ImageEmbeds) -> usize {
        if self.row_breaks { im.grid_h * (im.grid_w + 1) } else { im.tokens() }
    }

    /// Image embedding rows of the prompt.
    pub fn image_tokens(&self) -> usize {
        self.images.iter().map(ImageEmbeds::tokens).sum()
    }

    /// Positions (temporal, height, width) of the token at index `j`.
    pub fn pos3(&self, j: usize) -> [i64; 3] {
        if !self.mrope {
            return [j as i64; 3];
        }
        let k = self.images.partition_point(|im| im.start <= j);
        if k == 0 {
            return [j as i64; 3];
        }
        let im = &self.images[k - 1];
        let off = j - im.start;
        if off < self.span_tokens(im) {
            let p0 = self.pos0[k - 1];
            let stride = im.grid_w + usize::from(self.row_breaks);
            return [p0, p0 + (off / stride) as i64, p0 + (off % stride).min(im.grid_w.saturating_sub(1)) as i64];
        }
        [j as i64 + self.shift_after[k - 1]; 3]
    }

    /// The temporal position of token `j` (all three streams for a text token).
    pub fn pos_t(&self, j: usize) -> i64 {
        self.pos3(j)[0]
    }

    /// Does any token of `start..start + len` belong to an image span?
    pub fn touches_image(&self, start: usize, len: usize) -> bool {
        self.images.iter().any(|im| im.start < start + len && start < im.start + self.span_tokens(im))
    }

    /// The runs of image rows within tokens `start..start + len` of the prompt, as rows of the step starting at `at`.
    pub fn segments(&self, start: usize, len: usize, at: usize) -> Vec<ImgSeg> {
        let mut out = Vec::new();
        let end = start + len;
        for im in &self.images {
            if !self.row_breaks {
                let (lo, hi) = (im.start.max(start), (im.start + im.tokens()).min(end));
                if lo < hi {
                    out.push(ImgSeg { at: at + (lo - start), emb: im.emb.clone(), row0: lo - im.start, count: hi - lo });
                }
            } else {
                let span_end = im.start + im.grid_h * (im.grid_w + 1);
                if span_end <= start || im.start >= end {
                    continue;
                }
                for r in 0..im.grid_h {
                    let row_start = im.start + r * (im.grid_w + 1);
                    let row_end = row_start + im.grid_w;
                    let (lo, hi) = (row_start.max(start), row_end.min(end));
                    if lo < hi {
                        out.push(ImgSeg {
                            at: at + (lo - start),
                            emb: im.emb.clone(),
                            row0: r * im.grid_w + (lo - row_start),
                            count: hi - lo,
                        });
                    }
                }
            }
        }
        out
    }

    /// Prefix-cache key of a token list: the image placeholder rows replaced by values that depend on the image's content
    /// and the row (outside the vocabulary), so that a cached prefix matches only a prompt with the same images.
    /// Row-break / end separator tokens (when `row_breaks` is true) stay untouched so they gather their real embeddings.
    pub fn keyed(&self, tokens: &mut [i64]) {
        for im in &self.images {
            if !self.row_breaks {
                for i in 0..im.tokens() {
                    if let Some(t) = tokens.get_mut(im.start + i) {
                        *t = image_row_key(im.hash, i, im.start + i);
                    }
                }
            } else {
                for r in 0..im.grid_h {
                    for c in 0..im.grid_w {
                        let pos = im.start + r * (im.grid_w + 1) + c;
                        if let Some(t) = tokens.get_mut(pos) {
                            *t = image_row_key(im.hash, r * im.grid_w + c, pos);
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn image_row_key(hash: u64, row: usize, position: usize) -> i64 {
    let h = (hash ^ (position as u64).rotate_left(29)).wrapping_add((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .rotate_left(17).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    ((h >> 2) | 1 << 62) as i64
}

pub(crate) fn image_hash(image: &crate::vision::RgbImage) -> u64 {
    let mut sizes = [0; 2 * size_of::<usize>()];
    let (width, height) = sizes.split_at_mut(size_of::<usize>());
    width.copy_from_slice(&image.w.to_le_bytes());
    height.copy_from_slice(&image.h.to_le_bytes());
    hash_bytes(&image.data) ^ hash_bytes(&sizes).rotate_left(31)
}

/// Is `id` a prefix-cache key of an image row (see `MmInput::keyed`) rather than a vocabulary id?
pub fn is_image_key(id: i64) -> bool {
    id >= 1 << 62
}

/// An image's content key: BLAKE3 keyed with a secret of this process, 64 bits. The key is all the embeddings cache
/// and the prefix cache compare, so a client must not be able to make another image's key: with an unknown key that
/// takes some 2^63 tries against one image (an invertible hash let a client forge one by changing a few pixels).
pub fn hash_bytes(data: &[u8]) -> u64 {
    static KEY: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    let key = KEY.get_or_init(|| {
        let mut k = [0u8; 32];
        k[..16].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        k[16..].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
        k
    });
    let h = blake3::keyed_hash(key, data);
    u64::from_le_bytes(h.as_bytes()[..8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn im(start: usize, gh: usize, gw: usize) -> ImageEmbeds {
        ImageEmbeds { start, grid_h: gh, grid_w: gw, hash: start as u64, emb: Arc::new(Vec::new()) }
    }

    #[test]
    fn text_before_and_after_one_image() {
        // 3 text tokens, then a 2 x 4 image at index 3 (8 tokens), then text from index 11
        let mm = MmInput::new(vec![im(3, 2, 4)], 8);
        assert_eq!(mm.pos3(2), [2, 2, 2]);
        assert_eq!(mm.pos3(3), [3, 3, 3]);
        assert_eq!(mm.pos3(4), [3, 3, 4]);
        assert_eq!(mm.pos3(7), [3, 4, 3]);
        assert_eq!(mm.pos3(10), [3, 4, 6]);
        // the text after continues from p0 + max(gh, gw) = 7
        assert_eq!(mm.pos3(11), [7, 7, 7]);
        assert_eq!(mm.pos3(12), [8, 8, 8]);
    }

    #[test]
    fn two_images() {
        let mm = MmInput::new(vec![im(1, 2, 2), im(7, 3, 1)], 8);
        // first image tokens 1..5 at p0 = 1, text from index 5 at position 3
        assert_eq!(mm.pos3(5), [3, 3, 3]);
        assert_eq!(mm.pos3(6), [4, 4, 4]);
        // second image at index 7: p0 = 5 (index 7 + shift -2)
        assert_eq!(mm.pos3(7), [5, 5, 5]);
        assert_eq!(mm.pos3(9), [5, 7, 5]);
        assert_eq!(mm.pos3(10), [8, 8, 8]);
    }

    #[test]
    fn segments_cut_by_the_step() {
        let mm = MmInput::new(vec![im(3, 2, 4)], 8);
        let s = mm.segments(5, 4, 100);
        assert_eq!(s.len(), 1);
        assert_eq!((s[0].at, s[0].row0, s[0].count), (100, 2, 4));
        assert!(mm.segments(11, 3, 0).is_empty());
        assert!(mm.touches_image(0, 4) && !mm.touches_image(11, 5));
    }

    #[test]
    fn keys_differ_by_image() {
        let (a, b) = (MmInput::new(vec![im(1, 1, 2)], 8), MmInput::new(vec![ImageEmbeds { hash: 99, ..im(1, 1, 2) }], 8));
        let (mut ta, mut tb) = (vec![5i64; 4], vec![5i64; 4]);
        a.keyed(&mut ta);
        b.keyed(&mut tb);
        assert_eq!(ta[0], 5);
        assert_ne!(ta[1], tb[1]);
        assert_ne!(ta[1], ta[2]);
        assert!(ta[1] > 1 << 40);
    }

    #[test]
    fn image_hash_includes_the_image_geometry() {
        let image = |w, h| crate::vision::RgbImage { w, h, data: vec![42; w * h * 3] };
        assert_eq!(image_hash(&image(3, 4)), image_hash(&image(3, 4)));
        assert_ne!(image_hash(&image(3, 4)), image_hash(&image(4, 3)));
    }

    #[test]
    fn row_breaks_and_nope_layout() {
        // 2x3 image starting at token 5: tokens 5..8 are row 0, 8 is [IMG_BREAK], 9..12 are row 1, 12 is [IMG_END].
        let mm = MmInput::with_layout(vec![im(5, 2, 3)], 8, true, false);
        assert!(!mm.uses_mrope());
        for j in 0..16 {
            assert_eq!(mm.pos3(j), [j as i64; 3]);
        }
        // Chunk spanning across the row break: indices 6..11 (len 5) at step offset 100.
        let segs = mm.segments(6, 5, 100);
        assert_eq!(segs.len(), 2);
        assert_eq!((segs[0].at, segs[0].row0, segs[0].count), (100, 1, 2)); // indices 6, 7 -> emb 1, 2
        assert_eq!((segs[1].at, segs[1].row0, segs[1].count), (103, 3, 2)); // index 8 skipped, 9, 10 -> emb 3, 4
        // Prefix-cache keying leaves [IMG_BREAK] (8) and [IMG_END] (12) intact, keys all 6 image rows.
        let mut toks = vec![1, 2, 3, 4, 5, 10, 10, 10, 12, 10, 10, 10, 13, 99];
        mm.keyed(&mut toks);
        assert_eq!(toks[8], 12);
        assert_eq!(toks[12], 13);
        assert_eq!(toks[13], 99);
        for &idx in &[5, 6, 7, 9, 10, 11] {
            assert!(is_image_key(toks[idx]), "expected image key at {idx}");
        }
    }
}
