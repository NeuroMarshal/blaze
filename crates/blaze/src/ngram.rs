const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(SPLITMIX_GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(SPLITMIX_M1);
    v = (v ^ (v >> 27)).wrapping_mul(SPLITMIX_M2);
    v ^ (v >> 31)
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3u64;
    while d.saturating_mul(d) <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

/// Deterministic Qwen4 PLE n-gram hash tables `(layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets)`
/// matching `modeling_qwen4_moe.py` when a checkpoint omits those non-persistent buffers.
pub(crate) fn ple_hash_tables(
    vocab_size: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    vocab_size_base: usize,
    ple_layer_index: usize,
    seed: u64,
) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let max_long = i64::MAX as u64;
    let mult_max = max_long / (vocab_size.max(1) as u64);
    let half_bound = (mult_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    let mut multipliers = Vec::with_capacity(ngram_size);
    for idx in 0..ngram_size {
        let v = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((idx + 1) as u64));
        multipliers.push((2 * (splitmix64(v) % half_bound) + 1) as i64);
    }
    let ngram_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
    let mut sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut total = 0i64;
    let base_start = vocab_size_base.saturating_sub(1) as u64;
    for h in 0..ngram_heads {
        let global_h = ple_layer_index * ngram_heads + h;
        let sz = nth_prime_after(base_start, global_h + 1) as i64;
        sizes.push(sz);
        offsets.push(total);
        total += sz;
    }
    (multipliers, sizes, offsets)
}

pub(crate) fn embedding_rows(
    prev: &[i64],
    tokens: &[i64],
    eos: i64,
    hpn: usize,
    mult: &[i64],
    sizes: &[i64],
    offsets: &[i64],
) -> Vec<i64> {
    let mut win: Vec<i64> = vec![eos, eos];
    for (i, &t) in prev.iter().rev().take(2).enumerate() {
        win[1 - i] = t;
    }
    win.extend_from_slice(tokens);
    let mut ids = Vec::with_capacity(tokens.len() * 2 * hpn);
    for i in 0..tokens.len() {
        let (w0, w1, w2) = (win[i], win[i + 1], win[i + 2]);
        let reach = if w1 == eos {
            0
        } else if w0 == eos {
            1
        } else {
            2
        };
        let t1 = (if reach >= 1 { w1 } else { eos }) as u64;
        let t2 = (if reach >= 2 { w0 } else { eos }) as u64;
        let m2 = (w2 as u64).wrapping_mul(mult[0] as u64) ^ t1.wrapping_mul(mult[1] as u64);
        let m3 = m2 ^ t2.wrapping_mul(mult[2] as u64);
        for h in 0..2 * hpn {
            let mix = (if h < hpn { m2 } else { m3 }) as i64;
            ids.push(mix.rem_euclid(sizes[h]) + offsets[h]);
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_hash_tables_match_qwen4_35b_a3b_checkpoint() {
        let (mult, sizes, offsets) = ple_hash_tables(248_320, 3, 8, 10_000_000, 0, 1234);
        assert_eq!(mult, vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
        assert_eq!(
            sizes,
            vec![
                10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
            ]
        );
        assert_eq!(offsets[0], 0);
        assert_eq!(offsets[15], 150_002_747);
    }
}
