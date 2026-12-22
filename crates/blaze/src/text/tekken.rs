//! Compile Tekken ranks into the same byte-level BPE used by the streaming decoder.
use anyhow::{Result, anyhow, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde::Deserialize;
use std::path::Path;
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::{
    byte_level::ByteLevel,
    sequence::Sequence,
    split::{Split, SplitPattern},
};
use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};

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
struct Tekken {
    config: Config,
    vocab: Vec<Piece>,
    special_tokens: Vec<Special>,
}

pub(super) fn load(path: &Path) -> Result<Tokenizer> {
    let Tekken {
        config,
        vocab,
        special_tokens,
    } = serde_json::from_slice(&std::fs::read(path)?)?;
    let base = config.default_num_special_tokens;
    ensure!(
        config.version == "v15"
            && special_tokens.len() == base
            && config.default_vocab_size == vocab.len() + base
            && vocab.len() >= 256
            && u32::try_from(config.default_vocab_size).is_ok(),
        "unsupported Tekken vocabulary or version"
    );
    let mut next = 256;
    let alphabet: [char; 256] = std::array::from_fn(|b| {
        if matches!(b,33..=126|161..=172|174..=255) {
            b as u8 as char
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        }
    });
    let mut words = Vocab::default();
    let mut merges = Vec::new();
    for (i, p) in vocab.into_iter().enumerate() {
        let bytes = STANDARD.decode(p.token_bytes)?;
        ensure!(
            p.rank == i && !bytes.is_empty() && (i >= 256 || bytes == [i as u8]),
            "bad Tekken rank {i}"
        );
        let word: String = bytes.iter().map(|&b| alphabet[b as usize]).collect();
        // All valid decompositions inherit the rank of the merged byte string.
        let start = merges.len();
        for (j, _) in word.char_indices().skip(1) {
            let (left, right) = word.split_at(j);
            if words.contains_key(left) && words.contains_key(right) {
                merges.push((left.to_owned(), right.to_owned()));
            }
        }
        ensure!(
            i < 256 || merges.len() > start,
            "Tekken rank {i} has no lower-ranked pair"
        );
        ensure!(
            words.insert(word, (base + i) as u32).is_none(),
            "duplicate Tekken bytes at rank {i}"
        );
    }
    let mut special = Vec::with_capacity(base);
    for (i, s) in special_tokens.into_iter().enumerate() {
        ensure!(
            s.rank == i && words.insert(s.token_str.clone(), i as u32).is_none(),
            "bad Tekken special rank {i}"
        );
        special.push(AddedToken::from(s.token_str, true));
    }
    let model = BPE::builder()
        .vocab_and_merges(words, merges)
        .build()
        .map_err(|e| anyhow!("Tekken BPE: {e}"))?;
    let split = Split::new(
        SplitPattern::Regex(config.pattern),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(|e| anyhow!("Tekken pattern: {e}"))?;
    let byte = ByteLevel::new(false, false, false);
    let mut tok = Tokenizer::new(model);
    tok.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), byte.into()])));
    tok.with_decoder(Some(byte));
    tok.add_special_tokens(&special);
    Ok(tok)
}

#[test]
#[ignore = "requires BLAZE_TEKKEN_MODEL pointing to a Tekken v15 checkpoint"]
fn tekken_v15_reference() -> Result<()> {
    let t = super::Text::load(Path::new(&std::env::var("BLAZE_TEKKEN_MODEL")?))?;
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
    Ok(())
}
