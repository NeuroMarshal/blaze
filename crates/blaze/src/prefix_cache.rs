use std::collections::HashMap;
use std::sync::Arc;

/// A prompt-cache snapshot. Ordinary admission uses GreedyDual-Size: an entry is worth the prefill it saves (its
/// tokens) on top of the inflation at its last use. Explicit Point boundaries have anchor priority: the first Point
/// can replace the least-worth non-Point, and an uncached branch can replace a Point not used within one cache-capacity
/// of admissions. Prompt/Finish admission cannot evict the last Point. With one cache row, this recency window is one
/// request; KV-pressure eviction does not honor Point admission priority.
struct CacheEntry<S> {
    tokens: Arc<[i64]>,
    snap: S,
    id: u64,
    worth: f64,
    kind: SnapKind,
    hit: bool,
    last_use_epoch: u64,
}

/// Entry IDs stay valid when eviction moves entries in the vector.
fn eviction_index<S>(cache: &[CacheEntry<S>], keep: Option<u64>) -> Option<usize> {
    cache.iter().enumerate().filter(|(_, entry)| Some(entry.id) != keep)
        .min_by(|a,b|a.1.worth.total_cmp(&b.1.worth)).map(|(i,_)|i)
}

/// Admission keeps at least one reusable boundary when a full cache has none yet. An uncached branch first consumes a
/// non-Point row; if none remains, it can replace a Point unused for one cache-capacity of admissions. Recent Points
/// are protected from uncached Point and Prompt/Finish admissions; a cache-derived Point still uses ordinary GDS. With
/// one cache row, the recency window is one request. KV-pressure eviction remains unprotected.
fn cache_admission_victim<S>(
    cache: &[CacheEntry<S>],
    incoming: SnapKind,
    uncached_branch: bool,
    epoch: u64,
    cache_rows: usize,
) -> Option<(usize, bool)> {
    let points = cache.iter().filter(|e| e.kind == SnapKind::Point).count();
    if incoming == SnapKind::Point && points == 0 {
        return eviction_index_kind(cache, |e| e.kind != SnapKind::Point).map(|i| (i, true));
    }
    if incoming == SnapKind::Point && uncached_branch
        && let Some(i) = eviction_index_kind(cache, |e| e.kind != SnapKind::Point)
    {
        return Some((i, true));
    }
    if incoming == SnapKind::Point && uncached_branch && cache_rows > 0
        && let Some((i, _)) = cache.iter().enumerate()
            .filter(|(_, e)| e.kind == SnapKind::Point && epoch.saturating_sub(e.last_use_epoch) >= cache_rows as u64)
            .min_by_key(|(_, e)| e.last_use_epoch)
    {
        return Some((i, true));
    }
    eviction_index_kind(cache, |e| {
        if e.kind != SnapKind::Point {
            return true;
        }
        let last_anchor = incoming != SnapKind::Point && points == 1;
        let recent = cache_rows > 0 && epoch.saturating_sub(e.last_use_epoch) < cache_rows as u64;
        let protect_recent = incoming != SnapKind::Point || uncached_branch;
        !last_anchor && !(protect_recent && recent)
    }).map(|i| (i, false))
}

fn eviction_index_kind<S>(cache: &[CacheEntry<S>], eligible: impl Fn(&CacheEntry<S>) -> bool) -> Option<usize> {
    cache.iter().enumerate().filter(|(_, e)| eligible(e))
        .min_by(|a, b| a.1.worth.total_cmp(&b.1.worth)).map(|(i, _)| i)
}

/// Where a prompt-cache snapshot was taken. Its worth is also weighed by how often snapshots of its kind are used
/// (`SnapStats`): with a template that renders earlier assistant turns differently, only the snapshot at a turn's
/// boundary ever matches the next prompt, and the longer prompt-end and conversation-end ones would otherwise keep
/// pushing it out.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SnapKind {
    Point,
    Prompt,
    Finish,
}

pub(crate) fn cache_points(requested: &[usize], granularity: usize, restored: usize, maximum: usize) -> std::collections::VecDeque<usize> {
    let mut points: Vec<_> = requested.iter().map(|p| p / granularity * granularity)
        .filter(|&p| p > restored && p <= maximum).collect();
    points.sort_unstable();
    points.dedup();
    points.into()
}

impl SnapKind {
    fn name(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Prompt => "prompt",
            Self::Finish => "finish",
        }
    }
}

/// Decayed counts per SnapKind: snapshots made, snapshots used at least once.
#[derive(Default)]
struct SnapStats {
    made: [f64; 3],
    used: [f64; 3],
}

impl SnapStats {
    /// Share of the kind's snapshots that are used (prior: one in two).
    fn useful(&self, k: SnapKind) -> f64 {
        (self.used[k as usize] + 1.0) / (self.made[k as usize] + 2.0)
    }

    fn made(&mut self, k: SnapKind) {
        for i in 0..3 {
            self.made[i] *= 0.98;
            self.used[i] *= 0.98;
        }
        self.made[k as usize] += 1.0;
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PrefixHit {
    id: u64,
    pub(crate) tokens: usize,
}

pub(crate) struct Insertion {
    evicted: Option<(SnapKind, f64)>,
    forced: bool,
}

pub(crate) struct PrefixCache<S> {
    entries: Vec<CacheEntry<S>>,
    index: RadixNode,
    next_id: u64,
    rows: usize,
    epoch: u64,
    inflation: f64,
    stats: SnapStats,
}

impl<S> PrefixCache<S> {
    pub(crate) fn new(rows: usize) -> Self {
        Self {
            entries: Vec::new(),
            index: RadixNode::default(),
            next_id: 0,
            rows,
            epoch: 0,
            inflation: 0.0,
            stats: SnapStats::default(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn advance(&mut self) {
        self.epoch = self.epoch.saturating_add(1);
    }

    /// Leave a token for the next forward pass to produce its first prediction.
    pub(crate) fn lookup(&self, tokens: &[i64]) -> Option<PrefixHit> {
        self.index.find(tokens, false)
    }

    pub(crate) fn enabled(&self) -> bool {
        self.rows != 0
    }

    pub(crate) fn lookup_boundary(&self, tokens: &[i64]) -> Option<PrefixHit> {
        self.index.find(tokens, true)
    }

    pub(crate) fn get(&self, hit: PrefixHit) -> Option<&S> {
        self.entries.iter().find(|entry| entry.id == hit.id).map(|entry| &entry.snap)
    }

    pub(crate) fn lowest_worth_id(&self, pred: impl Fn(&S) -> bool) -> Option<u64> {
        self.entries
            .iter()
            .filter(|e| pred(&e.snap))
            .min_by(|a, b| a.worth.total_cmp(&b.worth))
            .map(|e| e.id)
    }

    pub(crate) fn get_by_id(&self, id: u64) -> Option<&S> {
        self.entries.iter().find(|entry| entry.id == id).map(|entry| &entry.snap)
    }

    pub(crate) fn get_by_id_mut(&mut self, id: u64) -> Option<&mut S> {
        self.entries.iter_mut().find(|entry| entry.id == id).map(|entry| &mut entry.snap)
    }

    pub(crate) fn touch(&mut self, hit: PrefixHit, refresh_worth: bool) {
        let Some(entry) = self.entries.iter_mut().find(|entry| entry.id == hit.id) else { return };
        entry.last_use_epoch = self.epoch;
        if refresh_worth {
            if !entry.hit {
                entry.hit = true;
                self.stats.used[entry.kind as usize] += 1.0;
            }
            entry.worth = self.inflation + entry.tokens.len() as f64 * self.stats.useful(entry.kind);
        }
    }

    pub(crate) fn evict(&mut self, keep: Option<PrefixHit>) -> Option<S> {
        let index = eviction_index(&self.entries, keep.map(|hit| hit.id))?;
        Some(self.remove(index).snap)
    }

    fn remove(&mut self, index: usize) -> CacheEntry<S> {
        let entry = self.entries.swap_remove(index);
        self.index.remove(&entry.tokens, 0);
        self.inflation = self.inflation.max(entry.worth);
        entry
    }

    pub(crate) fn prepare_insert(
        &mut self, tokens: &[i64], kind: SnapKind, uncached_branch: bool,
    ) -> Option<(Insertion, Option<S>)> {
        self.prepare_insert_if(tokens, kind, uncached_branch, |_| true)
    }

    pub(crate) fn prepare_insert_if(
        &mut self, tokens: &[i64], kind: SnapKind, uncached_branch: bool,
        fits: impl FnOnce(Option<&S>) -> bool,
    ) -> Option<(Insertion, Option<S>)> {
        if self.rows == 0 || tokens.is_empty()
            || self.index.find(tokens, true).is_some_and(|hit| hit.tokens == tokens.len())
        {
            return None;
        }
        let mut insertion = Insertion { evicted: None, forced: false };
        let mut released = None;
        if self.len() == self.rows {
            let Some((index, forced)) = cache_admission_victim(&self.entries, kind, uncached_branch, self.epoch, self.rows) else {
                crate::logging::event(crate::logging::Level::Debug, "cache.decision", serde_json::json!({
                    "action":"bypass", "kind":kind.name(), "tokens":tokens.len(), "reason":"no eligible victim",
                    "point_entries":self.entries.iter().filter(|e|e.kind==SnapKind::Point).count(),
                    "cache_epoch":self.epoch, "cache_rows":self.rows
                }));
                return None;
            };
            let victim = &self.entries[index];
            let candidate = self.inflation + tokens.len() as f64 * self.stats.useful(kind);
            if !forced && candidate <= victim.worth {
                crate::logging::event(crate::logging::Level::Debug, "cache.decision", serde_json::json!({
                    "action":"bypass", "kind":kind.name(), "tokens":tokens.len(), "candidate_worth":candidate,
                    "victim_kind":victim.kind.name(), "victim_worth":victim.worth, "inflation":self.inflation,
                    "reason":"lower worth", "cache_epoch":self.epoch,
                    "victim_last_use_epoch":victim.last_use_epoch, "cache_rows":self.rows
                }));
                return None;
            }
            if !fits(Some(&victim.snap)) {
                return None;
            }
            insertion.forced = forced;
            let removed = self.remove(index);
            insertion.evicted = Some((removed.kind, removed.worth));
            released = Some(removed.snap);
        } else if !fits(None) {
            return None;
        }
        Some((insertion, released))
    }

    pub(crate) fn insert(&mut self, insertion: Insertion, tokens: Vec<i64>, snap: S, kind: SnapKind) {
        let worth = self.inflation + tokens.len() as f64 * self.stats.useful(kind);
        let id = self.next_id;
        self.next_id += 1;
        self.stats.made(kind);
        let tokens = Arc::<[i64]>::from(tokens);
        let len = tokens.len();
        self.index.insert(tokens.clone(), 0, id);
        self.entries.push(CacheEntry { tokens, snap, id, worth, kind, hit: false, last_use_epoch: self.epoch });
        crate::logging::event(crate::logging::Level::Debug, "cache.decision", serde_json::json!({
            "action":"admit", "kind":kind.name(), "tokens":len,
            "worth":worth, "inflation":self.inflation,
            "point_anchor_override":insertion.forced,
            "cache_epoch":self.epoch, "cache_rows":self.rows,
            "evicted_kind":insertion.evicted.map(|(kind, _)| kind.name()), "evicted_worth":insertion.evicted.map(|(_, worth)| worth)
        }));
    }
}

#[derive(Default)]
struct RadixNode {
    entry: Option<(u64, Arc<[i64]>)>,
    children: HashMap<i64, RadixEdge>,
}

struct RadixEdge {
    key: Arc<[i64]>,
    end: usize,
    node: RadixNode,
}

impl RadixNode {
    fn find(&self, key: &[i64], include_exact: bool) -> Option<PrefixHit> {
        let mut node = self;
        let mut offset = 0;
        let mut hit = None;
        loop {
            if (include_exact || offset < key.len()) && let Some((id, _)) = &node.entry {
                hit = Some(PrefixHit { id: *id, tokens: offset });
            }
            let Some(edge) = key.get(offset).and_then(|first| node.children.get(first)) else { return hit };
            if key.get(offset..edge.end) != Some(&edge.key[offset..edge.end]) {
                return hit;
            }
            offset = edge.end;
            node = &edge.node;
        }
    }

    fn insert(&mut self, key: Arc<[i64]>, offset: usize, id: u64) {
        if offset == key.len() {
            debug_assert!(self.entry.is_none());
            self.entry = Some((id, key));
            return;
        }
        let first = key[offset];
        let Some(edge) = self.children.get_mut(&first) else {
            self.children.insert(first, RadixEdge {
                end: key.len(), key: key.clone(),
                node: RadixNode { entry: Some((id, key)), ..Self::default() },
            });
            return;
        };
        let split = offset + key[offset..].iter().zip(&edge.key[offset..edge.end])
            .take_while(|(a, b)| a == b).count();
        if split < edge.end {
            let branch = RadixEdge {
                key: std::mem::replace(&mut edge.key, key.clone()),
                end: std::mem::replace(&mut edge.end, split),
                node: std::mem::take(&mut edge.node),
            };
            edge.node.children.insert(branch.key[split], branch);
        }
        edge.node.insert(key, split, id);
    }

    fn remove(&mut self, key: &[i64], offset: usize) {
        if offset == key.len() {
            self.entry = None;
            return;
        }
        let first = &key[offset];
        let edge = self.children.get_mut(first).expect("cached key");
        edge.node.remove(key, edge.end);
        if let Some((_, key)) = &edge.node.entry {
            edge.key = key.clone();
        } else {
            match edge.node.children.len() {
                0 => { self.children.remove(first); }
                1 => *edge = std::mem::take(&mut edge.node.children).into_values().next().unwrap(),
                _ => edge.key = edge.node.children.values().next().unwrap().key.clone(),
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn radix_branches_keep_the_protected_prefix() {
        let mut cache = PrefixCache::new(3);
        let prefix = vec![1, 2];
        let left = vec![1, 2, 3, 4];
        let right = vec![1, 2, 7, 8];
        for key in [&left, &right, &prefix] {
            let (insertion, evicted) = cache.prepare_insert(key, SnapKind::Prompt, false).unwrap();
            assert!(evicted.is_none());
            cache.insert(insertion, key.clone(), key.clone(), SnapKind::Prompt);
        }
        assert_eq!(cache.lookup(&prefix).map(|hit| hit.tokens), None);
        assert_eq!(cache.lookup(&left).map(|hit| hit.tokens), Some(2));
        assert_eq!(cache.lookup(&[1, 2, 3]).map(|hit| hit.tokens), Some(2));
        assert!(cache.lookup(&[1, 9, 9]).is_none());
        let left_hit = cache.lookup(&[1, 2, 3, 4, 9]).unwrap();
        let right_hit = cache.lookup(&[1, 2, 7, 8, 9]).unwrap();
        cache.touch(left_hit, true);
        cache.touch(right_hit, true);
        assert_eq!(cache.get(left_hit), Some(&left));
        assert_eq!(cache.get(right_hit), Some(&right));
        assert_eq!(cache.evict(Some(left_hit)), Some(prefix));
        assert_eq!(cache.evict(Some(left_hit)), Some(right));
        assert!(cache.evict(Some(left_hit)).is_none());
        assert!(cache.get(right_hit).is_none());
        assert!(cache.lookup(&[1, 2, 7, 8, 9]).is_none());
        assert_eq!(cache.lookup(&[1, 2, 3, 4, 9]).map(|hit| hit.tokens), Some(4));
        assert_eq!(cache.evict(None), Some(left));
        assert!(cache.index.children.is_empty());
    }

    #[test]
    fn rejects_duplicate_snapshots_before_evicting() {
        let mut cache = PrefixCache::new(1);
        let saved = vec![1, 2];
        let (insertion, _) = cache.prepare_insert(&saved, SnapKind::Prompt, false).unwrap();
        cache.insert(insertion, saved.clone(), (), SnapKind::Prompt);
        assert!(cache.prepare_insert(&saved, SnapKind::Point, true).is_none());
        assert_eq!(cache.lookup(&[1, 2, 3, 4]).map(|hit| hit.tokens), Some(2));
    }

    fn key_id(key: &str) -> i64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        key.hash(&mut h);
        h.finish() as i64
    }

    fn fake_entry(row: usize, key: &str, len: usize, kind: SnapKind, worth: f64, hit: bool) -> CacheEntry<()> {
        let mut tokens = vec![0; len];
        tokens[0] = key_id(key);
        CacheEntry {
            tokens: tokens.into(),
            snap: (),
            id: row as u64,
            worth,
            kind,
            hit,
            last_use_epoch: 0,
        }
    }

    fn remember_fake(
        cache: &mut Vec<CacheEntry<()>>,
        stats: &mut SnapStats,
        inflation: &mut f64,
        row: &mut usize,
        key: &str,
        len: usize,
        kind: SnapKind,
        uncached_branch: bool,
        epoch: u64,
        cache_rows: usize,
    ) -> bool {
        if cache.iter().any(|e| e.tokens[0] == key_id(key)) {
            return false;
        }
        let Some((i, forced_point)) = cache_admission_victim(cache, kind, uncached_branch, epoch, cache_rows) else { return false };
        let candidate = *inflation + len as f64 * stats.useful(kind);
        if !forced_point && candidate <= cache[i].worth {
            return false;
        }
        let e = cache.swap_remove(i);
        *inflation = (*inflation).max(e.worth);
        let worth = *inflation + len as f64 * stats.useful(kind);
        stats.made(kind);
        let mut entry = fake_entry(*row, key, len, kind, worth, false);
        entry.last_use_epoch = epoch;
        cache.push(entry);
        *row += 1;
        true
    }

    fn hit_fake(cache: &mut [CacheEntry<()>], stats: &mut SnapStats, inflation: f64, key: &str, epoch: u64) -> bool {
        let Some(e) = cache.iter_mut().find(|e| e.tokens[0] == key_id(key)) else { return false };
        if !e.hit {
            e.hit = true;
            stats.used[e.kind as usize] += 1.0;
        }
        e.last_use_epoch = epoch;
        e.worth = inflation + e.tokens.len() as f64 * stats.useful(e.kind);
        true
    }

    #[test]
    fn prefix_protection_survives_swap_removal() {
        let entry=|row,worth|CacheEntry{tokens:vec![row as i64].into(),snap:(),id:row as u64,worth,kind:SnapKind::Prompt,hit:false,last_use_epoch:0};
        let mut cache=vec![entry(10,0.),entry(11,1.),entry(12,-1.)];
        // The protected entry starts last: first eviction moves it into slot zero.
        let first=eviction_index(&cache,Some(12)).unwrap();
        assert_eq!(cache[first].id,10);
        cache.swap_remove(first);
        let second=eviction_index(&cache,Some(12)).unwrap();
        assert_eq!(cache[second].id,11);
        cache.swap_remove(second);
        assert!(eviction_index(&cache,Some(12)).is_none());
    }

    #[test]
    fn point_anchor_survives_mixed_stale_cache_and_short_side_traffic() {
        let mut cache = Vec::new();
        let mut stats = SnapStats::default();
        let mut inflation = 0.0;
        let mut row = 0;
        for (key, len, kind) in [
            ("old32p", 32_768, SnapKind::Prompt),
            ("old32f", 32_768, SnapKind::Finish),
            ("old131p", 131_072, SnapKind::Prompt),
            ("old131f", 131_072, SnapKind::Finish),
        ] {
            let worth = inflation + len as f64 * stats.useful(kind);
            stats.made(kind);
            cache.push(fake_entry(row, key, len, kind, worth, false));
            row += 1;
        }
        // Native benchmark priming hits Prompt snapshots; Finish uses a different chat-template thinking marker.
        for key in ["old32p", "old131p"] {
            let e = cache.iter_mut().find(|e| e.tokens[0] == key_id(key)).unwrap();
            e.hit = true;
            stats.used[SnapKind::Prompt as usize] += 1.0;
            e.worth = inflation + e.tokens.len() as f64 * stats.useful(SnapKind::Prompt);
        }

        let mut point_hits = 0;
        let mut epoch = 0;
        for turn in 1..=6 {
            epoch += 1;
            if turn > 1 {
                point_hits += hit_fake(&mut cache, &mut stats, inflation, "main-point", epoch) as usize;
            }
            remember_fake(&mut cache, &mut stats, &mut inflation, &mut row, "main-point", 1_544, SnapKind::Point, turn == 1, epoch, 4);
            remember_fake(
                &mut cache,
                &mut stats,
                &mut inflation,
                &mut row,
                &format!("main-prompt-{turn}"),
                1_544,
                SnapKind::Prompt,
                false,
                epoch,
                4,
            );
            remember_fake(
                &mut cache,
                &mut stats,
                &mut inflation,
                &mut row,
                &format!("main-finish-{turn}"),
                1_600,
                SnapKind::Finish,
                false,
                epoch,
                4,
            );
            if turn == 1 {
                assert!(cache.iter().any(|e| e.tokens[0] == key_id("main-point") && e.kind == SnapKind::Point));
                assert!(cache.iter().any(|e| e.tokens[0] == key_id("main-prompt-1") && e.kind == SnapKind::Prompt),
                        "non-Point entries retain the other cache rows");
            }
            for side in 0..2 {
                epoch += 1;
                for kind in [SnapKind::Point, SnapKind::Prompt, SnapKind::Finish] {
                    let key = format!("side-{turn}-{side}-{}", kind.name());
                    remember_fake(&mut cache, &mut stats, &mut inflation, &mut row, &key, 49, kind, true, epoch, 4);
                    assert!(cache.iter().any(|e| e.tokens[0] == key_id("main-point") && e.kind == SnapKind::Point),
                            "a 49-token side request must not evict the main Point");
                }
            }
        }
        assert_eq!(point_hits, 5, "the next chat reuses only the stable Point boundary");
    }

    #[test]
    fn one_cache_slot_prefers_point_anchor() {
        let point = fake_entry(1, "main-point", 1_544, SnapKind::Point, 800.0, true);
        assert!(cache_admission_victim(&[point], SnapKind::Prompt, false, 0, 1).is_none());
        assert!(cache_admission_victim(
            &[fake_entry(2, "old", 131_072, SnapKind::Finish, 30_000.0, false)],
            SnapKind::Point,
            false,
            0,
            1,
        )
        .is_some_and(|(_, forced)| forced));
    }

    #[test]
    fn recent_point_yields_cache_space_to_new_branch_and_survives_side_branches() {
        let mut cache = vec![
            fake_entry(0, "old-point", 15_000, SnapKind::Point, 40_000.0, false),
            fake_entry(1, "old-prompt", 32_768, SnapKind::Prompt, 60_000.0, false),
            fake_entry(2, "old-finish-a", 32_768, SnapKind::Finish, 61_000.0, false),
            fake_entry(3, "old-finish-b", 131_072, SnapKind::Finish, 62_000.0, false),
        ];
        for entry in &mut cache {
            entry.last_use_epoch = 1;
        }
        let mut stats = SnapStats::default();
        let mut inflation = 0.0;
        let mut row = 4;

        // The cache entries were last used at epoch 1; the main branch arrives at epoch 2, still within the four-row window.
        assert!(remember_fake(&mut cache, &mut stats, &mut inflation, &mut row,
            "main-point", 1_544, SnapKind::Point, true, 2, 4));
        assert!(cache.iter().any(|e| e.tokens[0] == key_id("old-point")));
        assert!(cache.iter().any(|e| e.tokens[0] == key_id("main-point")));

        for epoch in [3, 4] {
            for kind in [SnapKind::Point, SnapKind::Prompt, SnapKind::Finish] {
                remember_fake(&mut cache, &mut stats, &mut inflation, &mut row,
                    &format!("side-{epoch}-{}", kind.name()), 49, kind, kind == SnapKind::Point, epoch, 4);
            }
            assert!(cache.iter().any(|e| e.tokens[0] == key_id("main-point")),
                "side Point must not replace the recent main Point inside the recency window");
        }
        assert!(cache.iter().any(|e| e.tokens[0] == key_id("old-point")),
            "side traffic must not evict the existing recent Point either");

        assert!(hit_fake(&mut cache, &mut stats, inflation, "main-point", 5));
        assert_eq!(cache.iter().find(|e| e.tokens[0] == key_id("main-point")).unwrap().last_use_epoch, 5);
    }

    #[test]
    fn stale_point_is_replaced_when_no_nonpoint_slot_remains() {
        let mut point = fake_entry(0, "stale-point", 15_000, SnapKind::Point, 40_000.0, false);
        point.last_use_epoch = 1;
        assert_eq!(cache_admission_victim(&[point], SnapKind::Point, true, 5, 4), Some((0, true)));
    }

    #[test]
    fn inflation_jump_does_not_evict_recent_points_for_side_snapshots() {
        let mut cache = vec![
            fake_entry(0, "main-point", 1_544, SnapKind::Point, 20.0, true),
            fake_entry(1, "other-point", 800, SnapKind::Point, 30.0, false),
            fake_entry(2, "prompt", 4_000, SnapKind::Prompt, 100.0, false),
            fake_entry(3, "finish", 4_100, SnapKind::Finish, 110.0, false),
        ];
        cache[0].last_use_epoch = 3;
        cache[1].last_use_epoch = 4;
        let mut stats = SnapStats::default();
        let mut inflation = 1_000_000.0;
        let mut row = 4;

        for (key, kind, uncached) in [
            ("side-point", SnapKind::Point, true),
            ("side-prompt", SnapKind::Prompt, false),
            ("side-finish", SnapKind::Finish, false),
        ] {
            remember_fake(&mut cache, &mut stats, &mut inflation, &mut row,
                key, 49, kind, uncached, 5, 4);
            assert!(cache.iter().any(|e| e.tokens[0] == key_id("main-point")));
            assert!(cache.iter().any(|e| e.tokens[0] == key_id("other-point")));
        }
    }

    #[test]
    fn lowest_worth_id_filters_to_vram_tier_and_updates_in_place() {
        let mut cache = PrefixCache::new(4);
        // Simulate VRAM rows [2, 3] and Host RAM rows [4, 5].
        for (tok, row) in [(vec![1, 2], 2usize), (vec![3, 4, 5, 6], 3usize), (vec![7], 4usize)] {
            let (ins, evicted) = cache.prepare_insert(&tok, SnapKind::Prompt, false).unwrap();
            assert!(evicted.is_none());
            cache.insert(ins, tok, row, SnapKind::Prompt);
        }
        // Row 4 (host) has fewer tokens (lower worth) than row 2 (VRAM), but predicate restricts to VRAM [2, 4).
        let victim_id = cache.lowest_worth_id(|&r| (2..4).contains(&r)).unwrap();
        assert_eq!(cache.get_by_id(victim_id), Some(&2));
        *cache.get_by_id_mut(victim_id).unwrap() = 5;
        assert_eq!(cache.get_by_id(victim_id), Some(&5));
        // Now only row 3 remains in VRAM [2, 4).
        let next_victim = cache.lowest_worth_id(|&r| (2..4).contains(&r)).unwrap();
        assert_eq!(cache.get_by_id(next_victim), Some(&3));
    }
}
