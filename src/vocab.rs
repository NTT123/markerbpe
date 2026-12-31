//! The vocabulary, and each unit cut into the fewest tokens.
//!
//! The cut is Viterbi over the entries' scores, done as Hugging Face's Unigram
//! model does it (`encode_optimized`), tie-breaking included: positions from
//! left to right, entries at a position from short to long, and an end
//! position keeps the first path that reached it unless a later one scores
//! strictly higher. train() scores every entry about -1, so the fewest tokens
//! win, and among equally short cuts the one using more common entries.

use rustc_hash::FxHashMap;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

const NONE: u32 = u32::MAX;
/// Units longer than this are cut every time instead of cached.
const CACHE_UNIT: usize = 48;
/// Units a thread keeps cached before it clears the cache.
const CACHE_SIZE: usize = 1 << 17;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

/// A byte trie: the root indexes its children directly, other nodes keep
/// theirs sorted in one array.
struct Trie {
    root: [u32; 256],
    nodes: Vec<Node>,
    edges: Vec<(u8, u32)>,
}

#[derive(Clone, Copy)]
struct Node {
    first: u32,
    count: u32,
    entry: u32,
}

impl Trie {
    fn new(pieces: &[Vec<u8>]) -> Trie {
        // Build with maps, then store the children of each node side by side.
        let mut children: Vec<FxHashMap<u8, u32>> = vec![FxHashMap::default()];
        let mut entry = vec![NONE];
        for (id, piece) in pieces.iter().enumerate() {
            let mut node = 0usize;
            for &b in piece {
                let next = children.len() as u32;
                let child = *children[node].entry(b).or_insert(next);
                if child == next {
                    children.push(FxHashMap::default());
                    entry.push(NONE);
                }
                node = child as usize;
            }
            entry[node] = id as u32;
        }
        let mut root = [0u32; 256];
        for (&b, &child) in &children[0] {
            root[b as usize] = child;
        }
        let mut nodes = Vec::with_capacity(children.len());
        let mut edges = Vec::new();
        for (k, map) in children.iter().enumerate() {
            let mut sorted: Vec<(u8, u32)> = map.iter().map(|(&b, &c)| (b, c)).collect();
            sorted.sort_unstable();
            nodes.push(Node {
                first: edges.len() as u32,
                count: sorted.len() as u32,
                entry: entry[k],
            });
            edges.extend(sorted);
        }
        Trie { root, nodes, edges }
    }

    #[inline]
    fn child(&self, node: u32, b: u8) -> u32 {
        if node == 0 {
            return self.root[b as usize];
        }
        let n = self.nodes[node as usize];
        let edges = &self.edges[n.first as usize..(n.first + n.count) as usize];
        if edges.len() <= 8 {
            edges.iter().find(|e| e.0 == b).map_or(0, |e| e.1)
        } else {
            edges
                .binary_search_by_key(&b, |e| e.0)
                .map_or(0, |k| edges[k].1)
        }
    }
}

pub struct Vocab {
    pub pieces: Vec<Vec<u8>>,
    pub scores: Vec<f64>,
    trie: Trie,
    bytes: [u32; 256],
    id: u64,
}

impl Vocab {
    /// A vocabulary from raw-byte entries and their scores. Every single byte
    /// must be an entry, so that any unit can be cut.
    pub fn new(pieces: Vec<Vec<u8>>, scores: Vec<f64>) -> Result<Vocab, String> {
        if pieces.len() != scores.len() {
            return Err("one score per entry".into());
        }
        let mut seen = FxHashMap::default();
        let mut bytes = [NONE; 256];
        for (id, piece) in pieces.iter().enumerate() {
            if piece.is_empty() {
                return Err(format!("entry {id} is empty"));
            }
            if let Some(first) = seen.insert(piece.as_slice(), id) {
                return Err(format!("entries {first} and {id} are the same"));
            }
            if piece.len() == 1 {
                bytes[piece[0] as usize] = id as u32;
            }
        }
        if let Some(b) = bytes.iter().position(|&id| id == NONE) {
            return Err(format!("byte {b:#04x} has no entry of its own"));
        }
        let trie = Trie::new(&pieces);
        Ok(Vocab {
            pieces,
            scores,
            trie,
            bytes,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
        })
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Cut one unit into entries, appending their ids to `out`.
    pub fn cut(&self, unit: &[u8], out: &mut Vec<u32>, best: &mut Lattice) {
        let n = unit.len();
        best.reset(n);
        for start in 0..n {
            let base = best.score[start];
            let mut node = 0u32;
            for (depth, &b) in unit[start..].iter().enumerate() {
                node = self.trie.child(node, b);
                if node == 0 {
                    break;
                }
                let entry = self.trie.nodes[node as usize].entry;
                if entry == NONE {
                    continue;
                }
                let end = start + depth + 1;
                let score = self.scores[entry as usize] + base;
                if best.start[end] == NONE || score > best.score[end] {
                    best.score[end] = score;
                    best.start[end] = start as u32;
                    best.entry[end] = entry;
                }
            }
        }
        let at = out.len();
        let mut end = n;
        while end > 0 {
            out.push(best.entry[end]);
            end = best.start[end] as usize;
        }
        out[at..].reverse();
    }

    /// Cut each unit, with the thread's cache of units already cut.
    pub fn cut_all<'u>(&self, units: impl Iterator<Item = &'u [u8]>, out: &mut Vec<u32>) {
        CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            let Cache { vocab, map, lattice, ids } = &mut *cache;
            if *vocab != self.id {
                map.clear();
                *vocab = self.id;
            }
            for unit in units {
                if unit.len() == 1 {
                    out.push(self.bytes[unit[0] as usize]);
                    continue;
                }
                if unit.len() > CACHE_UNIT {
                    self.cut(unit, out, lattice);
                    continue;
                }
                if let Some(found) = map.get(unit) {
                    out.extend_from_slice(found);
                    continue;
                }
                ids.clear();
                self.cut(unit, ids, lattice);
                out.extend_from_slice(ids);
                if map.len() >= CACHE_SIZE {
                    map.clear();
                }
                map.insert(unit.into(), ids.as_slice().into());
            }
        })
    }
}

/// The best path ending at each position of a unit.
#[derive(Default)]
pub struct Lattice {
    score: Vec<f64>,
    start: Vec<u32>,
    entry: Vec<u32>,
}

impl Lattice {
    fn reset(&mut self, n: usize) {
        self.score.clear();
        self.score.resize(n + 1, 0.0);
        self.start.clear();
        self.start.resize(n + 1, NONE);
        self.entry.clear();
        self.entry.resize(n + 1, NONE);
    }
}

#[derive(Default)]
struct Cache {
    vocab: u64,
    map: FxHashMap<Box<[u8]>, Box<[u32]>>,
    lattice: Lattice,
    ids: Vec<u32>,
}

thread_local! {
    static CACHE: RefCell<Cache> = RefCell::new(Cache::default());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab(extra: &[&str]) -> Vocab {
        let mut pieces: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        pieces.extend(extra.iter().map(|p| p.as_bytes().to_vec()));
        let scores = vec![-1.0; pieces.len()];
        Vocab::new(pieces, scores).unwrap()
    }

    #[test]
    fn cuts_into_the_fewest_tokens() {
        let v = vocab(&["ab", "bc", "abc", "cd"]);
        let mut out = Vec::new();
        v.cut(b"abcd", &mut out, &mut Lattice::default());
        let pieces: Vec<&[u8]> = out.iter().map(|&i| v.pieces[i as usize].as_slice()).collect();
        assert_eq!(pieces, [b"ab".as_slice(), b"cd"]);
    }

    #[test]
    fn ties_go_to_the_path_found_first() {
        // a + aa and aa + a score the same; the split at the earlier start wins.
        let v = vocab(&["aa"]);
        let mut out = Vec::new();
        v.cut(b"aaa", &mut out, &mut Lattice::default());
        let pieces: Vec<&[u8]> = out.iter().map(|&i| v.pieces[i as usize].as_slice()).collect();
        assert_eq!(pieces, [b"a".as_slice(), b"aa"]);
    }
}
