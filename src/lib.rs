//! The Rust core of markerbpe: the marker step, the fewest-token cut (Hugging
//! Face's Unigram search, run on raw bytes), decoding, and the unit counts
//! behind training's clean-up. Hugging Face's BPE trainer runs from Python.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use rustc_hash::FxHashMap;
use std::sync::{Arc, Mutex};

mod chars;
mod restore;
mod split;
mod tables;
mod units;
mod vocab;

use units::{Rules, Units, Work};
use vocab::{Lattice, Vocab};

/// The printable stand-in for each byte, as Hugging Face's ByteLevel writes it.
fn byte_letters() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0..256u32 {
        let plain = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        table[b as usize] = if plain {
            char::from_u32(b).unwrap()
        } else {
            next += 1;
            char::from_u32(next - 1).unwrap()
        };
    }
    table
}

fn to_letters(raw: &[u8], letters: &[char; 256], out: &mut String) {
    out.extend(raw.iter().map(|&b| letters[b as usize]));
}

fn from_letters(token: &str, back: &FxHashMap<char, u8>) -> PyResult<Vec<u8>> {
    token
        .chars()
        .map(|c| {
            back.get(&c)
                .copied()
                .ok_or_else(|| PyValueError::new_err(format!("{c:?} is not a byte-level letter")))
        })
        .collect()
}

fn letter_map() -> FxHashMap<char, u8> {
    byte_letters()
        .iter()
        .enumerate()
        .map(|(b, &c)| (c, b as u8))
        .collect()
}

fn parse_rules(names: &[String]) -> PyResult<Rules> {
    let mut rules = Rules::default();
    for name in names {
        match name.as_str() {
            "digits-right" => rules.digits_right = true,
            "digit-table" => {} // acts on the vocabulary only
            "newlines-apart" => rules.newlines_apart = true,
            "number-space" => rules.number_space = true,
            "upper-marker" => rules.upper_marker = true,
            "han-apart" => rules.han_apart = true,
            other => return Err(PyValueError::new_err(format!("unknown rule {other:?}"))),
        }
    }
    Ok(rules)
}

/// One thread pool per process, so that a forked child builds its own.
fn pool() -> Arc<ThreadPool> {
    static POOL: Mutex<Option<(u32, Arc<ThreadPool>)>> = Mutex::new(None);
    let pid = std::process::id();
    let mut slot = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((owner, pool)) = slot.as_ref() {
        if *owner == pid {
            return pool.clone();
        }
    }
    // A pool inherited through fork has no threads here; leave it be.
    if let Some(old) = slot.take() {
        std::mem::forget(old);
    }
    let pool = Arc::new(ThreadPoolBuilder::new().build().expect("a thread pool"));
    *slot = Some((pid, pool.clone()));
    pool
}

fn vocab_from(pieces: Vec<(String, f64)>) -> PyResult<Vocab> {
    let back = letter_map();
    let mut raw = Vec::with_capacity(pieces.len());
    let mut scores = Vec::with_capacity(pieces.len());
    for (token, score) in pieces {
        raw.push(from_letters(&token, &back)?);
        scores.push(score);
    }
    Vocab::new(raw, scores).map_err(PyValueError::new_err)
}

/// A tokenizer: entries with their scores, and the rules of the marker step.
#[pyclass(frozen, module = "markerbpe._core")]
struct Core {
    vocab: Arc<Vocab>,
    rules: Rules,
    ids: FxHashMap<Vec<u8>, u32>,
}

impl Core {
    fn encode_one(&self, text: &str, work: &mut Work, out: &mut Vec<u32>) {
        let units = units::units(text, &self.rules, work);
        self.vocab.cut_all(units.iter(), out);
    }

    fn raw(&self, ids: &[u32]) -> PyResult<Vec<u8>> {
        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let piece = self.vocab.pieces.get(id as usize).ok_or_else(|| {
                PyValueError::new_err(format!("token id {id} is not below {}", self.vocab.len()))
            })?;
            raw.extend_from_slice(piece);
        }
        Ok(raw)
    }

    fn decode_raw(&self, ids: &[u32]) -> PyResult<Vec<u8>> {
        Ok(restore::restore(&self.raw(ids)?, &self.rules))
    }
}

#[pymethods]
impl Core {
    #[new]
    fn new(pieces: Vec<(String, f64)>, rules: Vec<String>) -> PyResult<Self> {
        let vocab = vocab_from(pieces)?;
        let ids = vocab
            .pieces
            .iter()
            .enumerate()
            .map(|(id, p)| (p.clone(), id as u32))
            .collect();
        Ok(Core {
            vocab: Arc::new(vocab),
            rules: parse_rules(&rules)?,
            ids,
        })
    }

    fn __len__(&self) -> usize {
        self.vocab.len()
    }

    /// Token ids for one text.
    fn encode(&self, py: Python<'_>, text: &str) -> Vec<u32> {
        py.detach(|| {
            let mut out = Vec::with_capacity(text.len() / 3 + 1);
            self.encode_one(text, &mut Work::default(), &mut out);
            out
        })
    }

    /// Token ids for many texts, on all cores.
    fn encode_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Vec<u32>> {
        py.detach(|| {
            pool().install(|| {
                texts
                    .par_iter()
                    .map_init(Work::default, |work, text| {
                        let mut out = Vec::with_capacity(text.len() / 3 + 1);
                        self.encode_one(text, work, &mut out);
                        out
                    })
                    .collect()
            })
        })
    }

    /// The bytes that token ids spell, even when cut inside a character.
    fn decode_bytes<'py>(&self, py: Python<'py>, ids: Vec<u32>) -> PyResult<Bound<'py, PyBytes>> {
        let raw = self.decode_raw(&ids)?;
        Ok(PyBytes::new(py, &raw))
    }

    /// The text that token ids spell; bytes that are not UTF-8 become U+FFFD.
    fn decode(&self, ids: Vec<u32>) -> PyResult<String> {
        Ok(text(self.decode_raw(&ids)?))
    }

    fn decode_batch(&self, py: Python<'_>, batch: Vec<Vec<u32>>) -> PyResult<Vec<String>> {
        py.detach(|| {
            pool().install(|| batch.par_iter().map(|ids| Ok(text(self.decode_raw(ids)?))).collect())
        })
    }

    /// The units of the marker step, as bytes (markers are 0xF5 WORD, 0xF6 SHIFT,
    /// 0xF7 SPACE and 0xFA UPPER).
    fn units<'py>(&self, py: Python<'py>, text: &str) -> Vec<Bound<'py, PyBytes>> {
        let mut work = Work::default();
        let found = units::units(text, &self.rules, &mut work);
        found.iter().map(|u| PyBytes::new(py, u)).collect()
    }

    /// The units in byte-level letters, separated by single spaces: what BPE trains on.
    fn joined(&self, text: &str) -> String {
        let mut work = Work::default();
        joined(units::units(text, &self.rules, &mut work), &byte_letters())
    }

    /// The raw bytes of one entry.
    fn token_bytes<'py>(&self, py: Python<'py>, id: u32) -> PyResult<Bound<'py, PyBytes>> {
        Ok(PyBytes::new(py, &self.raw(&[id])?))
    }

    /// One entry in byte-level letters.
    fn id_to_token(&self, id: u32) -> PyResult<String> {
        let mut out = String::new();
        to_letters(&self.raw(&[id])?, &byte_letters(), &mut out);
        Ok(out)
    }

    /// The id of an entry given in byte-level letters, or None.
    fn token_to_id(&self, token: &str) -> Option<u32> {
        let raw = from_letters(token, &letter_map()).ok()?;
        self.ids.get(&raw).copied()
    }
}

/// Bytes as text, with U+FFFD for each piece that is not UTF-8.
fn text(raw: Vec<u8>) -> String {
    String::from_utf8(raw).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
}

fn joined(units: &Units, letters: &[char; 256]) -> String {
    let mut out = String::with_capacity(units.buf.len() * 2);
    for (k, unit) in units.iter().enumerate() {
        if k > 0 {
            out.push(' ');
        }
        to_letters(unit, letters, &mut out);
    }
    out
}

/// How often each unit occurs in the training text, for the clean-up after BPE.
#[pyclass(module = "markerbpe._core")]
struct Counts {
    rules: Rules,
    counts: FxHashMap<Vec<u8>, u64>,
}

#[pymethods]
impl Counts {
    #[new]
    fn new(rules: Vec<String>) -> PyResult<Self> {
        Ok(Counts {
            rules: parse_rules(&rules)?,
            counts: FxHashMap::default(),
        })
    }

    fn __len__(&self) -> usize {
        self.counts.len()
    }

    /// Count the units of these texts; returns each text's units in
    /// byte-level letters, separated by spaces, for BPE.
    fn add(&mut self, py: Python<'_>, texts: Vec<String>) -> Vec<String> {
        let rules = self.rules;
        let found: Vec<(Vec<String>, FxHashMap<Vec<u8>, u64>)> = py.detach(|| {
            let letters = byte_letters();
            pool().install(|| {
                texts
                    .par_chunks(64)
                    .map(|chunk| {
                        let mut work = Work::default();
                        let mut counts: FxHashMap<Vec<u8>, u64> = FxHashMap::default();
                        let lines = chunk
                            .iter()
                            .map(|text| {
                                let found = units::units(text, &rules, &mut work);
                                for unit in found.iter() {
                                    match counts.get_mut(unit) {
                                        Some(n) => *n += 1,
                                        None => {
                                            counts.insert(unit.to_vec(), 1);
                                        }
                                    }
                                }
                                joined(found, &letters)
                            })
                            .collect();
                        (lines, counts)
                    })
                    .collect()
            })
        });
        let mut lines = Vec::with_capacity(texts.len());
        for (chunk, counts) in found {
            lines.extend(chunk);
            for (unit, n) in counts {
                *self.counts.entry(unit).or_insert(0) += n;
            }
        }
        lines
    }

    /// How often each entry is used when every counted unit is cut as encode()
    /// would cut it with these entries and scores.
    fn usage(&self, py: Python<'_>, pieces: Vec<(String, f64)>) -> PyResult<Vec<u64>> {
        let vocab = vocab_from(pieces)?;
        let units: Vec<(&[u8], u64)> = self.counts.iter().map(|(u, &n)| (u.as_slice(), n)).collect();
        let size = vocab.len();
        Ok(py.detach(|| {
            pool().install(|| {
                units
                    .par_chunks(4096)
                    .map(|chunk| {
                        let mut used = vec![0u64; size];
                        let mut lattice = Lattice::default();
                        let mut ids = Vec::new();
                        for &(unit, n) in chunk {
                            ids.clear();
                            vocab.cut(unit, &mut ids, &mut lattice);
                            for &id in &ids {
                                used[id as usize] += n;
                            }
                        }
                        used
                    })
                    .reduce(
                        || vec![0u64; size],
                        |mut a, b| {
                            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                            a
                        },
                    )
            })
        }))
    }
}

/// The word rules' pieces of a text (for checks against the regex).
#[pyfunction]
#[pyo3(name = "split", signature = (text, han_apart = false))]
fn split_text(text: &str, han_apart: bool) -> Vec<String> {
    let mut ends = Vec::new();
    split::pieces(text, han_apart, &mut ends);
    let mut start = 0;
    ends.iter()
        .map(|&end| {
            let piece = text[start..end].to_string();
            start = end;
            piece
        })
        .collect()
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    m.add_class::<Counts>()?;
    m.add_function(wrap_pyfunction!(split_text, m)?)?;
    Ok(())
}
