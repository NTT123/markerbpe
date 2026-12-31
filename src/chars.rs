//! Character facts, read from tables made by `dev/gen_tables.py`.
//!
//! The tokenizer's rules were written against Python's string methods and a
//! word regex. The tables pin both to Unicode 15.0 (Python 3.12) and to the
//! regex as Hugging Face tokenizers runs it, so every platform and every
//! Python version gives the same tokens.

use crate::tables::{
    ALPHA, BLOCKS, BLOCK_INDEX, BLOCK_SHIFT, HAN, LOWER, LOWER_MAP, NUMERIC, PY_SPACE,
    SIGMA_CASED, SIGMA_SKIP, TITLE, UPPER, UPPER_MAP,
};

#[inline]
pub fn flags(c: char) -> u16 {
    let cp = c as u32;
    let block = BLOCK_INDEX[(cp >> BLOCK_SHIFT) as usize] as usize;
    BLOCKS[block][(cp & ((1 << BLOCK_SHIFT) - 1)) as usize]
}

#[inline]
pub fn has(c: char, flag: u16) -> bool {
    flags(c) & flag != 0
}

/// Python's `str.isalpha()` for one character.
#[inline]
pub fn is_alpha(c: char) -> bool {
    has(c, ALPHA)
}

/// A character that starts a number: numeric, and not a letter.
#[inline]
pub fn is_number(c: char) -> bool {
    flags(c) & (NUMERIC | ALPHA) == NUMERIC
}

/// A Chinese character: a letter of the Han script.
#[inline]
pub fn is_han(c: char) -> bool {
    has(c, HAN)
}

/// Python's `str.isspace()` for one character.
#[inline]
pub fn is_space(c: char) -> bool {
    has(c, PY_SPACE)
}

/// Python's `str.isalpha()`: not empty, and every character a letter.
pub fn is_alpha_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_alpha)
}

/// Python's `str.isupper()`: no lowercase or title-case letter, and at least one capital.
pub fn is_upper_str(s: &str) -> bool {
    let mut cased = false;
    for c in s.chars() {
        let f = flags(c);
        if f & (LOWER | TITLE) != 0 {
            return false;
        }
        cased |= f & UPPER != 0;
    }
    cased
}

fn mapped(table: &'static [(char, &'static str)], c: char) -> Option<&'static str> {
    table
        .binary_search_by_key(&c, |&(k, _)| k)
        .ok()
        .map(|i| table[i].1)
}

/// Push Python's full uppercase of one character.
pub fn push_upper(c: char, out: &mut String) {
    if c.is_ascii() {
        out.push(c.to_ascii_uppercase());
    } else {
        match mapped(&UPPER_MAP, c) {
            Some(m) => out.push_str(m),
            None => out.push(c),
        }
    }
}

/// Python's `str.upper()`.
pub fn upper(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_uppercase();
    }
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        push_upper(c, &mut out);
    }
    out
}

/// Python's `str.lower()`, including its final sigma.
pub fn lower(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in chars.iter().enumerate() {
        if c == '\u{3a3}' {
            out.push(if final_sigma(&chars, i) { '\u{3c2}' } else { '\u{3c3}' });
        } else if c.is_ascii() {
            out.push(c.to_ascii_lowercase());
        } else {
            match mapped(&LOWER_MAP, c) {
                Some(m) => out.push_str(m),
                None => out.push(c),
            }
        }
    }
    out
}

/// Whether the capital sigma at `i` is written as a final sigma, as CPython decides.
fn final_sigma(chars: &[char], i: usize) -> bool {
    let left = chars[..i].iter().rev().find(|&&c| !has(c, SIGMA_SKIP));
    if !matches!(left, Some(&c) if has(c, SIGMA_CASED)) {
        return false;
    }
    match chars[i + 1..].iter().find(|&&c| !has(c, SIGMA_SKIP)) {
        None => true,
        Some(&c) => !has(c, SIGMA_CASED),
    }
}
