//! The marker step: text becomes units, with markers where the text had case
//! and spaces. BPE learns entries inside units, never across them.
//!
//! A word is a run of letters, with at most one other character in front.
//! Each word becomes WORD and its letters, which also stands for the space in
//! front of it; a capitalized word is SHIFT and the word in lowercase. A space
//! after a letter or digit, before a word, or after a letter, before a
//! number, costs nothing; SPACE marks the space that is missing there (CO2).
//! Every other space ends the unit in front of it. With `han_apart`, each
//! Chinese character is first cut out of its piece. Then the rules re-cut the
//! units: digits in groups of three from the right (digits-right), line
//! breaks apart from the punctuation before them (newlines-apart), letters
//! right after a number as SPACE and a word (number-space: 1990s, 3D), and a
//! word in capitals (2 letters or more) as UPPER and the word in lowercase
//! (upper-marker).
//!
//! The markers are bytes that never occur in UTF-8, so no text can collide
//! with them.

use crate::chars::{
    is_alpha, is_alpha_str, is_han, is_number, is_space, is_upper_str, lower, push_upper, upper,
};
use crate::split;

pub const WORD: u8 = 0xF5;
pub const SHIFT: u8 = 0xF6;
pub const SPACE: u8 = 0xF7;
pub const UPPER: u8 = 0xFA;

/// Which rules apply. `digit-table` acts on the vocabulary only, and
/// `han_apart` at the split.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rules {
    pub digits_right: bool,
    pub newlines_apart: bool,
    pub number_space: bool,
    pub upper_marker: bool,
    pub han_apart: bool,
}

impl Rules {
    /// Whether `c` counts as a letter for spaces: a letter, unless it is a
    /// Chinese character under `han_apart`.
    #[inline]
    pub fn letter(&self, c: Option<char>) -> bool {
        matches!(c, Some(c) if is_alpha(c) && !(self.han_apart && is_han(c)))
    }

    fn letters(&self, s: &str) -> bool {
        is_alpha_str(s) && !(self.han_apart && s.chars().any(is_han))
    }
}

#[inline]
fn number(c: Option<char>) -> bool {
    matches!(c, Some(c) if is_number(c))
}

/// Units stored end to end in one buffer.
#[derive(Default, Debug)]
pub struct Units {
    pub buf: Vec<u8>,
    pub ends: Vec<usize>,
}

impl Units {
    pub fn clear(&mut self) {
        self.buf.clear();
        self.ends.clear();
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn get(&self, k: usize) -> &[u8] {
        let start = if k == 0 { 0 } else { self.ends[k - 1] };
        &self.buf[start..self.ends[k]]
    }

    pub fn iter(&self) -> impl Iterator<Item = &[u8]> {
        (0..self.len()).map(move |k| self.get(k))
    }

    fn push(&mut self, unit: &[u8]) {
        self.buf.extend_from_slice(unit);
        self.ends.push(self.buf.len());
    }

    fn push_marker(&mut self, marker: u8) {
        self.push(&[marker]);
    }

    fn push_word(&mut self, letters: &str, tail: &[u8]) {
        self.buf.push(WORD);
        self.buf.extend_from_slice(letters.as_bytes());
        self.buf.extend_from_slice(tail);
        self.ends.push(self.buf.len());
    }

    /// Put a space at the end of the last unit, or begin with one.
    fn end_space(&mut self) {
        match self.ends.last_mut() {
            Some(end) => {
                self.buf.push(b' ');
                *end += 1;
            }
            None => self.push(b" "),
        }
    }

    /// The last character of the last unit; None for a marker or no unit.
    fn last_char(&self) -> Option<char> {
        last_char(self.get(self.len().checked_sub(1)?))
    }
}

/// The last character of a unit, or None if it ends in a marker.
fn last_char(unit: &[u8]) -> Option<char> {
    let &last = unit.last()?;
    if last < 0x80 {
        return Some(last as char);
    }
    if last >= 0xF5 {
        return None;
    }
    let start = (unit.len().saturating_sub(4)..unit.len())
        .rev()
        .find(|&k| unit[k] & 0xC0 != 0x80)?;
    std::str::from_utf8(&unit[start..]).ok()?.chars().next_back()
}

/// A unit as text, or None if it holds a marker.
fn text(unit: &[u8]) -> Option<&str> {
    if unit.iter().any(|&b| b >= 0xF5) {
        return None;
    }
    std::str::from_utf8(unit).ok()
}

/// Buffers reused from one text to the next.
#[derive(Default)]
pub struct Work {
    ends: Vec<usize>,
    a: Units,
    b: Units,
}

/// The units of `text`, with every rule applied.
pub fn units<'w>(text: &str, rules: &Rules, work: &'w mut Work) -> &'w Units {
    let Work { ends, a, b } = work;
    split::pieces(text, rules.han_apart, ends);
    words(text, ends, rules, a);
    if rules.digits_right {
        digits_right(a, b);
        std::mem::swap(a, b);
    }
    if rules.newlines_apart || rules.number_space {
        recut(a, rules, b);
        std::mem::swap(a, b);
    }
    if rules.upper_marker {
        upper_units(a, b);
        std::mem::swap(a, b);
    }
    a
}

/// The front character and the letters of a word piece, or None.
///
/// Contractions stay whole with either apostrophe, so ’s is not a word s.
fn word_parts<'p>(piece: &'p str, rules: &Rules) -> Option<(&'p str, &'p str)> {
    if rules.han_apart && piece.chars().any(is_han) {
        return None;
    }
    if is_alpha_str(piece) {
        return Some(("", piece));
    }
    let first = piece.chars().next()?.len_utf8();
    let letters = &piece[first..];
    if is_alpha_str(letters) && !contraction(piece) {
        return Some((&piece[..first], letters));
    }
    None
}

/// Whether a piece is 's 't 're 've 'm 'll or 'd, in any case, with either apostrophe.
fn contraction(piece: &str) -> bool {
    let rest = match piece.strip_prefix('\'').or_else(|| piece.strip_prefix('\u{2019}')) {
        Some(rest) if rest.len() <= 2 && rest.is_ascii() => rest.to_ascii_lowercase(),
        _ => return false,
    };
    matches!(rest.as_str(), "s" | "t" | "re" | "ve" | "m" | "ll" | "d")
}

/// The lowercase form of a capitalized word: a capital first letter and no other.
fn shifted(letters: &str) -> Option<String> {
    let bytes = letters.as_bytes();
    if letters.is_ascii() {
        let capitalized =
            bytes[0].is_ascii_uppercase() && !bytes[1..].iter().any(u8::is_ascii_uppercase);
        return capitalized.then(|| letters.to_ascii_lowercase());
    }
    let low = lower(letters);
    if low == letters {
        return None;
    }
    let first = low.chars().next()?;
    let mut again = String::with_capacity(letters.len());
    push_upper(first, &mut again);
    again.push_str(&low[first.len_utf8()..]);
    (again == letters).then_some(low)
}

/// Whether letters are a word in capitals that UPPER can stand for.
fn upper_word(letters: &str) -> bool {
    if letters.is_ascii() {
        return letters.len() >= 2 && letters.bytes().all(|b| b.is_ascii_uppercase());
    }
    let count = letters.chars().count();
    if count < 2 || !is_alpha_str(letters) || !is_upper_str(letters) {
        return false;
    }
    let low = lower(letters);
    low.chars().count() == count && is_alpha_str(&low) && upper(&low) == letters
}

/// Pieces to units: words with their markers, everything else as it is.
fn words(text: &str, ends: &[usize], rules: &Rules, out: &mut Units) {
    out.clear();
    let mut spaced = false;
    let mut start = 0;
    for (k, &end) in ends.iter().enumerate() {
        let piece = &text[start..end];
        let after = ends.get(k + 1).map(|&e| &text[end..e]).unwrap_or("");
        start = end;
        let mut before = out.last_char();
        let Some((front, letters)) = word_parts(piece, rules) else {
            if piece == " " && number(after.chars().next()) {
                spaced = true; // decided at the number: implied after a letter, else added to the unit before
                continue;
            }
            if number(piece.chars().next()) && rules.letter(before) {
                if !spaced {
                    out.push_marker(SPACE);
                }
            } else if spaced {
                out.end_space();
            }
            out.push(piece.as_bytes());
            spaced = false;
            continue;
        };
        let mut front = front;
        if !front.is_empty() && front != " " {
            out.push(front.as_bytes());
            before = front.chars().next();
            front = "";
        }
        if front == " " && !(rules.letter(before) || number(before)) {
            out.end_space();
        } else if front.is_empty() && number(before) {
            out.push(letters.as_bytes()); // letters touching a number: no marker
            continue;
        }
        let low = shifted(letters);
        if low.is_some() {
            out.push_marker(SHIFT);
        }
        if front.is_empty() && rules.letter(before) {
            out.push_marker(SPACE);
        }
        out.push_word(low.as_deref().unwrap_or(letters), b"");
    }
}

/// Each run of ASCII digits in groups of three from the right (12345 is 12 345).
///
/// The word rules give a run of digits as units of 1 to 3 digits from the
/// left, next to each other; a space after a unit (from `end_space`) ends the
/// run and stays on its last group.
fn digits_right(found: &Units, out: &mut Units) {
    out.clear();
    let mut run: Vec<u8> = Vec::new();
    let mut open = false;
    for unit in found.iter() {
        let digits = trim_end(unit, b" ");
        if !digits.is_empty() && digits.iter().all(u8::is_ascii_digit) {
            if open && run.last() == Some(&b' ') {
                flush(&mut run, out);
            }
            run.extend_from_slice(unit);
            open = true;
        } else {
            flush(&mut run, out);
            open = false;
            out.push(unit);
        }
    }
    flush(&mut run, out);
}

fn flush(run: &mut Vec<u8>, out: &mut Units) {
    if run.is_empty() {
        return;
    }
    let digits = trim_end(run, b" ").len();
    let first = match digits % 3 {
        0 => 3,
        k => k,
    };
    let mut at = 0;
    let mut size = first;
    while at < digits {
        let end = at + size;
        if end == digits {
            out.push(&run[at..]); // the last group keeps any spaces after it
        } else {
            out.push(&run[at..end]);
        }
        at = end;
        size = 3;
    }
    run.clear();
}

fn trim_end<'u>(unit: &'u [u8], chars: &[u8]) -> &'u [u8] {
    let keep = unit.iter().rposition(|b| !chars.contains(b)).map_or(0, |k| k + 1);
    &unit[..keep]
}

/// Line breaks apart from the text in front of them, and letters right after
/// a number made a word, with SPACE for the missing space (3D, 1990s).
fn recut(found: &Units, rules: &Rules, out: &mut Units) {
    out.clear();
    for unit in found.iter() {
        if rules.newlines_apart && unit.first() != Some(&WORD) {
            let core = trim_end(unit, b"\r\n");
            let visible = text(core).is_some_and(|t| t.chars().any(|c| !is_space(c)));
            if core.len() != unit.len() && visible {
                out.push(core);
                out.push(&unit[core.len()..]);
                continue;
            }
        }
        let letters = trim_end(unit, b" ");
        let after = rules.number_space && number(out.last_char());
        if let Some(word) = text(letters).filter(|w| after && rules.letters(w)) {
            let low = shifted(word);
            if low.is_some() {
                out.push_marker(SHIFT);
            }
            out.push_marker(SPACE);
            out.push_word(low.as_deref().unwrap_or(word), &unit[letters.len()..]);
            continue;
        }
        out.push(unit);
    }
}

/// Each word in capitals as UPPER and the word in lowercase.
fn upper_units(found: &Units, out: &mut Units) {
    out.clear();
    for unit in found.iter() {
        if let Some(letters) = unit.strip_prefix(&[WORD]).and_then(text) {
            if upper_word(letters) {
                out.push_marker(UPPER);
                out.push_word(&lower(letters), b"");
                continue;
            }
        }
        out.push(unit);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENGLISH: Rules = Rules {
        digits_right: true,
        newlines_apart: true,
        number_space: true,
        upper_marker: true,
        han_apart: false,
    };

    fn show(text: &str, rules: Rules) -> Vec<String> {
        let mut work = Work::default();
        units(text, &rules, &mut work)
            .iter()
            .map(|u| {
                let mut out = String::new();
                let mut text = Vec::new();
                for &b in u {
                    let mark = match b {
                        WORD => "^",
                        SHIFT => "↑",
                        SPACE => "∅",
                        UPPER => "⇪",
                        _ => {
                            text.push(b);
                            continue;
                        }
                    };
                    out.push_str(&String::from_utf8_lossy(&text));
                    text.clear();
                    out.push_str(mark);
                }
                out.push_str(&String::from_utf8_lossy(&text));
                out
            })
            .collect()
    }

    #[test]
    fn marks_words_numbers_and_capitals() {
        assert_eq!(
            show("the 1990s, CO2 and 3D", ENGLISH),
            ["^the", "1", "990", "∅", "^s", ", ", "⇪", "^co", "∅", "2", "^and", "3", "↑", "∅", "^d"]
        );
        assert_eq!(show("In 12345 NASA", ENGLISH), ["↑", "^in", "12", "345", "⇪", "^nasa"]);
        assert_eq!(show("x.\nThe", ENGLISH), ["^x", ".", "\n", "↑", "^the"]);
        assert_eq!(show("'Twas", ENGLISH), ["'T", "∅", "^was"]);
        assert_eq!(show("don't", ENGLISH), ["^don", "'t"]);
    }

    #[test]
    fn chinese_characters_are_units_without_markers() {
        let han = Rules { han_apart: true, ..ENGLISH };
        assert_eq!(show("我们用Python写", han), ["我", "们", "用", "↑", "^python", "写"]);
        assert_eq!(show("第3章 x", han), ["第", "3", "章 ", "^x"]);
    }
}
