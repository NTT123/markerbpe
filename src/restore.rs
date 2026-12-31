//! Decoding: token bytes with markers back to text.

use crate::chars::{is_number, push_upper};
use crate::units::{Rules, SHIFT, SPACE, UPPER, WORD};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sym {
    Char(char),
    Byte(u8),
}

impl Rules {
    #[inline]
    fn letter_sym(&self, s: Option<Sym>) -> bool {
        matches!(s, Some(Sym::Char(c)) if self.letter(Some(c)))
    }
}

#[inline]
fn number_sym(s: Option<Sym>) -> bool {
    matches!(s, Some(Sym::Char(c)) if is_number(c))
}

/// The symbol at `raw[i..]`: a character, or a byte that does not start one.
#[inline]
fn next_symbol(raw: &[u8], i: usize) -> (Sym, usize) {
    let b = raw[i];
    if b < 0x80 {
        return (Sym::Char(b as char), 1);
    }
    let width = match b {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return (Sym::Byte(b), 1),
    };
    match raw.get(i..i + width).map(std::str::from_utf8) {
        Some(Ok(s)) => (Sym::Char(s.chars().next().unwrap()), width),
        _ => (Sym::Byte(b), 1),
    }
}

fn write(s: Sym, out: &mut Vec<u8>) {
    match s {
        Sym::Char(c) => {
            let mut buf = [0u8; 4];
            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
        Sym::Byte(b) => out.push(b),
    }
}

/// The bytes that the token bytes `raw` spell.
///
/// One pass over the joined bytes, read as UTF-8; a byte that is not part of
/// a character (a marker, or part of a character whose other bytes are
/// missing, as when the ids stop inside a character) stays a byte of its own.
/// UPPER right before WORD is dropped and puts the letters right after that
/// WORD in capitals. Each WORD brings back the space before its word when the
/// character in front is a letter or a digit; SPACE before the WORD flips
/// this (the encoder writes SPACE only after a letter or digit). The text
/// between markers is a part: SHIFT before its WORD capitalizes the part's
/// first character, and a letter followed by a number inside a part gets its
/// space back, since the encoder writes SPACE when there was none.
pub fn restore(raw: &[u8], rules: &Rules) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len() + raw.len() / 4);
    let mut last: Option<Sym> = None; // the last character written, as WORD sees it
    let (mut shift, mut space) = (false, false);
    let mut pending: Option<bool> = None; // set by WORD: capitalize the next part?
    let mut upper_next = false; // UPPER came right before this WORD
    let mut upper_run = false; // the letters being read go back to capitals
    let mut in_part = false;
    let mut first = false; // the next symbol starts a part after SHIFT: capitalize it
    let mut prev: Option<Sym> = None;
    let mut expanded = String::new();
    let mut i = 0;
    while i < raw.len() {
        let b = raw[i];
        if b == UPPER && raw.get(i + 1) == Some(&WORD) {
            upper_next = true;
            i += 1;
            continue;
        }
        if matches!(b, WORD | SHIFT | SPACE) {
            if in_part {
                last = prev;
                in_part = false;
            }
            upper_run = false;
            match b {
                SHIFT => shift = true,
                SPACE => space = true,
                _ => {
                    if (rules.letter_sym(last) || number_sym(last)) != space {
                        out.push(b' ');
                        last = Some(Sym::Char(' '));
                    }
                    pending = Some(shift);
                    shift = false;
                    space = false;
                    upper_run = upper_next;
                    upper_next = false;
                }
            }
            i += 1;
            continue;
        }
        let (sym, width) = next_symbol(raw, i);
        if !in_part {
            in_part = true;
            first = pending.take() == Some(true);
            space = false;
            prev = None;
        }
        let plain = match sym {
            Sym::Char(c) if upper_run && rules.letter(Some(c)) => false,
            _ => {
                upper_run = false;
                !first
            }
        };
        if plain {
            // The symbol as it is: copy its bytes.
            if rules.letter_sym(prev) && number_sym(Some(sym)) {
                out.push(b' ');
            }
            out.extend_from_slice(&raw[i..i + width]);
            prev = Some(sym);
        } else {
            expanded.clear();
            match sym {
                Sym::Char(c) if upper_run && rules.letter(Some(c)) => push_upper(c, &mut expanded),
                Sym::Char(c) => expanded.push(c),
                Sym::Byte(_) => {}
            }
            let mut chars: Vec<Sym> = expanded.chars().map(Sym::Char).collect();
            if let Sym::Byte(_) = sym {
                chars.push(sym);
            }
            if first {
                first = false;
                if let Some(&Sym::Char(c)) = chars.first() {
                    expanded.clear();
                    push_upper(c, &mut expanded);
                    chars.splice(0..1, expanded.chars().map(Sym::Char));
                }
            }
            for s in chars {
                if rules.letter_sym(prev) && number_sym(Some(s)) {
                    out.push(b' ');
                }
                write(s, &mut out);
                prev = Some(s);
            }
        }
        i += width;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chars::upper;

    /// A slower decoder in passes over symbols: the reference for restore().
    fn reference(raw: &[u8], rules: &Rules) -> Vec<u8> {
        fn symbols(raw: &[u8]) -> Vec<Sym> {
            let mut out = Vec::with_capacity(raw.len());
            for chunk in raw.utf8_chunks() {
                out.extend(chunk.valid().chars().map(Sym::Char));
                out.extend(chunk.invalid().iter().map(|&b| Sym::Byte(b)));
            }
            out
        }
        fn upper_back(syms: Vec<Sym>, rules: &Rules) -> Vec<Sym> {
            let mut out = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if syms[i] == Sym::Byte(UPPER) && syms.get(i + 1) == Some(&Sym::Byte(WORD)) {
                    out.push(Sym::Byte(WORD));
                    let mut end = i + 2;
                    let mut word = String::new();
                    while let Some(&Sym::Char(c)) = syms.get(end) {
                        if !rules.letter(Some(c)) {
                            break;
                        }
                        word.push(c);
                        end += 1;
                    }
                    out.extend(upper(&word).chars().map(Sym::Char));
                    i = end;
                } else {
                    out.push(syms[i]);
                    i += 1;
                }
            }
            out
        }
        let syms = upper_back(symbols(raw), rules);
        let mut out = Vec::new();
        let mut last: Option<Sym> = None;
        let (mut shift, mut space) = (false, false);
        let mut pending: Option<bool> = None;
        let mut i = 0;
        while i < syms.len() {
            match syms[i] {
                Sym::Byte(SHIFT) => shift = true,
                Sym::Byte(SPACE) => space = true,
                Sym::Byte(WORD) => {
                    if (rules.letter_sym(last) || number_sym(last)) != space {
                        out.push(b' ');
                        last = Some(Sym::Char(' '));
                    }
                    pending = Some(shift);
                    shift = false;
                    space = false;
                }
                _ => {
                    let end = syms[i..]
                        .iter()
                        .position(|s| matches!(s, Sym::Byte(WORD | SHIFT | SPACE)))
                        .map_or(syms.len(), |k| i + k);
                    let mut part: Vec<Sym> = syms[i..end].to_vec();
                    if pending.take() == Some(true) {
                        if let Sym::Char(c) = part[0] {
                            let mut capital = String::new();
                            push_upper(c, &mut capital);
                            part.splice(0..1, capital.chars().map(Sym::Char));
                        }
                    }
                    space = false;
                    let mut prev: Option<Sym> = None;
                    for &s in &part {
                        if rules.letter_sym(prev) && number_sym(Some(s)) {
                            out.push(b' ');
                        }
                        write(s, &mut out);
                        prev = Some(s);
                    }
                    last = prev;
                    i = end;
                    continue;
                }
            }
            i += 1;
        }
        out
    }

    #[test]
    fn matches_the_reference_on_random_bytes() {
        let pieces: Vec<&[u8]> = vec![
            &[WORD], &[SHIFT], &[SPACE], &[UPPER], &[0xF8], &[0xFF], b"a", b"Z", b"ab", b"1", b"23",
            b" ", b"\n", b",", b"'", "ß".as_bytes(), "ŉ".as_bytes(), "ǆ".as_bytes(), "σ".as_bytes(),
            "İ".as_bytes(), "中".as_bytes(), "²".as_bytes(), "٣".as_bytes(), "😀".as_bytes(),
            &[0xE4], &[0xB8], &[0xAD], &[0xF0, 0x9F], &[0x80], "é".as_bytes(), "ﬁ".as_bytes(),
        ];
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for han_apart in [false, true] {
            let rules = Rules { han_apart, ..Rules::default() };
            for _ in 0..200_000 {
                let mut raw = Vec::new();
                for _ in 0..next(14) {
                    raw.extend_from_slice(pieces[next(pieces.len())]);
                }
                assert_eq!(restore(&raw, &rules), reference(&raw, &rules), "{raw:?}");
            }
        }
    }
}
