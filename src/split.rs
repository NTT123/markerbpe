//! The word rules: the regex of OLMo 3's pre-tokenizer (cl100k_base's original
//! pattern), run by hand.
//!
//! ```text
//! (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}
//! | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//! ```
//!
//! At each position the first alternative that matches wins, as in a
//! backtracking regex engine. Every character is matched by some alternative,
//! so the pieces cover the text.

use crate::chars::{flags, has, is_han};
use crate::tables::{
    CONTRACTION_E, CONTRACTION_L, CONTRACTION_ONE, CONTRACTION_RE_FIRST, RE_L, RE_N, RE_S,
};

/// The ends of the text's pieces, in bytes. With `han_apart`, each Chinese
/// character is cut out of its piece (see [`han_cut`]).
pub fn pieces(text: &str, han_apart: bool, ends: &mut Vec<usize>) {
    ends.clear();
    let mut start = 0;
    while start < text.len() {
        let end = piece_end(text, start);
        if han_apart && has_han(&text[start..end]) {
            han_cut(text, start, end, ends);
        } else {
            ends.push(end);
        }
        start = end;
    }
}

#[inline]
fn char_at(s: &str, i: usize) -> Option<char> {
    s[i..].chars().next()
}

/// The end of the run of characters from `i` that `keep` accepts, at most `most` of them.
#[inline]
fn run(s: &str, i: usize, most: usize, keep: impl Fn(char) -> bool) -> usize {
    let mut end = i;
    for c in s[i..].chars().take(most) {
        if !keep(c) {
            break;
        }
        end += c.len_utf8();
    }
    end
}

fn piece_end(s: &str, i: usize) -> usize {
    let c = char_at(s, i).expect("a character at a piece start");
    let next = i + c.len_utf8();
    // 's 't 're 've 'm 'll 'd, in any case.
    if c == '\'' {
        if let Some(end) = contraction(s, next) {
            return end;
        }
    }
    // Letters, maybe with one character in front that is not a line break,
    // letter or number.
    let f = flags(c);
    if f & RE_L != 0 {
        return run(s, i, usize::MAX, |c| has(c, RE_L));
    }
    if c != '\r' && c != '\n' && f & RE_N == 0 && char_at(s, next).is_some_and(|d| has(d, RE_L)) {
        return run(s, next, usize::MAX, |c| has(c, RE_L));
    }
    // One to three numbers.
    if f & RE_N != 0 {
        return run(s, i, 3, |c| has(c, RE_N));
    }
    // Other characters, maybe after one space, then any line breaks.
    let other = |c: char| flags(c) & (RE_L | RE_N | RE_S) == 0;
    let first = if c == ' ' { next } else { i };
    if char_at(s, first).is_some_and(other) {
        let end = run(s, first, usize::MAX, other);
        return run(s, end, usize::MAX, |c| c == '\r' || c == '\n');
    }
    // Whitespace from here on.
    let end = run(s, i, usize::MAX, |c| has(c, RE_S));
    // Whitespace up to its last line break.
    if let Some(at) = s.as_bytes()[i..end]
        .iter()
        .rposition(|&b| b == b'\r' || b == b'\n')
    {
        return i + at + 1;
    }
    // Whitespace not followed by anything else: all of it at the end of the
    // text, else all but its last character, if that leaves one.
    if end == s.len() {
        return end;
    }
    let last = s[..end].char_indices().next_back().map_or(i, |(at, _)| at);
    if last > i {
        last
    } else {
        end
    }
}

/// The end of a contraction whose letters start at `j`, after an apostrophe.
fn contraction(s: &str, j: usize) -> Option<usize> {
    let x = char_at(s, j)?;
    let after = j + x.len_utf8();
    if CONTRACTION_ONE.contains(&x) {
        return Some(after);
    }
    let y = char_at(s, after)?;
    let two = (CONTRACTION_RE_FIRST.contains(&x) && CONTRACTION_E.contains(&y))
        || (CONTRACTION_L.contains(&x) && CONTRACTION_L.contains(&y));
    two.then(|| after + y.len_utf8())
}

fn has_han(piece: &str) -> bool {
    !piece.is_ascii() && piece.chars().any(is_han)
}

/// Cut a piece with Chinese characters so that each is a piece of its own.
///
/// Such a piece is letters with maybe one other character in front. Letters
/// that are not Chinese stay together, with the character in front if they
/// come first. A Chinese character that comes first keeps a space in front
/// of it; any other character in front becomes a piece of its own.
fn han_cut(s: &str, start: usize, end: usize, ends: &mut Vec<usize>) {
    let first = char_at(s, start).expect("a character");
    let mut at = start;
    if !has(first, RE_L) {
        at += first.len_utf8();
        let leads_han = char_at(s, at).is_some_and(is_han);
        if leads_han && first != ' ' {
            ends.push(at);
        }
    }
    // `at` is where the letters start; a front character is still attached
    // until the first cut after it.
    let mut in_run = false;
    for (k, c) in s[at..end].char_indices() {
        let pos = at + k;
        if is_han(c) {
            if in_run {
                ends.push(pos);
            }
            ends.push(pos + c.len_utf8());
            in_run = false;
        } else {
            in_run = true;
        }
    }
    if in_run {
        ends.push(end);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(text: &str, han: bool) -> Vec<&str> {
        let mut ends = Vec::new();
        pieces(text, han, &mut ends);
        let mut start = 0;
        ends.iter()
            .map(|&e| {
                let p = &text[start..e];
                start = e;
                p
            })
            .collect()
    }

    #[test]
    fn splits_like_the_regex() {
        assert_eq!(split("Hello, world!", false), ["Hello", ",", " world", "!"]);
        assert_eq!(split("  the", false), [" ", " the"]);
        assert_eq!(split("in 2020", false), ["in", " ", "202", "0"]);
        assert_eq!(split("'salt don't", false), ["'s", "alt", " don", "'t"]);
        assert_eq!(split("x.\n\n  y", false), ["x", ".\n\n", " ", " y"]);
        assert_eq!(split("a\n\n  ", false), ["a", "\n\n", "  "]);
        assert_eq!(split("((the", false), ["((", "the"]);
    }

    #[test]
    fn cuts_chinese_characters_apart() {
        assert_eq!(split("我们用Python写", true), ["我", "们", "用", "Python", "写"]);
        assert_eq!(split("x 我们", true), ["x", " 我", "们"]);
        assert_eq!(split("(我们", true), ["(", "我", "们"]);
        assert_eq!(split(" Python是", true), [" Python", "是"]);
        assert_eq!(split("我们用Python写", false), ["我们用Python写"]);
    }
}
