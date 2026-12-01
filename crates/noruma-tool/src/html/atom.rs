//! Port of `golang.org/x/net/html/atom` (`atom.go`): integer codes for the known tag and
//! attribute names. The generated tables are in `atom/table.rs`.

mod table;

pub(super) use self::table::*;

/// Go `atom.Atom`: an integer code for a string; the zero value maps to `""`. The high bits are
/// the name's offset in the atom text and the low 8 bits its length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Atom(u32);

impl Atom {
    /// Go `Atom.String`: the atom's name, or `""` for zero and out-of-table values.
    #[must_use]
    pub fn string(self) -> &'static [u8] {
        let start = (self.0 >> 8) as usize;
        let n = (self.0 & 0xff) as usize;
        if start + n > ATOM_TEXT.len() {
            return b"";
        }
        &ATOM_TEXT[start..start + n]
    }

    /// Go's `a == 0`: `data` is not a known name.
    pub(super) fn is_zero(self) -> bool {
        self.0 == 0
    }
}

/// Go `fnv`: the FNV hash of `s` with starting value `h`.
fn fnv(mut h: u32, s: &[u8]) -> u32 {
    for &c in s {
        h ^= u32::from(c);
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/// Go `match`: whether `s` begins with `t` (callers pass equal lengths).
fn r#match(s: &[u8], t: &[u8]) -> bool {
    s.get(..t.len()) == Some(t)
}

/// Go `Lookup`: the atom whose name is `s` (case-sensitive), or zero.
pub(super) fn lookup(s: &[u8]) -> Atom {
    if s.is_empty() || s.len() > MAX_ATOM_LEN {
        return Atom(0);
    }
    let h = fnv(HASH0, s);
    let mask = HASH_TABLE.len() as u32 - 1;
    let a = HASH_TABLE[(h & mask) as usize];
    if (a.0 & 0xff) as usize == s.len() && r#match(a.string(), s) {
        return a;
    }
    let a = HASH_TABLE[((h >> 16) & mask) as usize];
    if (a.0 & 0xff) as usize == s.len() && r#match(a.string(), s) {
        return a;
    }
    Atom(0)
}
