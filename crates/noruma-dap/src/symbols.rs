//! IDA symbol maps (`noruma-symbols/1`): parsing, `ida:` references, and runtime annotation.

use std::collections::{BTreeMap, HashMap};

use serde::Deserialize;
use serde::de::{self, Deserializer};
use serde_json::Value;

use crate::error::{DapError, Result};

pub const FORMAT: &str = "noruma-symbols/1";

/// One function from the IDB, `[start, end)` in static (IDB) addresses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Func {
    pub start: u64,
    pub end: u64,
    pub name: String,
}

/// Symbols exported from one IDB.
#[derive(Clone, Debug)]
pub struct SymbolMap {
    pub module: String,
    pub imagebase: u64,
    /// Sorted by `start`.
    pub functions: Vec<Func>,
    /// Function and data names to static addresses.
    pub by_name: HashMap<String, u64>,
    /// Number of `names` entries (data and labels outside functions).
    pub name_count: usize,
    /// Runtime base set by the user, bypassing module lookup.
    pub base_override: Option<u64>,
}

/// Loaded maps keyed by lowercase module name.
#[derive(Clone, Debug, Default)]
pub struct SymbolStore {
    pub maps: BTreeMap<String, SymbolMap>,
}

/// A parsed `ida:` reference in static terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticRef {
    /// Lowercase key into [`SymbolStore::maps`].
    pub module: String,
    pub address: u64,
}

fn de_addr<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<u64, D::Error> {
    let v = Value::deserialize(d)?;
    match &v {
        Value::Number(n) => n
            .as_u64()
            .ok_or_else(|| de::Error::custom(format!("bad address {n}"))),
        Value::String(s) => {
            parse_num(s).ok_or_else(|| de::Error::custom(format!("bad address '{s}'")))
        }
        _ => Err(de::Error::custom(format!("bad address {v}"))),
    }
}

#[derive(Deserialize)]
struct FuncIn {
    #[serde(deserialize_with = "de_addr")]
    start: u64,
    #[serde(deserialize_with = "de_addr")]
    end: u64,
    name: String,
}

#[derive(Deserialize)]
struct NameIn {
    #[serde(deserialize_with = "de_addr")]
    ea: u64,
    name: String,
}

#[derive(Deserialize)]
struct MapIn {
    #[serde(default)]
    module: String,
    #[serde(deserialize_with = "de_addr")]
    imagebase: u64,
    #[serde(default)]
    functions: Vec<FuncIn>,
    #[serde(default)]
    names: Vec<NameIn>,
}

/// Parses `0x` hex or decimal.
pub fn parse_num(s: &str) -> Option<u64> {
    let s = s.trim();
    match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => s.parse().ok(),
    }
}

/// `+0x10` / `-0x10`.
pub fn fmt_slide(slide: i128) -> String {
    if slide < 0 {
        format!("-0x{:x}", -slide)
    } else {
        format!("+0x{slide:x}")
    }
}

impl SymbolMap {
    /// Parses a map document; `module` overrides the map's own module name.
    pub fn parse(text: &str, module: Option<&str>) -> Result<SymbolMap> {
        let v: Value = serde_json::from_str(text).map_err(|e| DapError::Symbol(e.to_string()))?;
        let format = v.get("format").and_then(Value::as_str).unwrap_or("");
        if format != FORMAT {
            return Err(DapError::Symbol(format!(
                "unsupported symbol map format '{format}' (expected {FORMAT})"
            )));
        }
        let m: MapIn = serde_json::from_value(v).map_err(|e| DapError::Symbol(e.to_string()))?;
        let module = module
            .filter(|s| !s.is_empty())
            .map_or(m.module, str::to_owned);
        if module.is_empty() {
            return Err(DapError::Symbol(
                "symbol map has no module; pass module".into(),
            ));
        }
        let mut functions: Vec<Func> = m
            .functions
            .into_iter()
            .map(|f| Func {
                start: f.start,
                end: f.end,
                name: f.name,
            })
            .collect();
        functions.sort_by_key(|f| f.start);
        let name_count = m.names.len();
        let mut by_name = HashMap::new();
        for n in m.names {
            by_name.insert(n.name, n.ea);
        }
        for f in &functions {
            by_name.insert(f.name.clone(), f.start);
        }
        Ok(SymbolMap {
            module,
            imagebase: m.imagebase,
            functions,
            by_name,
            name_count,
            base_override: None,
        })
    }

    /// `[first start, max end)` of the functions.
    fn contains(&self, addr: u64) -> bool {
        let lo = self.functions.first().map(|f| f.start);
        let hi = self.functions.iter().map(|f| f.end).max();
        matches!((lo, hi), (Some(lo), Some(hi)) if lo <= addr && addr < hi)
    }

    /// The function containing static `addr`, with the offset into it.
    pub fn function_at(&self, addr: u64) -> Option<(&Func, u64)> {
        let i = self.functions.partition_point(|f| f.start <= addr);
        let f = self.functions.get(i.checked_sub(1)?)?;
        (addr < f.end).then(|| (f, addr - f.start))
    }

    fn slide(&self, slides: &HashMap<String, i128>) -> Option<i128> {
        match self.base_override {
            Some(b) => Some(i128::from(b) - i128::from(self.imagebase)),
            None => slides.get(&self.module.to_lowercase()).copied(),
        }
    }
}

/// An annotation for a runtime address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Located {
    /// `ida:<name>[+0x<off>]`.
    pub label: String,
    pub static_addr: u64,
}

impl SymbolStore {
    /// Inserts `map`, replacing one for the same module; returns its key.
    pub fn insert(&mut self, map: SymbolMap) -> String {
        let key = map.module.to_lowercase();
        self.maps.insert(key.clone(), map);
        key
    }

    /// Parses `ida:[<module>!]<target>[+<off>]`; `Ok(None)` for text without the prefix.
    pub fn parse_ref(&self, text: &str) -> Result<Option<StaticRef>> {
        let Some(rest) = text.trim().strip_prefix("ida:") else {
            return Ok(None);
        };
        if self.maps.is_empty() {
            return Err(DapError::Symbol(
                "no IDA symbol map loaded; run load_symbols first".into(),
            ));
        }
        let (module, rest) = match rest.split_once('!') {
            Some((m, r)) => (Some(m.to_lowercase()), r),
            None => (None, rest),
        };
        let (target, off) = match rest.rsplit_once('+') {
            Some((t, o)) if !t.is_empty() && parse_num(o).is_some() => {
                (t, parse_num(o).unwrap_or(0))
            }
            _ => (rest, 0),
        };
        let target = target.trim();
        if let Some(m) = &module
            && !self.maps.contains_key(m)
        {
            return Err(DapError::Symbol(format!(
                "no symbol map loaded for module '{m}'"
            )));
        }
        let (module, base) = if target.starts_with("0x") || target.starts_with("0X") {
            let addr = parse_num(target)
                .ok_or_else(|| DapError::Symbol(format!("bad address '{target}'")))?;
            match module {
                Some(m) => (m, addr),
                None => {
                    let m = self
                        .maps
                        .iter()
                        .find(|(_, map)| map.contains(addr))
                        .map(|(k, _)| k.clone())
                        .ok_or_else(|| {
                            DapError::Symbol(format!(
                                "static address 0x{addr:x} is outside every loaded symbol map; qualify as ida:<module>!0x{addr:x}"
                            ))
                        })?;
                    (m, addr)
                }
            }
        } else {
            match module {
                Some(m) => {
                    let addr = self.maps[&m].by_name.get(target).copied().ok_or_else(|| {
                        DapError::Symbol(format!("unknown IDA name '{target}' in module '{m}'"))
                    })?;
                    (m, addr)
                }
                None => {
                    let hits: Vec<(&String, u64)> = self
                        .maps
                        .iter()
                        .filter_map(|(k, map)| map.by_name.get(target).map(|a| (k, *a)))
                        .collect();
                    match hits.as_slice() {
                        [] => return Err(DapError::Symbol(format!("unknown IDA name '{target}'"))),
                        [(k, a)] => ((*k).clone(), *a),
                        _ => {
                            let mods: Vec<&str> = hits
                                .iter()
                                .map(|(k, _)| self.maps[*k].module.as_str())
                                .collect();
                            return Err(DapError::Symbol(format!(
                                "ambiguous name '{target}' in modules {}; qualify as ida:<module>!{target}",
                                mods.join(", ")
                            )));
                        }
                    }
                }
            }
        };
        let address = base
            .checked_add(off)
            .ok_or_else(|| DapError::Symbol("address overflow".into()))?;
        Ok(Some(StaticRef { module, address }))
    }

    /// Annotates runtime `addr` using known slides only (never asks the adapter).
    pub fn locate(&self, slides: &HashMap<String, i128>, addr: u64) -> Option<Located> {
        self.maps.values().find_map(|map| {
            let st = u64::try_from(i128::from(addr) - map.slide(slides)?).ok()?;
            let (f, off) = map.function_at(st)?;
            let label = if off == 0 {
                format!("ida:{}", f.name)
            } else {
                format!("ida:{}+0x{off:x}", f.name)
            };
            Some(Located {
                label,
                static_addr: st,
            })
        })
    }

    /// The map whose range holds runtime `addr` under known slides: `(key, static, slide)`.
    pub fn to_static(
        &self,
        slides: &HashMap<String, i128>,
        addr: u64,
    ) -> Option<(String, u64, i128)> {
        self.maps.iter().find_map(|(k, map)| {
            let slide = map.slide(slides)?;
            let st = u64::try_from(i128::from(addr) - slide).ok()?;
            map.contains(st).then(|| (k.clone(), st, slide))
        })
    }
}

/// `ida:<name>[+0x<off>] (static 0x..)` for runtime `addr`.
pub fn describe_runtime(
    store: &SymbolStore,
    slides: &HashMap<String, i128>,
    addr: u64,
) -> Option<String> {
    store
        .locate(slides, addr)
        .map(|l| format!("{} (static 0x{:x})", l.label, l.static_addr))
}

/// Runtime address of `st` under `slide`, as `0x..`. Fails if the result falls outside `u64`.
pub fn runtime_of(st: u64, slide: i128) -> Result<String> {
    let raw = i128::from(st) + slide;
    let addr = u64::try_from(raw).map_err(|_| {
        DapError::Symbol(format!(
            "runtime address out of 64-bit range (static 0x{st:x} with slide {})",
            fmt_slide(slide)
        ))
    })?;
    Ok(format!("0x{addr:x}"))
}

/// First `0x..` hex number in `s`.
pub fn first_hex(s: &str) -> Option<u64> {
    let i = s.find("0x").or_else(|| s.find("0X"))?;
    let digits: String = s[i + 2..]
        .chars()
        .take_while(char::is_ascii_hexdigit)
        .collect();
    u64::from_str_radix(&digits, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAP: &str = r#"{"format":"noruma-symbols/1","module":"target","imagebase":"0x100000000",
        "functions":[{"start":"0x100003f40","end":"0x100003f80","name":"_target_fn"},
                     {"start":4294983552,"end":4294983568,"name":"_main"}],
        "names":[{"ea":"0x100008000","name":"g_config"}]}"#;

    fn store() -> SymbolStore {
        let mut s = SymbolStore::default();
        s.insert(SymbolMap::parse(MAP, None).expect("valid map"));
        s
    }

    #[test]
    fn parses_hex_and_integer_addresses() {
        let m = SymbolMap::parse(MAP, None).expect("valid map");
        assert_eq!(m.imagebase, 0x1_0000_0000);
        assert_eq!(m.functions[0].start, 0x1_0000_3f40);
        assert_eq!(m.functions[1].start, 4294983552);
        assert_eq!(m.by_name["g_config"], 0x1_0000_8000);
        let err = SymbolMap::parse(r#"{"format":"x/2","imagebase":0}"#, None).unwrap_err();
        assert_eq!(
            err.to_string(),
            "unsupported symbol map format 'x/2' (expected noruma-symbols/1)"
        );
    }

    #[test]
    fn resolves_names_with_offsets_and_slides() {
        let s = store();
        let r = s
            .parse_ref("ida:_target_fn+0x10")
            .expect("parse")
            .expect("ida ref");
        assert_eq!(
            r,
            StaticRef {
                module: "target".into(),
                address: 0x1_0000_3f50
            }
        );
        assert_eq!(runtime_of(r.address, 0x400_0000).unwrap(), "0x104003f50");
        assert!(runtime_of(0x10, -0x20).is_err());
        assert!(runtime_of(u64::MAX, 1).is_err());
        assert_eq!(s.parse_ref("0x10").expect("plain"), None);
        assert_eq!(
            s.parse_ref("ida:target!g_config+16")
                .expect("parse")
                .expect("ref")
                .address,
            0x1_0000_8010
        );
        assert_eq!(
            s.parse_ref("ida:nope").unwrap_err().to_string(),
            "unknown IDA name 'nope'"
        );
        assert!(
            SymbolStore::default()
                .parse_ref("ida:x")
                .unwrap_err()
                .to_string()
                .contains("run load_symbols first")
        );
    }

    #[test]
    fn ambiguous_names_need_a_module() {
        let mut s = store();
        s.insert(
            SymbolMap::parse(&MAP.replace("\"target\"", "\"libother\""), None).expect("valid map"),
        );
        assert_eq!(
            s.parse_ref("ida:_target_fn").unwrap_err().to_string(),
            "ambiguous name '_target_fn' in modules libother, target; qualify as ida:<module>!_target_fn"
        );
        assert!(s.parse_ref("ida:libother!_target_fn").is_ok());
    }

    #[test]
    fn describes_runtime_addresses_for_both_slide_signs() {
        let s = store();
        let slides = HashMap::from([("target".to_owned(), 0x400_0000i128)]);
        assert_eq!(
            describe_runtime(&s, &slides, 0x1_0400_3f50).as_deref(),
            Some("ida:_target_fn+0x10 (static 0x100003f50)")
        );
        assert_eq!(describe_runtime(&s, &HashMap::new(), 0x1_0400_3f50), None);
        let neg = HashMap::from([("target".to_owned(), -0x1000_0000i128)]);
        assert_eq!(
            describe_runtime(&s, &neg, 0xf000_3f40).as_deref(),
            Some("ida:_target_fn (static 0x100003f40)")
        );
        assert_eq!(fmt_slide(-0x1000_0000), "-0x10000000");
        assert_eq!(first_hex("[0x104000000-0x104008000)"), Some(0x1_0400_0000));
    }
}
