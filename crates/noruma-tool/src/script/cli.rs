//! The command line of a tool, made from its input schema: arguments to JSON, and the usage text.
//!
//! The rules follow the tool commands of oh-my-pi (`packages/coding-agent/src/exec/tool-cli.ts`).

use std::borrow::Cow;
use std::fmt::Write as _;

use noruma_toolcmd::Arg;
use serde_json::{Map, Value};

use crate::schema::Schema;
use crate::tool::split_details;

/// Longest description of a parameter in the help.
const DESCRIPTION: usize = 140;
/// Longest line of parameters after a wrong call.
const SYNOPSIS: usize = 900;

/// What a command line asks for.
#[derive(Debug, PartialEq)]
pub(crate) enum Parsed {
    /// Of the whole tool, or only what it says about one word.
    Help(Option<String>),
    Call(Map<String, Value>),
    /// The argument with this number is what a `-j` names, and nobody has read it yet.
    Reads(usize),
}

/// What a parameter takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Text,
    Integer,
    Number,
    Flag,
    Object,
    /// JSON, or text where it is none.
    Any,
}

impl Kind {
    fn of(schema: &Schema) -> Self {
        let mut types = types(schema);
        match (types.next(), types.next()) {
            (Some("string"), None) => Self::Text,
            (Some("integer"), None) => Self::Integer,
            (Some("number"), None) => Self::Number,
            (Some("boolean"), None) => Self::Flag,
            (Some("object"), None) => Self::Object,
            _ => Self::Any,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Text => "TEXT",
            Self::Integer => "INTEGER",
            Self::Number => "NUMBER",
            Self::Flag => "true|false",
            Self::Object => "JSON-OBJECT",
            Self::Any => "JSON",
        }
    }
}

/// The types a schema allows, `null` left out.
fn types(schema: &Schema) -> impl Iterator<Item = &str> {
    let listed = match schema.get("type") {
        Some(Value::Array(all)) => all.as_slice(),
        Some(one) => std::slice::from_ref(one),
        None => &[],
    };
    listed
        .iter()
        .filter_map(Value::as_str)
        .filter(|name| *name != "null")
}

/// `schema` behind its reference or its only alternative that is not `null`.
fn resolve<'schema>(root: &'schema Schema, mut schema: &'schema Schema) -> &'schema Schema {
    // A reference may lead back to itself.
    for _ in 0..16 {
        let pointer = schema.get("$ref").and_then(Value::as_str);
        if let Some(path) = pointer.and_then(|at| at.strip_prefix("#/")) {
            let target = path.split('/').try_fold(None, |at: Option<&Value>, key| {
                let key = key.replace("~1", "/").replace("~0", "~");
                match at {
                    None => root.get(&key),
                    Some(at) => at.get(&key),
                }
                .map(Some)
            });
            let Some(Some(Value::Object(target))) = target else {
                return schema;
            };
            schema = target;
            continue;
        }
        let alternatives = ["anyOf", "oneOf", "allOf"]
            .iter()
            .find_map(|key| schema.get(*key)?.as_array());
        let mut real = alternatives
            .into_iter()
            .flatten()
            .filter_map(Value::as_object)
            .filter(|one| one.get("type").and_then(Value::as_str) != Some("null"));
        match (real.next(), real.next()) {
            (Some(only), None) => schema = only,
            _ => return schema,
        }
    }
    schema
}

/// One parameter of a tool.
struct Param<'schema> {
    /// The names from the outer object to it.
    path: Vec<&'schema str>,
    kind: Kind,
    /// It takes a list; `kind` is that of an item.
    is_list: bool,
    /// It takes one value or a list of them.
    may_repeat: bool,
    choices: &'schema [Value],
    is_required: bool,
    description: &'schema str,
    /// The fields of an object, or of the items of a list of them.
    fields: Vec<&'schema str>,
    /// What each item of a list has to be.
    item: Option<&'schema Schema>,
}

impl Param<'_> {
    fn flag(&self) -> String {
        self.path.join(".")
    }

    /// Whether it can stand without its name.
    fn is_positional(&self) -> bool {
        self.is_required
            && self.path.len() == 1
            && !self.is_list
            && (!self.choices.is_empty()
                || matches!(self.kind, Kind::Text | Kind::Integer | Kind::Number))
    }

    fn takes(&self) -> String {
        if !self.choices.is_empty() {
            let all: Vec<Cow<'_, str>> = self.choices.iter().map(plain).collect();
            return all.join("|");
        }
        if self.fields.is_empty() {
            return self.kind.name().to_owned();
        }
        format!("'{{{}}}'", self.fields.join(","))
    }

    fn read(&self, raw: &str) -> Result<Value, String> {
        let wrong = |what: &str| format!("--{} takes {what}, not {}", self.flag(), quoted(raw));
        if !self.choices.is_empty() {
            let choice = self.choices.iter().find(|one| plain(one) == raw);
            return choice
                .cloned()
                .ok_or_else(|| wrong(&format!("one of {}", self.takes())));
        }
        let json = || serde_json::from_str::<Value>(raw).ok();
        match self.kind {
            Kind::Text => Ok(Value::String(raw.to_owned())),
            Kind::Integer => json()
                .filter(|v| v.is_i64() || v.is_u64())
                .ok_or_else(|| wrong("a whole number")),
            Kind::Number => json()
                .filter(Value::is_number)
                .ok_or_else(|| wrong("a number")),
            Kind::Flag => json()
                .filter(Value::is_boolean)
                .ok_or_else(|| wrong("true or false")),
            Kind::Object => json()
                .filter(Value::is_object)
                .ok_or_else(|| wrong("a JSON object")),
            Kind::Any => Ok(json().unwrap_or_else(|| Value::String(raw.to_owned()))),
        }
    }

    /// An item of a list that came as JSON.
    fn check(&self, item: Value) -> Result<Value, String> {
        let is_right = match self.kind {
            _ if !self.choices.is_empty() => self.choices.contains(&item),
            Kind::Text => item.is_string(),
            Kind::Integer => item.is_i64() || item.is_u64(),
            Kind::Number => item.is_number(),
            Kind::Flag => item.is_boolean(),
            Kind::Object => item.is_object(),
            Kind::Any => true,
        };
        if is_right {
            return Ok(item);
        }
        let given = item.to_string();
        Err(format!(
            "--{} takes a list of {}, not of {}",
            self.flag(),
            self.takes(),
            quoted(&given)
        ))
    }
}

/// A value as a command line writes it.
fn plain(value: &Value) -> Cow<'_, str> {
    match value {
        Value::String(text) => Cow::Borrowed(text),
        other => Cow::Owned(other.to_string()),
    }
}

/// The start of `text` in quotes, for a message.
fn quoted(text: &str) -> String {
    let end = text.floor_char_boundary(60);
    let more = if end < text.len() { "…" } else { "" };
    format!("{:?}{more}", &text[..end])
}

/// Every parameter of `schema`; those of an object in it stand behind the object itself.
fn params(schema: &Schema) -> Vec<Param<'_>> {
    let mut all = Vec::new();
    collect(schema, resolve(schema, schema), &[], true, &mut all);
    all
}

fn collect<'schema>(
    root: &'schema Schema,
    object: &'schema Schema,
    path: &[&'schema str],
    is_required: bool,
    all: &mut Vec<Param<'schema>>,
) {
    let Some(Value::Object(fields)) = object.get("properties") else {
        return;
    };
    let required = required(object);
    for (name, given) in fields {
        let Value::Object(given) = given else {
            continue;
        };
        let schema = resolve(root, given);
        let is_list = types(schema).eq(["array"]);
        let item = match schema.get("items") {
            Some(Value::Object(items)) if is_list => resolve(root, items),
            _ => schema,
        };
        let described = [given, schema]
            .into_iter()
            .find_map(|s| s.get("description")?.as_str());
        let mut path = path.to_vec();
        path.push(name);
        let is_required = is_required && required.contains(&name.as_str());
        all.push(Param {
            kind: if is_list && !schema.contains_key("items") {
                Kind::Any
            } else {
                Kind::of(item)
            },
            is_list,
            may_repeat: !is_list && types(schema).any(|name| name == "array"),
            choices: item
                .get("enum")
                .and_then(Value::as_array)
                .map_or(&[], Vec::as_slice),
            is_required,
            description: described.unwrap_or_default(),
            fields: match item.get("properties") {
                Some(Value::Object(fields)) => fields.keys().map(String::as_str).collect(),
                _ => Vec::new(),
            },
            item: is_list.then_some(item),
            path: path.clone(),
        });
        if !is_list && path.len() < 4 {
            collect(root, schema, &path, is_required, all);
        }
    }
}

fn required(object: &Schema) -> Vec<&str> {
    let all = object.get("required").and_then(Value::as_array);
    all.into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect()
}

/// The parameters that can stand without their names, in the order they are required.
fn positionals<'p, 'schema>(
    schema: &Schema,
    params: &'p [Param<'schema>],
) -> Vec<&'p Param<'schema>> {
    required(resolve(schema, schema))
        .into_iter()
        .filter_map(|name| {
            params
                .iter()
                .find(|p| p.path == [name] && p.is_positional())
        })
        .collect()
}

/// `name` as [`parse`] compares it: dashes are underscores.
fn spelled(name: &str) -> String {
    name.replace('-', "_").to_ascii_lowercase()
}

/// Turns arguments into the input that `schema` describes. The error says what is wrong with them.
pub(crate) fn parse(schema: &Schema, args: &[Arg]) -> Result<Parsed, String> {
    let params = params(schema);
    let positionals = positionals(schema, &params);
    let find = |name: &str| {
        let name = spelled(name);
        params.iter().find(|p| spelled(&p.flag()) == name)
    };
    let mut base = Map::new();
    let mut given = Map::new();
    let mut seen: Vec<Vec<&str>> = Vec::new();
    let mut options = true;
    let count = args.len();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let arg = word(arg);
        if options && arg == "--" {
            options = false;
            continue;
        }
        if options && matches!(arg, "-h" | "--help") {
            let topic = args.next().map(word).filter(|word| !word.starts_with('-'));
            return Ok(Parsed::Help(topic.map(str::to_owned)));
        }
        if options && arg == "-j" {
            let (origin, text) = match args.next() {
                Some(Arg::Text(text)) if text == "-" || text.starts_with('@') => {
                    return Ok(Parsed::Reads(count - args.len() - 1));
                }
                Some(Arg::Text(text)) => (text.as_str(), text),
                Some(Arg::Source { origin, text }) => (origin.as_str(), text),
                None => return Err("-j needs a JSON object, @file or -".to_owned()),
            };
            let value: Value = serde_json::from_str(text)
                .map_err(|e| format!("-j {} is not valid JSON: {e}", quoted(origin)))?;
            let Value::Object(object) = value else {
                return Err(format!("-j {} is no JSON object", quoted(origin)));
            };
            base.extend(object);
            continue;
        }
        let Some(option) = arg.strip_prefix("--").filter(|_| options) else {
            if options && arg.len() > 1 && arg.starts_with('-') && arg.parse::<f64>().is_err() {
                return Err(format!("unknown option {arg}"));
            }
            place(arg, &positionals, &mut base, &mut given)?;
            continue;
        };
        let (name, inline) = match option.split_once('=') {
            Some((name, value)) => (name, Some(value)),
            None => (option, None),
        };
        let param = match find(name) {
            Some(param) => param,
            None => {
                let negated = spelled(name).strip_prefix("no_").and_then(find);
                let is_switch = |p: &&Param<'_>| p.kind == Kind::Flag && !p.is_list;
                if let Some(param) = negated.filter(is_switch).filter(|_| inline.is_none()) {
                    set(&mut given, &param.path, Value::Bool(false));
                    continue;
                }
                return Err(unknown(name, &params));
            }
        };
        let is_switch = param.kind == Kind::Flag && !param.is_list;
        let raw = match inline {
            Some(value) => value,
            None if is_switch => {
                let next = args.clone().next();
                match next {
                    Some(Arg::Text(value)) if value == "true" || value == "false" => {
                        args.next();
                        value
                    }
                    _ => "true",
                }
            }
            None => match args.next() {
                Some(value) => word(value),
                None => return Err(format!("--{name} needs a value: {}", param.takes())),
            },
        };
        if !param.is_list {
            let value = param.read(raw)?;
            if param.may_repeat && seen.contains(&param.path) {
                gather(&mut given, &param.path, value);
            } else {
                set(&mut given, &param.path, value);
                seen.push(param.path.clone());
            }
            continue;
        }
        // A whole list may come as JSON.
        let list = raw.trim_start().starts_with('[').then_some(raw);
        let list = list.and_then(|raw| serde_json::from_str::<Vec<Value>>(raw).ok());
        let items = match list {
            Some(items) => {
                let read = items.into_iter().map(|item| param.check(item));
                read.collect::<Result<_, _>>()?
            }
            None => vec![param.read(raw)?],
        };
        append(&mut given, &param.path, items);
    }
    merge(&mut base, given);
    let missing: Vec<String> = params
        .iter()
        .filter(|p| p.is_required && p.path.len() == 1 && !base.contains_key(p.path[0]))
        .map(|p| format!("--{}", p.flag()))
        .collect();
    if !missing.is_empty() {
        return Err(format!("{} is missing", missing.join(", ")));
    }
    Ok(Parsed::Call(base))
}

/// `arg` as it was written. What a file held counts only behind a `-j` that is an option.
fn word(arg: &Arg) -> &str {
    match arg {
        Arg::Text(text) => text,
        Arg::Source { origin, .. } => origin,
    }
}

/// Gives a word without a name to the next parameter that can take one. JSON of an object is the
/// whole input, as after `-j`.
fn place(
    word: &str,
    positionals: &[&Param<'_>],
    base: &mut Map<String, Value>,
    given: &mut Map<String, Value>,
) -> Result<(), String> {
    if word.trim_start().starts_with('{')
        && let Ok(object) = serde_json::from_str::<Map<String, Value>>(word)
    {
        base.extend(object);
        return Ok(());
    }
    let next = positionals
        .iter()
        .find(|p| !given.contains_key(p.path[0]) && !base.contains_key(p.path[0]));
    let Some(param) = next else {
        return Err(format!(
            "{} belongs to no parameter; write --name value",
            quoted(word)
        ));
    };
    set(given, &param.path, param.read(word)?);
    Ok(())
}

fn unknown(name: &str, params: &[Param<'_>]) -> String {
    let flags: Vec<String> = params.iter().map(Param::flag).collect();
    match closest(name, flags.iter().map(String::as_str)) {
        Some(meant) => format!("unknown option --{name}; did you mean --{meant}?"),
        None => format!("unknown option --{name}"),
    }
}

/// The one of `names` that `name` is most likely meant to be.
pub fn closest<'names>(
    name: &str,
    names: impl Iterator<Item = &'names str>,
) -> Option<&'names str> {
    let wanted: String = letters(name);
    names
        .map(|known| {
            let known_letters = letters(known);
            let distance = if known_letters.len().min(wanted.len()) >= 3
                && (known_letters.starts_with(&wanted) || wanted.starts_with(&known_letters))
            {
                1
            } else {
                distance(&wanted, &known_letters)
            };
            (distance, known)
        })
        .filter(|(distance, known)| *distance <= (known.len().min(wanted.len()) / 3).min(3))
        .min_by_key(|(distance, _)| *distance)
        .map(|(_, known)| known)
}

fn letters(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Single-letter changes between two words.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, from) in a.chars().enumerate() {
        let mut corner = row[0];
        row[0] = i + 1;
        for (j, to) in b.iter().enumerate() {
            let changed = corner + usize::from(from != *to);
            corner = row[j + 1];
            row[j + 1] = changed.min(row[j] + 1).min(corner + 1);
        }
    }
    row[b.len()]
}

/// The object at all but the last of `path`, made where it is missing.
fn parent<'map>(map: &'map mut Map<String, Value>, path: &[&str]) -> &'map mut Map<String, Value> {
    let mut at = map;
    for name in path {
        let next = at.entry(*name).or_insert_with(|| Value::Object(Map::new()));
        if !next.is_object() {
            *next = Value::Object(Map::new());
        }
        at = next
            .as_object_mut()
            .expect("an object since the line above");
    }
    at
}

fn set(map: &mut Map<String, Value>, path: &[&str], value: Value) {
    let (last, parents) = path.split_last().expect("a parameter has a name");
    parent(map, parents).insert((*last).to_owned(), value);
}

/// Adds a value to the one at `path`, which becomes a list.
fn gather(map: &mut Map<String, Value>, path: &[&str], value: Value) {
    let (last, parents) = path.split_last().expect("a parameter has a name");
    let at = parent(map, parents).entry(*last).or_insert(Value::Null);
    match at {
        Value::Array(list) => list.push(value),
        first => *first = Value::Array(vec![first.take(), value]),
    }
}

fn append(map: &mut Map<String, Value>, path: &[&str], items: Vec<Value>) {
    let (last, parents) = path.split_last().expect("a parameter has a name");
    let list = parent(map, parents)
        .entry(*last)
        .or_insert_with(|| Value::Array(Vec::new()));
    if let Value::Array(list) = list {
        list.extend(items);
    }
}

/// Puts `over` on `base`, object into object.
fn merge(base: &mut Map<String, Value>, over: Map<String, Value>) {
    for (name, value) in over {
        match (base.get_mut(&name), value) {
            (Some(Value::Object(base)), Value::Object(value)) => merge(base, value),
            (_, value) => {
                base.insert(name, value);
            }
        }
    }
}

/// What is wrong with a call, and how it is written.
pub(crate) fn wrong_call(name: &str, schema: &Schema, problem: &str) -> String {
    format!(
        "{name}: {problem}\n{}\n`{name} --help` explains them.\n",
        synopsis(name, schema)
    )
}

/// `usage: name <a> [--b TEXT] …`, cut where it gets long.
fn synopsis(name: &str, schema: &Schema) -> String {
    let params = params(schema);
    let positionals = positionals(schema, &params);
    let mut line = format!("usage: {name}");
    for param in &positionals {
        let _ = write!(line, " <{}>", param.flag());
    }
    let rest = params.iter().filter(|p| !p.is_positional());
    let (needed, optional): (Vec<_>, Vec<_>) = rest
        .filter(|p| p.path.len() == 1)
        .partition(|p| p.is_required);
    for param in needed.into_iter().chain(optional) {
        let mut word = format!("--{}", param.flag());
        if param.kind != Kind::Flag || param.is_list {
            let _ = write!(word, " {}", param.takes());
        }
        if param.is_list || param.may_repeat {
            word.push_str(" ...");
        }
        if !param.is_required {
            word = format!("[{word}]");
        }
        if line.len() + word.len() > SYNOPSIS {
            line.push_str(" ...");
            break;
        }
        let _ = write!(line, " {word}");
    }
    line.push_str(" [-j JSON|@FILE|-]");
    line
}

/// The first sentence of `text` on one line.
pub(crate) fn sentence(text: &str) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let line = line.strip_prefix("<purpose>").unwrap_or(&line).trim_start();
    let end = line.find(". ").map_or(line.len(), |at| at + 1);
    let line = &line[..end];
    let cut = line.floor_char_boundary(DESCRIPTION);
    if cut < line.len() {
        format!("{}…", &line[..cut])
    } else {
        line.trim_end_matches("</purpose>")
            .trim_end_matches('.')
            .to_owned()
    }
}

/// `text` on one line.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Appends the fields of `object`, an item of a list, and what they say.
fn describe_fields(root: &Schema, object: &Schema, indent: usize, text: &mut String) {
    // A schema may lead back to itself.
    if indent > 10 {
        return;
    }
    let mut fields = Vec::new();
    collect(root, object, &[], true, &mut fields);
    for field in fields {
        let _ = write!(text, "{:indent$}.{} {}", "", field.flag(), field.takes());
        if field.is_list || field.may_repeat {
            text.push_str(" (list)");
        }
        if field.is_required {
            text.push_str(" (required)");
        }
        if !field.description.is_empty() {
            let _ = write!(text, "  {}", one_line(field.description));
        }
        text.push('\n');
        if let Some(item) = field.item {
            describe_fields(root, item, indent + 2, text);
        }
    }
}

/// The help of one tool: how it is called, every parameter, then the whole description.
pub(crate) fn help(name: &str, description: &str, schema: &Schema) -> String {
    let (description, details) = split_details(description);
    let first = sentence(description);
    let mut text = format!("{name}: {first}\n{}\n", synopsis(name, schema));
    for param in params(schema) {
        // The fields of an object are on its own line already.
        if param.path.len() > 1 && !param.is_required && param.description.is_empty() {
            continue;
        }
        let _ = write!(text, "  --{}", param.flag());
        if param.kind != Kind::Flag || param.is_list {
            let _ = write!(text, " {}", param.takes());
        }
        if param.is_list || param.may_repeat {
            text.push_str(" (repeat for more)");
        }
        if param.is_required {
            text.push_str(" (required)");
        }
        if !param.description.is_empty() {
            let _ = write!(text, "  {}", one_line(param.description));
        }
        text.push('\n');
        if let Some(item) = param.item {
            describe_fields(schema, item, 6, &mut text);
        }
    }
    text.push_str(
        "  -j JSON|@FILE|-  all parameters as one JSON object; options given beside it count more\n",
    );
    // The first line has all of a short one.
    if one_line(description).trim_end_matches('.') != first {
        let _ = write!(text, "\n{}\n", description.trim());
    }
    if !details.is_empty() {
        let _ = writeln!(
            text,
            "\n`{name} --help <word>` shows what there is about one thing, with more details."
        );
    }
    text
}

/// The lines of the help and of the details at the end of `description` that have the word
/// `topic` (with any more-indented sub-items that follow them before a blank line), below the
/// first two of the help. All of the help when no line has it.
pub(crate) fn help_on(topic: &str, name: &str, description: &str, schema: &Schema) -> String {
    let topic = topic.to_lowercase();
    let help = help(name, description, schema);
    let mut lines = help.split_inclusive('\n');
    let mut text: String = lines.by_ref().take(2).collect();
    let head = text.len();
    let details = split_details(description).1.split_inclusive('\n');
    let mut keep_indent: Option<usize> = None;
    for line in lines.chain(details) {
        let trimmed = line.trim_start();
        if trimmed.is_empty() {
            keep_indent = None;
            continue;
        }
        let indent = line.len() - trimmed.len();
        if line.to_lowercase().contains(&topic) {
            text.push_str(line);
            keep_indent = Some(keep_indent.map_or(indent, |parent| parent.min(indent)));
        } else if keep_indent.is_some_and(|parent| indent > parent) {
            text.push_str(line);
        } else {
            keep_indent = None;
        }
    }
    if text.len() == head { help } else { text }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn schema() -> Schema {
        let Value::Object(schema) = json!({
            "type": "object",
            "required": ["url", "count"],
            "properties": {
                "url": {"type": "string", "description": "Where to send it. More text."},
                "count": {"type": "integer"},
                "exchange_id": {"type": ["string", "null"]},
                "rate": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                "dry_run": {"type": "boolean", "description": "Send nothing."},
                "mode": {"type": "string", "enum": ["fast", "slow"]},
                "ids": {"type": "array", "items": {"type": "string"}},
                "ports": {"type": "array", "items": {"type": "integer"}},
                "headers": {"type": "array", "items": {"$ref": "#/$defs/Header"}},
                "scope": {"type": "object", "properties": {
                    "host": {"type": "string", "description": "The host."},
                    "deep": {"type": "object", "properties": {"n": {"type": "integer"}}}
                }},
                "value": {},
                "extract": {"type": ["object", "array", "string"]},
                "json": {"description": "The body."}
            },
            "$defs": {"Header": {"type": "object", "properties": {
                "name": {"type": "string"}, "value": {"type": "string"}
            }}}
        }) else {
            unreachable!()
        };
        schema
    }

    fn call(args: &[&str]) -> Result<Value, String> {
        let args: Vec<Arg> = args.iter().map(|a| Arg::Text((*a).to_owned())).collect();
        parse(&schema(), &args).map(|parsed| match parsed {
            Parsed::Call(map) => Value::Object(map),
            Parsed::Help(topic) => {
                Value::from(topic.map_or("help".to_owned(), |t| format!("help on {t}")))
            }
            Parsed::Reads(at) => Value::from(format!("argument {at}")),
        })
    }

    #[test]
    fn a_list_in_json_has_items_of_the_right_type() {
        let two = call(&["u", "1", "--ports", "[80,443]", "--ids", r#"["a"]"#]);
        let two = two.expect("two lists");
        assert_eq!(
            (&two["ports"], &two["ids"]),
            (&json!([80, 443]), &json!(["a"]))
        );
        for (args, want) in [
            (["--ports", r#"["bad"]"#], "a list of INTEGER, not of"),
            (["--ids", "[1]"], "a list of TEXT, not of"),
            (["--headers", "[7]"], "a list of"),
        ] {
            let wrong = call(&[&["u", "1"][..], &args].concat()).expect_err("the wrong type");
            assert!(wrong.contains(want), "{wrong}");
        }
    }

    #[test]
    fn a_file_counts_only_behind_the_option() {
        let source = Arg::Source {
            origin: "@secret".to_owned(),
            text: r#"{"url":"from the file"}"#.to_owned(),
        };
        let text = |text: &str| Arg::Text(text.to_owned());
        let url = |args: &[Arg]| match parse(&schema(), args) {
            Ok(Parsed::Call(input)) => input["url"].as_str().map(str::to_owned),
            _ => None,
        };
        let option = [text("--count=1"), text("-j"), source.clone()];
        assert_eq!(url(&option).as_deref(), Some("from the file"));
        let value = [text("--count=1"), text("--exchange_id"), text("-j"), source];
        assert_eq!(url(&value).as_deref(), Some("@secret"));
        let asked = |args: &[&str]| {
            let args: Vec<Arg> = args.iter().map(|arg| text(arg)).collect();
            parse(&schema(), &args)
        };
        assert_eq!(asked(&["--dry_run", "-j", "@f"]), Ok(Parsed::Reads(2)));
        assert_eq!(
            asked(&["-j", "{}", "--dry_run", "-j", "-"]),
            Ok(Parsed::Reads(4))
        );
        assert!(matches!(asked(&["--url", "-j", "7"]), Ok(Parsed::Call(_))));
    }

    #[test]
    fn options_get_the_types_of_the_schema() {
        let got = call(&[
            "http://a.test/?q=1&x='\"",
            "7",
            "--exchange-id",
            "0123",
            "--rate=0.5",
            "--dry_run",
            "--mode",
            "slow",
            "--ids",
            "7",
            "--ids=-x",
            "--ports",
            "80",
            "--ports",
            "[443,8080]",
            "--headers",
            r#"{"name":"A","value":"b"}"#,
            "--scope.host",
            "a.test",
            "--scope.deep.n",
            "3",
            "--value",
            "[1]",
            "--extract",
            "a.b",
            "--extract",
            "x=(.*)",
            "--json",
            r#"{"a":1}"#,
        ]);
        assert_eq!(
            got.expect("a call"),
            json!({
                "url": "http://a.test/?q=1&x='\"", "count": 7, "exchange_id": "0123", "rate": 0.5,
                "dry_run": true, "mode": "slow", "ids": ["7", "-x"], "ports": [80, 443, 8080],
                "headers": [{"name": "A", "value": "b"}],
                "scope": {"host": "a.test", "deep": {"n": 3}}, "value": [1],
                "extract": ["a.b", "x=(.*)"], "json": {"a": 1}
            })
        );
    }

    #[test]
    fn values_are_never_taken_for_options_or_files() {
        let got = call(&[
            "--url",
            "--help",
            "--count",
            "-1",
            "--exchange_id",
            "@/etc/passwd",
        ]);
        assert_eq!(
            got.expect("a call"),
            json!({"url": "--help", "count": -1, "exchange_id": "@/etc/passwd"})
        );
        assert_eq!(
            call(&["--", "--url", "-5"]).expect("a call"),
            json!({"url": "--url", "count": -5})
        );
    }

    #[test]
    fn json_is_the_base_of_the_call() {
        let args = [
            Arg::Text("--dry_run".into()),
            Arg::Text("false".into()),
            Arg::Text("-j".into()),
            Arg::Source {
                origin: "-".into(),
                text: r#"{"url":"u","count":1,"dry_run":true,"scope":{"host":"a"}}"#.into(),
            },
            Arg::Text("--scope".into()),
            Arg::Text(r#"{"deep":{}}"#.into()),
        ];
        assert_eq!(
            parse(&schema(), &args),
            Ok(Parsed::Call(
                json!({"url":"u","count":1,"dry_run":false,"scope":{"host":"a","deep":{}}})
                    .as_object()
                    .expect("an object")
                    .clone()
            ))
        );
        let bare = call(&[r#"{"url":"u","count":2}"#, "--no-dry-run"]);
        assert_eq!(
            bare.expect("a call"),
            json!({"url":"u","count":2,"dry_run":false})
        );
    }

    #[test]
    fn wrong_calls_say_what_is_wrong() {
        for (args, want) in [
            (&["u"][..], "--count is missing"),
            (&["u", "x"], "--count takes a whole number, not \"x\""),
            (
                &["u", "1", "2"],
                "\"2\" belongs to no parameter; write --name value",
            ),
            (
                &["--exchangeid", "a"],
                "unknown option --exchangeid; did you mean --exchange_id?",
            ),
            (
                &["--exchange", "a"],
                "unknown option --exchange; did you mean --exchange_id?",
            ),
            (&["--wordlist", "a"], "unknown option --wordlist"),
            (&["-x"], "unknown option -x"),
            (&["--url"], "--url needs a value: TEXT"),
            (
                &["--mode", "quick"],
                "--mode takes one of fast|slow, not \"quick\"",
            ),
            (&["--scope", "x"], "--scope takes a JSON object, not \"x\""),
            (&["-j", "[1]"], "-j \"[1]\" is no JSON object"),
            (&["-j"], "-j needs a JSON object, @file or -"),
        ] {
            assert_eq!(call(args), Err(want.to_owned()), "{args:?}");
        }
        let text = wrong_call("replay", &schema(), "--count is missing");
        assert_eq!(
            text,
            "replay: --count is missing\n\
             usage: replay <url> <count> [--dry_run] [--exchange_id TEXT] [--extract JSON ...] [--headers '{name,value}' ...] \
             [--ids TEXT ...] [--json JSON] [--mode fast|slow] [--ports INTEGER ...] [--rate NUMBER] \
             [--scope '{deep,host}'] [--value JSON] [-j JSON|@FILE|-]\n\
             `replay --help` explains them.\n"
        );
    }

    #[test]
    fn help_has_every_parameter_and_the_whole_description() {
        assert_eq!(call(&["u", "--help"]).expect("help"), "help");
        assert_eq!(call(&["--help", "ids"]).expect("help"), "help on ids");
        assert_eq!(call(&["--help", "--ids"]).expect("help"), "help");
        let text = help(
            "replay",
            "<purpose>\nSend a request again. Then more.\n</purpose>",
            &schema(),
        );
        assert!(
            text.starts_with("replay: Send a request again\nusage: replay <url> <count> "),
            "{text}"
        );
        for line in [
            "  --url TEXT (required)  Where to send it. More text.\n",
            "  --dry_run  Send nothing.\n",
            "  --ids TEXT (repeat for more)\n",
            "  --scope.host TEXT  The host.\n",
            "  --headers '{name,value}' (repeat for more)\n      .name TEXT\n      .value TEXT\n",
            "count more\n\n<purpose>\nSend a request again. Then more.\n</purpose>\n",
        ] {
            assert!(text.contains(line), "{line:?} in {text}");
        }
        let about = "Send a request again. Then more.\n<details>\nrace: at once\nhost: its name";
        let text = help("replay", about, &schema());
        assert!(
            text.ends_with("Then more.\n\n`replay --help <word>` shows what there is about one thing, with more details.\n"),
            "{text}"
        );
        let on = |topic| help_on(topic, "replay", about, &schema());
        let host = on("HOST");
        assert!(host.starts_with("replay: Send a request again\nusage: "));
        assert!(
            host.ends_with("[-j JSON|@FILE|-]\n  --scope '{deep,host}'\n  --scope.host TEXT  The host.\nhost: its name"),
            "{host}"
        );
        assert!(on("race").ends_with("\nrace: at once\n"));
        let headers = on("headers");
        assert!(
            headers.contains("  --headers '{name,value}' (repeat for more)\n      .name TEXT\n      .value TEXT\n"),
            "{headers}"
        );
        let bullets = "Manage personas.\n- upsert replaces cookies.\n  - refresh is a login macro.\n    - steps makes it multi-step.\n    - browser drives Chrome.\n- list shows names.\n";
        let refresh = help_on("refresh", "persona", bullets, &Schema::new());
        assert!(
            refresh.contains("  - refresh is a login macro.\n    - steps makes it multi-step.\n    - browser drives Chrome.\n")
                && !refresh.contains("upsert")
                && !refresh.contains("list shows"),
            "{refresh}"
        );
        assert_eq!(on("nowhere"), text);
    }

    #[test]
    fn a_reference_to_itself_ends() {
        let Value::Object(schema) = json!({
            "properties": {"a": {"$ref": "#/$defs/A"}, "b": {"$ref": "#/nowhere"}},
            "$defs": {"A": {"$ref": "#/$defs/A"}}
        }) else {
            unreachable!()
        };
        assert_eq!(params(&schema).len(), 2);
    }
}
