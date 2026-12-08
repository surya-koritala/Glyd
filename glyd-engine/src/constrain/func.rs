//! The grammar of a call written as a function with its arguments in a syntax of the family's own (`tools::Shape::Func`): Gemma 4's
//! `<|tool_call>call:NAME{key:<|"|>text<|"|>,count:3,more:{...},list:[...]}<tool_call|>`. The syntax is not JSON (a string stands between the family's quote marks with
//! nothing escaped, a key is bare), so a tool's JSON schema cannot be handed to the JSON grammar: it is written here in the syntax, keyword by keyword. What the syntax can
//! say is held; a keyword it cannot say is refused in words (`Err`), never left out, since a call held to less than its schema would pass for one held to it.
//!
//! What is written: `type` (one or a list; `nullable`), `enum` and `const` (any JSON value, in the syntax), an object's `properties` and `required` (its keys in the order
//! the family's template writes them, sorted without regard to case; no key the schema does not list, unless it lists none), `additionalProperties` (a schema for every
//! value) where no property is listed, an array's `items`, `prefixItems`, `minItems` and `maxItems`, a number's `minimum`, `maximum`, `exclusiveMinimum`,
//! `exclusiveMaximum` and `multipleOf` (a number is written as JSON writes it, so the JSON grammar holds it), `anyOf`, `oneOf` of types that cannot meet, `allOf` of one
//! schema, and `$ref` into the tool's own parameters (a schema that names itself too). `format` is the annotation JSON Schema says it is. The reader of the family's calls
//! (`reader::Turned` with `tools::Turns::gemma`) reads every call these grammars take: the tests below hold the two together.

use super::{first_special, lark_lit, lark_of, less, name_of, Hold, Piece, GBNF_MAX_DEPTH, GBNF_MAX_REPEAT};
use glyd_gpu::json::{to_compact, Value};

/// The most rules a request's tools may make of their schemas.
pub const FUNC_MAX_RULES: usize = 4096;

/// Keywords that limit a value in a way the syntax's grammar does not write, each with what it would take.
const REFUSED: [(&str, &str); 19] = [
    ("pattern", "a text is written as it is between the quote marks, and its pattern is not held there"),
    ("maxLength", "a text's length is not held"),
    ("patternProperties", "keys by a pattern are not held"),
    ("propertyNames", "the names of keys are not held"),
    ("minProperties", "the number of keys is not held"),
    ("maxProperties", "the number of keys is not held"),
    ("dependentRequired", "keys that need other keys are not held"),
    ("dependentSchemas", "keys that need other keys are not held"),
    ("dependencies", "keys that need other keys are not held"),
    ("not", "what a value must not be is not held"),
    ("if", "a schema that depends on the value is not held"),
    ("then", "a schema that depends on the value is not held"),
    ("else", "a schema that depends on the value is not held"),
    ("contains", "what a list must hold somewhere is not held"),
    ("minContains", "what a list must hold somewhere is not held"),
    ("maxContains", "what a list must hold somewhere is not held"),
    ("unevaluatedProperties", "keys left over by other keywords are not held"),
    ("unevaluatedItems", "items left over by other keywords are not held"),
    ("$dynamicRef", "only a `$ref` into the tool's own parameters is read"),
];

/// The keywords that are written: one that names other schemas (`$ref`, `anyOf`, `oneOf`, `allOf`) is written alone, not beside another of these.
const HELD: [&str; 20] = [
    "$ref",
    "anyOf",
    "oneOf",
    "allOf",
    "type",
    "enum",
    "const",
    "nullable",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
];

const NUMERIC: [&str; 5] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"];

/// A key as the syntax writes it: bare where the reader reads it back so (not empty, no white space, no control character, none of the syntax's own characters and no
/// `<`, which a quote mark begins with: `BARE_KEY` is the same rule as a regular expression), else between the quote marks. An error where it holds the quote mark
/// itself, which nothing escapes.
fn key_text(k: &str, quote: &str) -> Result<String, String> {
    if k.contains(quote) {
        return Err(format!("the key {k:?} holds the quote mark {quote}, which the syntax cannot write inside a key"));
    }
    let bare = !k.is_empty() && !k.chars().any(|c| c.is_whitespace() || c.is_control() || ":,{}[]<".contains(c));
    Ok(if bare { k.to_string() } else { format!("{quote}{k}{quote}") })
}

/// A bare key of any name (`key_text`'s rule), where the schema names no keys.
const BARE_KEY: &str = r"/[^\s:,{}\[\]<\x00-\x1f\x7f-\u{9f}]+/";

/// The keys of an object in the order the family's template writes them (Jinja's `dictsort`: by key, without regard to case).
fn sorted<T>(mut pairs: Vec<(String, T)>) -> Vec<(String, T)> {
    pairs.sort_by_key(|p| p.0.to_lowercase());
    pairs
}

/// A JSON value in the syntax, as the family's template writes one: `null`, `true`, a number as JSON has it, a text between the quote marks, a list in brackets, an
/// object in braces with its keys sorted. An error where a text holds the quote mark.
pub fn write_value(v: &Value, quote: &str) -> Result<String, String> {
    Ok(match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.clone(),
        Value::String(s) if s.contains(quote) => {
            return Err(format!("the text {s:?} holds the quote mark {quote}, which the syntax cannot write inside a text"))
        }
        Value::String(s) => format!("{quote}{s}{quote}"),
        Value::Array(a) => format!("[{}]", a.iter().map(|x| write_value(x, quote)).collect::<Result<Vec<_>, _>>()?.join(",")),
        Value::Object(o) => {
            let mut parts = Vec::new();
            for (k, x) in sorted(o.iter().map(|(k, x)| (k.clone(), x)).collect()) {
                parts.push(format!("{}:{}", key_text(&k, quote)?, write_value(x, quote)?));
            }
            format!("{{{}}}", parts.join(","))
        }
    })
}

/// A call in the syntax, as the family's template writes one after its opening mark: `LEAD NAME{key:value,...}`, the arguments an object's (`write_value`).
pub fn write_call(name: &str, arguments: &Value, lead: &str, quote: &str) -> Result<String, String> {
    Ok(format!("{lead}{name}{}", write_value(arguments, quote)?))
}

/// Whether a JSON value is of a JSON Schema type.
fn is_type(v: &Value, t: &str) -> bool {
    match (v, t) {
        (Value::Null, "null") | (Value::Bool(_), "boolean") | (Value::String(_), "string") | (Value::Array(_), "array") | (Value::Object(_), "object") => true,
        (Value::Number(_), "number") => true,
        (Value::Number(n), "integer") => n.parse::<f64>().is_ok_and(|x| x.fract() == 0.0),
        _ => false,
    }
}

/// The schema a JSON pointer (`#`, `#/properties/a`) names in `root`.
fn pointer<'a>(root: &'a Value, r: &str) -> Option<&'a Value> {
    let mut at = root;
    for part in r.strip_prefix('#')?.split('/').skip(1) {
        let part = part.replace("~1", "/").replace("~0", "~");
        at = match at {
            Value::Object(_) => at.get(&part)?,
            Value::Array(a) => a.get(part.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(at)
}

/// `("," ITEM)` repeated from `lo` to `hi` times (None: any number): empty where it is never.
fn repeat(item: &str, lo: u64, hi: Option<u64>) -> String {
    let op = match (lo, hi) {
        (_, Some(0)) => return String::new(),
        (0, None) => "*".to_string(),
        (0, Some(1)) => "?".to_string(),
        (lo, None) => format!("{{{lo},}}"),
        (lo, Some(hi)) if lo == hi => format!("{{{lo}}}"),
        (lo, Some(hi)) => format!("{{{lo},{hi}}}"),
    };
    format!("(\",\" {item}){op}")
}

/// The rules made of the schemas of a request's tools.
struct Maker<'a> {
    ids: &'a [(String, u32)],
    quote: &'a str,
    rules: Vec<String>,
    /// The schemas a `$ref` has named, by their tool and pointer, each with its rule.
    refs: Vec<(usize, String, String)>,
    tool: usize,
    name: String,
    root: Option<&'a Value>,
    /// Whether the rules of any value, and of a text, are used.
    any: bool,
    text: bool,
}

impl<'a> Maker<'a> {
    /// The refusal of a schema: the tool, where in its parameters, and what cannot be held.
    fn no<T>(&self, path: &str, what: impl std::fmt::Display) -> Result<T, String> {
        Err(format!(
            "the tool {} cannot be held to its schema in this model's call syntax: {what} (at {}). Leave that out of the tool's parameters, or serve with --tool-strict off",
            self.name,
            if path.is_empty() { "the parameters" } else { path }
        ))
    }

    fn rule(&mut self, kind: &str, body: impl FnOnce(&str) -> String) -> String {
        let name = format!("{kind}{}", self.rules.len());
        let text = body(&name);
        self.rules.push(text);
        name
    }

    fn any(&mut self) -> String {
        (self.any, self.text) = (true, true);
        "gval".to_string()
    }

    fn string(&mut self) -> String {
        self.text = true;
        "gstr".to_string()
    }

    /// A JSON value as a literal of the grammar (an `enum`'s, a `const`).
    fn literal(&self, v: &Value, path: &str) -> Result<String, String> {
        self.no_mark(v, path)?;
        match write_value(v, self.quote) {
            Ok(t) => Ok(lark_lit(&t, self.ids)),
            Err(why) => self.no(path, why),
        }
    }

    /// A text or a key the schema spells out may not hold a mark that is a special token of the model's (`ids`): written as a literal it would be that token,
    /// which ends a text or the call where it stands.
    fn no_mark(&self, v: &Value, path: &str) -> Result<(), String> {
        let check = |t: &str| match self.ids.iter().find(|(n, _)| t.contains(n.as_str())) {
            Some((n, _)) => self.no(path, format!("the text {t:?} holds {n}, a token of its own in this model, which the syntax cannot write inside a text")),
            None => Ok(()),
        };
        match v {
            Value::String(t) => check(t),
            Value::Array(a) => a.iter().try_for_each(|x| self.no_mark(x, path)),
            Value::Object(o) => o.iter().try_for_each(|(k, x)| check(k).and_then(|_| self.no_mark(x, path))),
            _ => Ok(()),
        }
    }

    /// The grammar of a value of schema `s`: a rule's name, a literal, or a group in brackets (so that it can stand anywhere in a sequence).
    fn value(&mut self, s: &'a Value, path: &str, depth: usize) -> Result<String, String> {
        if depth > GBNF_MAX_DEPTH {
            return self.no(path, format!("a schema nested more than {GBNF_MAX_DEPTH} deep"));
        }
        if self.rules.len() > FUNC_MAX_RULES {
            return self.no(path, format!("schemas of more than {FUNC_MAX_RULES} parts"));
        }
        match s {
            Value::Bool(true) => return Ok(self.any()),
            Value::Bool(false) => return self.no(path, "a schema that takes no value"),
            Value::Object(_) => {}
            _ => return self.no(path, "a schema that is not an object"),
        }
        if let Some((k, why)) = REFUSED.iter().find(|(k, _)| s.get(k).is_some()) {
            return self.no(path, format!("`{k}`: {why}"));
        }
        if s.get("minLength").is_some_and(|m| m.as_u64() != Some(0)) {
            return self.no(path, "`minLength`: a text's length is not held");
        }
        if s.get("uniqueItems").and_then(Value::as_bool) == Some(true) {
            return self.no(path, "`uniqueItems`: that no two items are the same is not held");
        }
        let has = |k: &str| s.get(k).is_some();
        if let Some(c) = ["$ref", "anyOf", "oneOf", "allOf"].into_iter().find(|k| has(k)) {
            if let Some(other) = HELD.iter().find(|k| **k != c && has(k)) {
                return self.no(path, format!("`{c}` beside `{other}`: a value held by both at once is not written"));
            }
            if c == "$ref" {
                return match s.get(c).and_then(Value::as_str) {
                    Some(r) => self.reference(r, path, depth),
                    None => self.no(path, "`$ref` that is not a text"),
                };
            }
            let subs: &'a [Value] = match s.get(c) {
                Some(Value::Array(a)) if !a.is_empty() => a,
                _ => return self.no(path, format!("`{c}` that is not a list of schemas")),
            };
            return match c {
                "allOf" => match subs {
                    [one] => self.value(one, &format!("{path}/allOf/0"), depth + 1),
                    _ => self.no(path, "`allOf` of several schemas: a value held by all at once is not written"),
                },
                _ => {
                    if c == "oneOf" {
                        // (exactly one: written where no value can be of two, each alternative a type of its own)
                        let types: Vec<Option<&str>> = subs.iter().map(|x| x.get("type").and_then(Value::as_str)).collect();
                        let word = |t: &str| if t == "integer" { "number".to_string() } else { t.to_string() };
                        let mut seen: Vec<String> = Vec::new();
                        for t in &types {
                            match t.map(word) {
                                Some(t) if !seen.contains(&t) => seen.push(t),
                                _ => {
                                    return self
                                        .no(path, "`oneOf` whose alternatives are not each a `type` of its own: that a value is of exactly one is not held")
                                }
                            }
                        }
                    }
                    let mut alts = Vec::new();
                    for (i, x) in subs.iter().enumerate() {
                        alts.push(self.value(x, &format!("{path}/{c}/{i}"), depth + 1)?);
                    }
                    Ok(format!("({})", alts.join(" | ")))
                }
            };
        }
        let types: Option<Vec<&str>> = match s.get("type") {
            None => None,
            Some(Value::String(t)) => Some(vec![t.as_str()]),
            Some(Value::Array(a)) if !a.is_empty() && a.iter().all(|t| t.as_str().is_some()) => Some(a.iter().filter_map(Value::as_str).collect()),
            Some(_) => return self.no(path, "a `type` that is not a name or a list of names"),
        };
        let of_types = |v: &Value| types.as_ref().is_none_or(|ts| ts.iter().any(|t| is_type(v, t)));
        let mut alts: Vec<String> = Vec::new();
        if let Some(c) = s.get("const") {
            if !of_types(c) {
                return self.no(path, "a `const` that is not of the schema's `type`");
            }
            alts.push(format!("({})", self.literal(c, path)?));
        } else if let Some(e) = s.get("enum") {
            let Some(values) = e.as_array() else { return self.no(path, "an `enum` that is not a list") };
            for v in values.iter().filter(|v| of_types(v)) {
                alts.push(self.literal(v, path)?);
            }
            if alts.is_empty() {
                return self.no(path, "an `enum` with no value of the schema's `type`");
            }
            alts = vec![format!("({})", alts.join(" | "))];
        } else {
            match &types {
                Some(ts) => {
                    for t in ts {
                        let a = self.typed(t, s, path, depth)?;
                        if !alts.contains(&a) {
                            alts.push(a);
                        }
                    }
                }
                None if ["properties", "required", "additionalProperties"].into_iter().any(has) => alts.push(self.object(s, path, depth)?),
                None if ["items", "prefixItems", "minItems", "maxItems"].into_iter().any(has) => alts.push(self.array(s, path, depth)?),
                None => match NUMERIC.into_iter().find(|k| has(k)) {
                    Some(k) => return self.no(path, format!("`{k}` with no `type`: say whether the value is an integer or a number")),
                    None => alts.push(self.any()),
                },
            }
        }
        if s.get("nullable").and_then(Value::as_bool) == Some(true) && alts != ["gval"] && !alts.iter().any(|a| a == "\"null\"") {
            alts.push("\"null\"".to_string());
        }
        Ok(if alts.len() == 1 { alts.remove(0) } else { format!("({})", alts.join(" | ")) })
    }

    /// A value of one type.
    fn typed(&mut self, t: &str, s: &'a Value, path: &str, depth: usize) -> Result<String, String> {
        match t {
            "string" => Ok(self.string()),
            "integer" | "number" => {
                // (a number is written as JSON writes it: the JSON grammar holds it, its bounds too)
                let mut o = vec![("type".to_string(), Value::from(t))];
                o.extend(NUMERIC.iter().filter_map(|k| s.get(k).map(|x| (k.to_string(), x.clone()))));
                Ok(format!("%json{}", to_compact(&Value::Object(o))))
            }
            "boolean" => Ok("(\"true\" | \"false\")".to_string()),
            "null" => Ok("\"null\"".to_string()),
            "object" => self.object(s, path, depth),
            "array" => self.array(s, path, depth),
            other => self.no(path, format!("the type {other:?}")),
        }
    }

    /// The schema a `$ref` names, as a rule of its own (a schema that names itself is the rule naming itself).
    fn reference(&mut self, r: &str, path: &str, depth: usize) -> Result<String, String> {
        if let Some((_, _, rule)) = self.refs.iter().find(|(t, p, _)| *t == self.tool && p == r) {
            return Ok(rule.clone());
        }
        let Some(target) = self.root.and_then(|root| pointer(root, r)) else {
            return self.no(path, format!("`$ref` {r:?}: only a schema inside the tool's own parameters is read (#/...), and this names none"));
        };
        let rule = format!("ref{}x{}", self.tool, self.refs.len());
        self.refs.push((self.tool, r.to_string(), rule.clone()));
        let body = self.value(target, r, depth + 1)?;
        self.rules.push(format!("{rule}: {body}"));
        Ok(rule)
    }

    /// What stands between the braces of an object of schema `s` (empty: nothing does).
    fn members(&mut self, s: &'a Value, path: &str, depth: usize) -> Result<String, String> {
        let mut props: Vec<(String, Option<&'a Value>)> = match s.get("properties") {
            None => Vec::new(),
            Some(Value::Object(o)) => o.iter().map(|(k, x)| (k.clone(), Some(x))).collect(),
            Some(_) => return self.no(path, "`properties` that is not an object"),
        };
        let required: Vec<&str> = match s.get("required") {
            None => Vec::new(),
            Some(Value::Array(a)) if a.iter().all(|k| k.as_str().is_some()) => a.iter().filter_map(Value::as_str).collect(),
            Some(_) => return self.no(path, "`required` that is not a list of keys"),
        };
        // (a key that is required and not listed: any value)
        for k in &required {
            if !props.iter().any(|p| p.0 == *k) {
                props.push((k.to_string(), None));
            }
        }
        let more = s.get("additionalProperties");
        if props.is_empty() {
            return match more {
                Some(Value::Bool(false)) => Ok(String::new()),
                None | Some(Value::Bool(true)) => {
                    self.any();
                    Ok("gbody".to_string())
                }
                Some(x) => {
                    let v = self.value(x, &format!("{path}/additionalProperties"), depth + 1)?;
                    self.any();
                    Ok(format!("(gkey \":\" {v} (\",\" gkey \":\" {v})*)?"))
                }
            };
        }
        if !matches!(more, None | Some(Value::Bool(false))) {
            return self.no(path, "`additionalProperties` beside listed `properties`: a key outside the listed ones could not be told from a listed one");
        }
        let props = sorted(props);
        let mut pairs = Vec::new();
        for (k, x) in &props {
            self.no_mark(&Value::from(k.as_str()), path)?;
            let key = match key_text(k, self.quote) {
                Ok(key) => lark_lit(&format!("{key}:"), self.ids),
                Err(why) => return self.no(path, why),
            };
            let v = match x {
                Some(x) => self.value(x, &format!("{path}/properties/{k}"), depth + 1)?,
                None => self.any(),
            };
            pairs.push((format!("{key} {v}"), required.contains(&k.as_str())));
        }
        // (the keys in their order: after the first that is written each next one follows a comma, a key that is not required or not; the first written is any up
        // to the first required one)
        let n = pairs.len();
        let stem = format!("obj{}", self.rules.len());
        let mut rest = vec![String::new(); n + 1];
        for i in (1..n).rev() {
            let (kv, req) = &pairs[i];
            let seg = if *req { format!("\",\" {kv}") } else { format!("(\",\" {kv})?") };
            let name = format!("{stem}r{i}");
            self.rules.push(format!("{name}: {seg} {}", rest[i + 1]).trim_end().to_string());
            rest[i] = name;
        }
        let last = pairs.iter().position(|p| p.1).unwrap_or(n - 1);
        let firsts: Vec<String> = (0..=last).map(|j| format!("{} {}", pairs[j].0, rest[j + 1]).trim_end().to_string()).collect();
        let all_optional = !pairs.iter().any(|p| p.1);
        Ok(format!("({}){}", firsts.join(" | "), if all_optional { "?" } else { "" }))
    }

    fn object(&mut self, s: &'a Value, path: &str, depth: usize) -> Result<String, String> {
        let body = self.members(s, path, depth)?;
        if body.is_empty() {
            return Ok("\"{}\"".to_string());
        }
        Ok(self.rule("obj", |name| format!("{name}: \"{{\" {body} \"}}\"")))
    }

    fn array(&mut self, s: &'a Value, path: &str, depth: usize) -> Result<String, String> {
        let bound = |me: &Self, k: &str| match s.get(k) {
            None => Ok(None),
            Some(x) => match x.as_u64() {
                Some(n) if n <= GBNF_MAX_REPEAT as u64 => Ok(Some(n)),
                _ => me.no(path, format!("`{k}` that is not a count up to {GBNF_MAX_REPEAT}")),
            },
        };
        let (min, max) = (bound(self, "minItems")?.unwrap_or(0), bound(self, "maxItems")?);
        if max.is_some_and(|m| min > m) {
            return self.no(path, "`minItems` above `maxItems`");
        }
        // (the items by their place, then the schema of every item after them: None where there is none)
        let (first, others): (&[Value], Option<&'a Value>) = match (s.get("prefixItems"), s.get("items")) {
            (Some(Value::Array(p)), items) => (p, items),
            (Some(_), _) => return self.no(path, "`prefixItems` that is not a list of schemas"),
            (None, Some(Value::Array(p))) => (p, s.get("additionalItems")),
            (None, items) => (&[], items),
        };
        let item = match others {
            Some(Value::Bool(false)) => None,
            Some(x) => Some(self.value(x, &format!("{path}/items"), depth + 1)?),
            None => Some(self.any()),
        };
        let kept = first.len().min(max.map_or(usize::MAX, |m| m as usize));
        let mut placed = Vec::new();
        for (i, x) in first.iter().take(kept).enumerate() {
            placed.push(self.value(x, &format!("{path}/prefixItems/{i}"), depth + 1)?);
        }
        let k = placed.len() as u64;
        let body = if placed.is_empty() {
            match &item {
                None if min > 0 => return self.no(path, "`minItems` of a list that takes no item"),
                None => String::new(),
                Some(_) if max == Some(0) => String::new(),
                Some(e) => {
                    let run = format!("{e} {}", repeat(e, min.saturating_sub(1), max.map(|m| m - 1))).trim_end().to_string();
                    if min == 0 {
                        format!("({run})?")
                    } else {
                        run
                    }
                }
            }
        } else {
            let whole = kept == first.len();
            let mut inner = match &item {
                Some(e) if whole => repeat(e, min.saturating_sub(k), max.map(|m| m - k)),
                _ if min > k => return self.no(path, "`minItems` above the items the list can hold"),
                _ => String::new(),
            };
            for (i, p) in placed.iter().enumerate().rev() {
                let part = format!("{}{p} {inner}", if i > 0 { "\",\" " } else { "" }).trim_end().to_string();
                inner = if (i as u64) >= min { format!("({part})?") } else { part };
            }
            inner
        };
        if body.is_empty() {
            return Ok("\"[]\"".to_string());
        }
        Ok(self.rule("arr", |name| format!("{name}: \"[\" {body} \"]\"")))
    }
}

/// The Lark grammar of a call in a function-call markup, from where `written` leaves it after its block's opening mark (`super::grammar_of`): each of `pick` (the
/// request's tools the call may be of) an alternative `LEAD NAME{...}CLOSE`, its arguments held to the tool's schema where `pinned` says so, else any keys and values
/// the syntax can write (the envelope alone). None where `written` is not how a call begins, or the quote mark is neither text nor one special token; an error in
/// words where a tool's name or schema cannot be written in the syntax.
#[allow(clippy::too_many_arguments)]
pub(super) fn grammar(
    pick: &[&Value],
    (close, lead, quote): (&str, &str, &str),
    written: &str,
    auto: bool,
    hold: Hold,
    pinned: &dyn Fn(&Value) -> bool,
) -> Result<Option<String>, String> {
    use Piece::{Rule, Text, Ws};
    let ids = hold.ids;
    let special_quote = ids.iter().any(|(n, _)| n == quote);
    if !special_quote && first_special(quote, ids).is_some() {
        return Ok(None);
    }
    let mut m = Maker { ids, quote, rules: Vec::new(), refs: Vec::new(), tool: 0, name: String::new(), root: None, any: false, text: false };
    let mut alts: Vec<Vec<Piece>> = Vec::new();
    for (i, t) in pick.iter().enumerate() {
        let Some(name) = name_of(t) else { return Ok(None) };
        let cannot =
            name.is_empty() || name.starts_with(lead) || name.contains(quote) || name.chars().any(|c| c.is_whitespace() || c.is_control() || "{}".contains(c));
        if cannot {
            return Err(format!(
                "the tool {name:?} cannot be called in this model's call syntax: a name there has no white space, no brace and no quote mark, and is not empty"
            ));
        }
        (m.tool, m.name) = (i, name.to_string());
        let params: Option<&Value> = t.get("function").and_then(|f| f.get("parameters")).filter(|p| matches!(p, Value::Object(_)));
        m.root = params;
        let body = match params {
            Some(p) if pinned(t) => {
                // (the arguments are one object: a schema that is not an object's is no schema of arguments)
                let object = match p.get("type") {
                    None => !["$ref", "anyOf", "oneOf", "allOf", "enum", "const", "items", "prefixItems"].into_iter().any(|k| p.get(k).is_some()),
                    Some(t) => t.as_str() == Some("object"),
                };
                if !object || p.get("nullable").and_then(Value::as_bool) == Some(true) {
                    return m.no("", "parameters that are not the schema of one object (`type: object` with its `properties`)");
                }
                if let Some((k, why)) = REFUSED.iter().find(|(k, _)| p.get(k).is_some()) {
                    return m.no("", format!("`{k}`: {why}"));
                }
                m.members(p, "", 0)?
            }
            _ => {
                m.any();
                "gbody".to_string()
            }
        };
        let rule = format!("args{i}");
        m.rules.push(format!("{rule}: {}", if body.is_empty() { "\"\"" } else { body.as_str() }));
        let mut alt = vec![Text(lead.to_string()), Text(name.to_string()), Text("{".to_string()), Rule(rule), Text(format!("}}{close}"))];
        if auto {
            alt.insert(0, Ws);
        }
        alts.push(alt);
    }
    let alts: Vec<String> = alts.iter().filter_map(|a| less(a, written)).map(|a| lark_of(&a, ids)).collect();
    if alts.is_empty() {
        return Ok(None);
    }
    if m.rules.len() > FUNC_MAX_RULES {
        return Err(format!(
            "the tools' schemas make more than {FUNC_MAX_RULES} rules of this model's call syntax: send fewer tools, or serve with --tool-strict off"
        ));
    }
    let mut rules = vec![format!("start: {}", alts.join(" | "))];
    rules.append(&mut m.rules);
    rules.push("ws: (\"\\n\" | \" \")*".to_string());
    if m.any {
        rules.extend(
            [
                "gval: gstr | gnum | \"true\" | \"false\" | \"null\" | \"{\" gbody \"}\" | \"[\" (gval (\",\" gval)*)? \"]\"",
                "gbody: (gkey \":\" gval (\",\" gkey \":\" gval)*)?",
                "gnum: %json{\"type\":\"number\"}",
            ]
            .map(str::to_string),
        );
        rules.push(format!("gkey: {BARE_KEY} | gstr"));
    }
    if m.text {
        // (a text: any characters up to the quote mark that closes it. Where the mark is a special token no text's characters are that token, but the reader reads
        // the reply's text, where the token is its characters: a text that spelled them would end there for the reader, so the grammar takes none that does)
        let q = lark_lit(quote, ids);
        if special_quote {
            let spelled: String = quote.chars().map(|c| if r"\.+*?()|[]{}^$/".contains(c) { format!("\\{c}") } else { c.to_string() }).collect();
            rules.push(format!("gstr: {q} GTEXT {q}"));
            rules.push(format!("GTEXT: /(?s:.*)/ & ~/(?s:.*){spelled}(?s:.*)/"));
        } else {
            // (the closing mark a suffix that stays in the lexeme, not a hidden stop the engine would be asked to take back: constrain.rs's text values)
            rules.push(format!("gstr: {q} gtext"));
            rules.push(format!("gtext[suffix={q}]: /(?s:.*)/"));
        }
    }
    Ok(Some(rules.join("\n")))
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::reader::{Reader, Turned};
    use crate::tools::Row;
    use glyd_gpu::json::{self, Value};

    const QUOTE: &str = "<|\"|>";

    fn tools(text: &str) -> Vec<Value> {
        json::parse(text).unwrap().as_array().unwrap().to_vec()
    }

    /// A vocabulary of the 256 bytes and the end token: a grammar is walked a byte at a time.
    fn bytes() -> Grammars {
        Grammars::new((0..=255u8).map(|b| vec![b]).chain([[&[TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat()]).collect(), &[256], 300).unwrap()
    }

    /// The bytes of `text` the grammar takes from its start, and whether it is whole there.
    fn takes(g: &Grammars, lark: &str, text: &str) -> (usize, bool) {
        let mut gram = g.compile(&Spec::Grammar(lark.to_string())).unwrap_or_else(|e| panic!("{e}\n{lark}")).start();
        for (i, &b) in text.as_bytes().iter().enumerate() {
            if !gram.allowed()[b as usize] {
                return (i, false);
            }
            gram.consume(b as u32);
        }
        (text.len(), gram.accepting())
    }

    /// What Gemma 4's reader makes of a reply, read in pieces of `n` characters.
    fn read(reply: &str, n: usize) -> String {
        let mut g = Turned::new(crate::tools::Turns::gemma(), false, false);
        let chars: Vec<char> = reply.chars().collect();
        let mut out = String::new();
        for c in chars.chunks(n.max(1)) {
            out.push_str(&g.feed(&c.iter().collect::<String>()));
        }
        out + &g.finish()
    }

    /// The call Gemma 4's reader reads from a reply that is one call (the same whatever the pieces it comes in): its name and its arguments.
    fn call_of(reply: &str) -> (String, Value) {
        let out = read(reply, 1000);
        for n in [1, 2, 3, 5, 7] {
            assert_eq!(read(reply, n), out, "pieces of {n}: {reply:?}");
        }
        let body = out.strip_prefix("<tool_call>\n").and_then(|b| b.strip_suffix("\n</tool_call>")).unwrap_or_else(|| panic!("{reply:?} read as {out:?}"));
        let v = json::parse(body).unwrap_or_else(|e| panic!("{body}: {e}"));
        (v.get("name").and_then(Value::as_str).unwrap().to_string(), v.get("arguments").unwrap().clone())
    }

    /// A JSON value with its objects' keys in order, as text: two values are the same where these are.
    fn canon(v: &Value) -> String {
        fn sort(v: &Value) -> Value {
            match v {
                Value::Array(a) => Value::Array(a.iter().map(sort).collect()),
                Value::Object(o) => {
                    let mut o: Vec<(String, Value)> = o.iter().map(|(k, x)| (k.clone(), sort(x))).collect();
                    o.sort_by(|a, b| a.0.cmp(&b.0));
                    Value::Object(o)
                }
                other => other.clone(),
            }
        }
        json::to_compact(&sort(v))
    }

    /// A random number below `n` (xorshift: the tests' own, the same on every machine).
    fn below(state: &mut u64, n: usize) -> usize {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        (*state % n.max(1) as u64) as usize
    }

    const WEATHER: &str = r##"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{
        "city":{"type":"string"},
        "days":{"type":"integer","minimum":1,"maximum":14},
        "Unit":{"enum":["c","f"]},
        "opts":{"type":"object","properties":{"hourly":{"type":"boolean"},"note":{"type":["string","null"]}},"required":["hourly"]},
        "tags":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":3},
        "at":{"type":"array","prefixItems":[{"type":"number"},{"type":"number"}],"items":false,"minItems":2},
        "when":{"anyOf":[{"type":"integer"},{"const":"now"}]},
        "wind speed":{"type":"number","nullable":true}},
        "required":["city","days"]}}},
        {"type":"function","function":{"name":"ping"}},
        {"type":"function","function":{"name":"stop","parameters":{"type":"object","properties":{},"additionalProperties":false}}}]"##;

    /// #560: Gemma 4's calls are held to their tools' schemas in its own syntax. From a call's opening mark the grammar takes a call of a function of the request with
    /// the arguments its schema allows (its keys in the order the template writes them, the required ones there, a text between the quote marks, a number in its
    /// bounds, one of an `enum`'s values, an object and a list by their own schemas) and refuses, at the byte where it goes wrong, a function the request has not, a
    /// key the schema has not, a required key left out, a value of another type, a number out of bounds and white space the template does not write. A forced call's
    /// grammar goes on from the opening the prompt ends with. The reader reads each call the grammar takes as the call it is.
    #[test]
    fn calls_in_a_syntax_of_their_own_are_held_to_their_schemas() {
        let (t, row, g) = (tools(WEATHER), Row::gemma_calls(), bytes());
        let auto = auto_grammar(&t, &row).unwrap();
        let good = [
            (r#"call:get_weather{city:<|"|>Paris<|"|>,days:3}"#, r#"{"city":"Paris","days":3}"#),
            (
                r#"call:get_weather{at:[48.85,2.35],city:<|"|>São Paulo, "Brazil" {x}<|"|>,days:14,opts:{hourly:true,note:null},tags:[<|"|>a<|"|>,<|"|><|"|>],Unit:<|"|>f<|"|>,when:<|"|>now<|"|>,<|"|>wind speed<|"|>:-1.5e3}"#,
                r#"{"at":[48.85,2.35],"city":"São Paulo, \"Brazil\" {x}","days":14,"opts":{"hourly":true,"note":null},"tags":["a",""],"Unit":"f","when":"now","wind speed":-1.5e3}"#,
            ),
            (
                r#"call:get_weather{city:<|"|><|"|>,days:1,opts:{hourly:false,note:<|"|>a<|"<|"|>},when:7,<|"|>wind speed<|"|>:null}"#,
                r#"{"city":"","days":1,"opts":{"hourly":false,"note":"a<|\""},"when":7,"wind speed":null}"#,
            ),
            // (no parameters named: any keys and values the syntax can write; an object closed with no keys: none)
            (r#"call:ping{}"#, "{}"),
            (r#"call:ping{a:1,b-c:{<|"|>d e<|"|>:[null,<|"|>x<|"|>,[],{}]},é:false}"#, r#"{"a":1,"b-c":{"d e":[null,"x",[],{}]},"é":false}"#),
            (r#"call:stop{}"#, "{}"),
        ];
        for (call, args) in good {
            let text = format!("{call}<tool_call|>");
            assert_eq!(takes(&g, &auto, &text), (text.len(), true), "{text}\n{auto}");
            // (white space after the mark, in the token that ended it, is the grammar's too)
            assert_eq!(takes(&g, &auto, &format!("\n{text}")), (text.len() + 1, true), "{text}");
            let (name, read) = call_of(&format!("<|tool_call>{text}"));
            assert_eq!((name.as_str(), canon(&read)), (&call[5..call.find('{').unwrap()], canon(&json::parse(args).unwrap())), "{call}");
            // (as the template writes the same call: `write_call`)
            assert_eq!(write_call(&name, &json::parse(args).unwrap(), "call:", QUOTE).unwrap(), call, "{args}");
        }
        // (where each goes wrong: the text the grammar takes, then what it does not)
        let bad = [
            ("call:get_", "t{", "a function the request has not"),
            ("call:get_weather{", "days:3}", "the first key in the template's order is required"),
            (r#"call:get_weather{city:<|"|>P<|"|>"#, "}", "a required key left out"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:"#, "<", "an integer is no text"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:"#, "0", "an integer under its minimum"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:1"#, "5", "an integer over its maximum"),
            (r#"call:get_weather{city:"#, "P", "a text without its quote marks"),
            (r#"call:get_weather{city:"#, " ", "white space the template does not write"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:3,"#, "zip", "a key the schema has not"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:3,opts:{"#, "}", "an object's required key"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:3,tags:["#, "]", "a list under its least length"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:3,tags:[<|"|>a<|"|>,<|"|>b<|"|>,<|"|>c<|"|>"#, ",", "a list over its greatest length"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:3,tags:[<|"|>a<|"|>],Unit:<|"|>"#, "k", "a value its enum has not"),
            (r#"call:get_weather{at:[1,2"#, ",", "a list of two places"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:3,when:<|"|>n"#, "e", "a const"),
            (r#"call:get_weather{city:<|"|>P<|"|>,days:3,Unit:<|"|>c<|"|>,"#, "opts", "keys out of the template's order"),
            ("call:stop{", "a", "a key of an object that takes none"),
            ("call:ping{a:1,", "}", "a comma and no key"),
            ("call:ping{a:", "x", "a bare word that is no value"),
        ];
        for (taken, not, what) in bad {
            assert_eq!(takes(&g, &auto, &format!("{taken}{not}")).0, taken.len(), "{what}: {taken}{not}\n{auto}");
        }
        // (forced calls: the prompt ends with the opening, the grammar goes on from it)
        let named = crate::tools::ToolChoice::Named("get_weather".into());
        let opening = row.forced(&named).unwrap();
        assert_eq!(opening, "<|tool_call>call:get_weather{");
        let forced = forced_grammar(&t, Some("get_weather"), &row, &opening).unwrap();
        let rest = r#"city:<|"|>Paris<|"|>,days:3}<tool_call|>"#;
        assert_eq!(takes(&g, &forced, rest), (rest.len(), true), "{forced}");
        assert_eq!(takes(&g, &forced, "days").0, 0, "the named function's own schema");
        assert_eq!(call_of(&format!("{opening}{rest}")).0, "get_weather");
        let opening = row.forced(&crate::tools::ToolChoice::Required).unwrap();
        assert_eq!(opening, "<|tool_call>call:");
        let forced = forced_grammar(&t, None, &row, &opening).unwrap();
        for rest in [r#"get_weather{city:<|"|>Paris<|"|>,days:3}<tool_call|>"#, "ping{}<tool_call|>", "stop{}<tool_call|>"] {
            assert_eq!(takes(&g, &forced, rest), (rest.len(), true), "{rest}\n{forced}");
        }
        assert_eq!((takes(&g, &forced, "call:").0, takes(&g, &forced, "get_t").0), (0, 4));
        // (a function the request has not, an opening that is not the row's: no grammar)
        assert!(forced_grammar(&t, Some("other"), &row, "<|tool_call>call:other{").is_none() && forced_grammar(&t, None, &row, "<tool_call>").is_none());
    }

    /// `--tool-strict function` (`Hold::free`): the envelope alone, the call's marks and a function of the request, with any arguments the syntax can write, which
    /// the reader reads; a tool that says `"strict": true` follows its schema still, and a schema is not read where it is not held (one that could not be written
    /// refuses nothing).
    #[test]
    fn the_envelope_of_a_call_in_a_syntax_of_its_own() {
        let (row, g) = (Row::gemma_calls(), bytes());
        let tool = |extra: &str| {
            tools(&format!(
                r#"[{{"type":"function","function":{{"name":"get_weather"{extra},"parameters":{{"type":"object","properties":{{"city":{{"type":"string","pattern":"^[A-Z]"}},"days":{{"type":"integer"}}}},"required":["city"]}}}}}}]"#
            ))
        };
        let free = Hold { ids: &[], free: true };
        let envelope = auto_grammar_with(&tool(""), &row, free).unwrap();
        let call = r#"call:get_weather{town:<|"|>Paris<|"|>,days:<|"|>three<|"|>,n:[1,{deep:true}]}<tool_call|>"#;
        assert_eq!(takes(&g, &envelope, call), (call.len(), true), "{envelope}");
        assert_eq!(takes(&g, &envelope, "call:get_t").0, "call:get_".len(), "a function the request has not");
        assert_eq!(canon(&call_of(&format!("<|tool_call>{call}")).1), r#"{"days":"three","n":[1,{"deep":true}],"town":"Paris"}"#);
        // (the tool says strict: its schema is read, and what it cannot be held to is said)
        let why = try_auto_grammar(&tool(r#","strict":true"#), &row, free).unwrap_err();
        assert!(why.contains("get_weather") && why.contains("`pattern`") && why.contains("/properties/city"), "{why}");
        assert_eq!(try_auto_grammar(&tool(""), &row, Hold::default()).unwrap_err(), why);
    }

    /// The marks that are special tokens of the model's (Gemma 4's own tokenizer has its call's marks and its quote mark so) are written as their tokens: the same
    /// characters as text open and close nothing, and a text may not spell the quote mark's characters, since the reader reads the reply's text, where they would
    /// close the text.
    #[test]
    fn marks_that_are_special_tokens_in_a_syntax_of_its_own() {
        let t = tools(WEATHER);
        let row = Row::gemma_calls();
        let marks = ["<|tool_call>", "<tool_call|>", QUOTE, "<|end|>"];
        let special = |n: &str| [&[TokTrie::SPECIAL_TOKEN_MARKER][..], n.as_bytes()].concat();
        let g = Grammars::new((0..=255u8).map(|b| vec![b]).chain(marks.iter().map(|m| special(m))).collect(), &[259], 300).unwrap();
        let ids: Vec<(String, u32)> = marks[..3].iter().enumerate().map(|(i, m)| (m.to_string(), 256 + i as u32)).collect();
        let lark = auto_grammar_with(&t, &row, Hold { ids: &ids, free: false }).unwrap();
        assert!(lark.contains("<[257]>") && lark.contains("<[258]>") && !lark.contains("\"<|\\\"|>\"") && !lark.contains("<tool_call|>\""), "{lark}");
        let c = g.compile(&Spec::Grammar(lark.clone())).unwrap_or_else(|e| panic!("{e}\n{lark}"));
        // (a reply as tokens: its text a byte each, `Q` the quote mark's token, `C` the closing mark's)
        let toks = |text: &str| -> Vec<u32> {
            text.bytes()
                .map(|b| {
                    if b == b'Q' {
                        258
                    } else if b == b'C' {
                        257
                    } else {
                        u32::from(b)
                    }
                })
                .collect()
        };
        let walk = |text: &str| {
            let mut gram = c.start();
            for (i, tok) in toks(text).into_iter().enumerate() {
                if !gram.allowed()[tok as usize] {
                    return (i, false);
                }
                gram.consume(tok);
            }
            (text.len(), gram.accepting())
        };
        let call = "call:get_weather{city:Qa <|\"| b <tool_call|> }Q,days:3}C";
        assert_eq!(walk(call), (call.len(), true), "{lark}");
        assert_eq!(walk("call:get_weather{city:<").0, "call:get_weather{city:".len(), "the quote mark's characters open no text");
        assert_eq!(walk("call:get_weather{city:Qa<|\"|>").0, "call:get_weather{city:Qa<|\"|".len(), "a text does not spell the quote mark");
        assert_eq!(walk("call:get_weather{city:QaQ,days:3}<").0, "call:get_weather{city:QaQ,days:3}".len(), "the closing mark's characters close nothing");
        // (a text the schema spells out that holds one of the marks would be written as that token: refused)
        let marked = tools(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"enum":["a<tool_call|>b"]}}}}}]"#);
        let why = try_auto_grammar(&marked, &row, Hold { ids: &ids, free: false }).unwrap_err();
        assert!(why.contains("a token of its own") && try_auto_grammar(&marked, &row, Hold::default()).unwrap().is_some(), "{why}");
        // (the reader reads the same reply's text)
        let text = call.replace('Q', QUOTE).replace('C', "<tool_call|>");
        assert_eq!(canon(&call_of(&format!("<|tool_call>{text}")).1), r#"{"city":"a <|\"| b <tool_call|> }","days":3}"#);
    }

    /// What the syntax cannot hold is refused in words that name the tool, the keyword and where it is, never left out; and a schema nested past the grammars' depth,
    /// or of more rules than a request may make, is refused too. `format` is JSON Schema's annotation and refuses nothing.
    #[test]
    fn a_schema_the_syntax_cannot_hold_is_refused_in_words() {
        let row = Row::gemma_calls();
        let of = |params: &str| {
            try_auto_grammar(&tools(&format!(r#"[{{"type":"function","function":{{"name":"f","parameters":{params}}}}}]"#)), &row, Hold::default())
        };
        let prop = |schema: &str| of(&format!(r#"{{"type":"object","properties":{{"x":{schema}}}}}"#));
        for (schema, word) in [
            (r#"{"type":"string","pattern":"^a"}"#, "`pattern`"),
            (r#"{"type":"string","maxLength":3}"#, "`maxLength`"),
            (r#"{"type":"string","minLength":1}"#, "`minLength`"),
            (r#"{"type":"array","uniqueItems":true}"#, "`uniqueItems`"),
            (r#"{"type":"array","contains":{"type":"integer"}}"#, "`contains`"),
            (r#"{"type":"object","patternProperties":{"^a":{}}}"#, "`patternProperties`"),
            (r#"{"type":"object","propertyNames":{"pattern":"^a"}}"#, "`propertyNames`"),
            (r#"{"type":"object","minProperties":1}"#, "`minProperties`"),
            (r#"{"type":"object","properties":{"a":{}},"additionalProperties":true}"#, "`additionalProperties` beside listed `properties`"),
            (r#"{"not":{"type":"null"}}"#, "`not`"),
            (r#"{"if":{"type":"integer"},"then":{"minimum":1}}"#, "`if`"),
            (r#"{"allOf":[{"type":"integer"},{"minimum":1}]}"#, "`allOf` of several"),
            (r#"{"oneOf":[{"type":"integer"},{"type":"number"}]}"#, "`oneOf`"),
            (r#"{"anyOf":[{"type":"integer"}],"type":"integer"}"#, "`anyOf` beside `type`"),
            (r##"{"$ref":"#/$defs/missing"}"##, "`$ref`"),
            (r#"{"$ref":"https://example.com/schema.json"}"#, "`$ref`"),
            (r#"{"type":"date"}"#, "the type \"date\""),
            (r#"{"minimum":1}"#, "`minimum` with no `type`"),
            (r#"{"type":"string","enum":[1,2]}"#, "`enum` with no value"),
            (r#"{"enum":["a<|\"|>b"]}"#, "holds the quote mark"),
            (r#"{"type":"array","minItems":3,"maxItems":2}"#, "`minItems` above `maxItems`"),
            (r#"{"type":"array","maxItems":100000}"#, "`maxItems`"),
            ("false", "takes no value"),
        ] {
            let why = prop(schema).unwrap_err();
            assert!(
                why.contains("the tool f cannot be held") && why.contains(word) && why.contains("/properties/x") && why.contains("--tool-strict off"),
                "{schema}: {why}"
            );
        }
        for (params, word) in [
            (r#"{"type":"array"}"#, "not the schema of one object"),
            (r#"{"anyOf":[{"type":"object"}]}"#, "not the schema of one object"),
            (r#"{"type":"object","properties":{"a<|\"|>b":{}}}"#, "holds the quote mark"),
            (r#"{"type":"object","minProperties":1}"#, "`minProperties`"),
        ] {
            let why = of(params).unwrap_err();
            assert!(why.contains(word) && why.contains("at the parameters"), "{params}: {why}");
        }
        // (a name the syntax cannot write)
        for name in ["a b", "a{b", "", "call:x"] {
            let t = tools(&format!(r#"[{{"type":"function","function":{{"name":{}}}}}]"#, json::to_compact(&Value::from(name))));
            assert!(try_auto_grammar(&t, &row, Hold { ids: &[], free: true }).unwrap_err().contains("cannot be called"), "{name:?}");
        }
        // (annotations, and `format`, which JSON Schema makes one)
        assert!(prop(r#"{"type":"string","format":"date","description":"a day","title":"Day","default":"x","examples":["y"],"minLength":0}"#)
            .unwrap()
            .is_some());
        // (the depth: lists in one another down to the grammars' depth are written, a schema deeper is refused; a schema that names itself is as deep as its text)
        let nested = |n: usize| prop(&(0..n).fold(r#"{"type":"integer"}"#.to_string(), |inner, _| format!(r#"{{"type":"array","items":{inner}}}"#)));
        assert!(nested(GBNF_MAX_DEPTH - 1).unwrap().is_some());
        let why = nested(GBNF_MAX_DEPTH).unwrap_err();
        assert!(why.contains(&format!("nested more than {GBNF_MAX_DEPTH} deep")), "{why}");
        // (the size: more rules than a request may make)
        let wide: Vec<String> = (0..FUNC_MAX_RULES).map(|i| format!(r#""k{i}":{{"type":"object","properties":{{"a":{{"type":"integer"}}}}}}"#)).collect();
        let why = of(&format!(r#"{{"type":"object","properties":{{{}}}}}"#, wide.join(","))).unwrap_err();
        assert!(why.contains(&format!("more than {FUNC_MAX_RULES}")), "{why}");
    }

    /// A schema that names itself (`$ref` into the tool's own parameters) is a rule that names itself: a tree of any depth is taken, each node held to the schema.
    #[test]
    fn a_schema_that_names_itself_is_a_rule_that_does() {
        let t = tools(
            r##"[{"type":"function","function":{"name":"plant","parameters":{"type":"object","properties":{"root":{"$ref":"#/$defs/node"}},"required":["root"],
            "$defs":{"node":{"type":"object","properties":{"name":{"type":"string"},"kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},"required":["name"]}}}}}]"##,
        );
        let (row, g) = (Row::gemma_calls(), bytes());
        let lark = auto_grammar(&t, &row).unwrap();
        let call = r#"call:plant{root:{kids:[{name:<|"|>a<|"|>},{kids:[{kids:[],name:<|"|>c<|"|>}],name:<|"|>b<|"|>}],name:<|"|>r<|"|>}}<tool_call|>"#;
        assert_eq!(takes(&g, &lark, call), (call.len(), true), "{lark}");
        let stop = r#"call:plant{root:{kids:[{"#;
        assert_eq!(takes(&g, &lark, &format!("{stop}}}")).0, stop.len(), "a node without its name");
        assert_eq!(
            canon(&call_of(&format!("<|tool_call>{call}")).1),
            r#"{"root":{"kids":[{"name":"a"},{"kids":[{"kids":[],"name":"c"}],"name":"b"}],"name":"r"}}"#
        );
    }

    /// A random JSON value: texts with what the syntax and JSON treat specially (never the quote mark whole), numbers as JSON writes them, keys bare and not.
    fn random_value(state: &mut u64, depth: usize) -> Value {
        const TEXTS: [&str; 14] = [
            "",
            "Paris",
            "a b",
            "say \"hi\"",
            "back\\slash",
            "line\nbreak\ttab",
            "<|\"|",
            "<|",
            "a<|\"<|\"",
            "{x:[1,2]},",
            "<tool_call|>",
            "é ü 漢字 🙂",
            "\u{1}\u{7f}",
            "call:f{",
        ];
        const KEYS: [&str; 12] = ["a", "city_name", "9lives", "a-b", "x.y", "ключ", "with space", "", "a:b", "q\"uote", "<tag", "tab\tkey"];
        const NUMBERS: [&str; 8] = ["0", "-0", "7", "-12", "3.25", "1e5", "-2.5E-3", "123456789012345678901234567890"];
        match below(state, if depth >= 3 { 5 } else { 7 }) {
            0 => Value::Null,
            1 => Value::Bool(below(state, 2) == 0),
            2 => Value::Number(NUMBERS[below(state, NUMBERS.len())].to_string()),
            3 | 4 => Value::String(TEXTS[below(state, TEXTS.len())].to_string()),
            5 => Value::Array((0..below(state, 4)).map(|_| random_value(state, depth + 1)).collect()),
            _ => {
                let mut o: Vec<(String, Value)> = Vec::new();
                for _ in 0..below(state, 4) {
                    let k = KEYS[below(state, KEYS.len())];
                    if !o.iter().any(|p| p.0 == k) {
                        o.push((k.to_string(), random_value(state, depth + 1)));
                    }
                }
                Value::Object(o)
            }
        }
    }

    /// The round trip, by random calls: any arguments written in the syntax as the template writes them (`write_call`) are a call the grammar takes whole (the
    /// envelope's, which takes any keys and values) and the reader reads back as the same function and the same arguments, in pieces of any size.
    #[test]
    fn any_call_written_in_the_syntax_is_taken_and_read_back_the_same() {
        let (row, g) = (Row::gemma_calls(), bytes());
        let t = tools(r#"[{"type":"function","function":{"name":"f"}},{"type":"function","function":{"name":"get.it-now"}}]"#);
        let lark = auto_grammar(&t, &row).unwrap();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..400 {
            let name = if round % 2 == 0 { "f" } else { "get.it-now" };
            let args = match random_value(&mut state, 0) {
                o @ Value::Object(_) => o,
                other => Value::Object(vec![("v".to_string(), other)]),
            };
            let call = format!("{}<tool_call|>", write_call(name, &args, "call:", QUOTE).unwrap());
            assert_eq!(takes(&g, &lark, &call), (call.len(), true), "round {round}: {call}");
            let (read_name, read_args) = call_of(&format!("<|tool_call>{call}"));
            assert_eq!((read_name.as_str(), canon(&read_args)), (name, canon(&args)), "round {round}: {call}");
        }
        // (a text with the quote mark in it has no way to be written, and is said)
        assert!(write_value(&Value::from("a<|\"|>b"), QUOTE).unwrap_err().contains("quote mark"));
    }

    /// Whether `v` is a value of `schema`, for the keywords the grammar writes (`root`: the tool's parameters, for a `$ref`): the tests' own check, apart from the
    /// grammar, of what the grammar let a walk write.
    fn valid(v: &Value, schema: &Value, root: &Value) -> bool {
        if let Some(r) = schema.get("$ref").and_then(Value::as_str) {
            return super::pointer(root, r).is_some_and(|s| valid(v, s, root));
        }
        if let Some(Value::Array(any)) = schema.get("anyOf") {
            return any.iter().any(|s| valid(v, s, root));
        }
        if *v == Value::Null && schema.get("nullable").and_then(Value::as_bool) == Some(true) {
            return true;
        }
        let types: Vec<&str> = match schema.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if !types.is_empty() && !types.iter().any(|t| super::is_type(v, t)) {
            return false;
        }
        if let Some(c) = schema.get("const") {
            return canon(v) == canon(c);
        }
        if let Some(Value::Array(e)) = schema.get("enum") {
            return e.iter().any(|x| canon(x) == canon(v));
        }
        let num = |k: &str| schema.get(k).and_then(|x| json::to_compact(x).parse::<f64>().ok());
        match v {
            Value::Number(n) => {
                let x: f64 = n.parse().unwrap();
                num("minimum").is_none_or(|m| x >= m) && num("maximum").is_none_or(|m| x <= m)
            }
            Value::Array(a) => {
                let n = a.len() as u64;
                let first: &[Value] = schema.get("prefixItems").and_then(Value::as_array).unwrap_or(&[]);
                schema.get("minItems").and_then(Value::as_u64).is_none_or(|m| n >= m)
                    && schema.get("maxItems").and_then(Value::as_u64).is_none_or(|m| n <= m)
                    && a.iter().enumerate().all(|(i, x)| match (first.get(i), schema.get("items")) {
                        (Some(s), _) => valid(x, s, root),
                        (None, Some(Value::Bool(false))) => false,
                        (None, Some(s)) => valid(x, s, root),
                        (None, None) => true,
                    })
            }
            Value::Object(o) => {
                let props: &[(String, Value)] = schema.get("properties").and_then(Value::as_object).unwrap_or(&[]);
                let required = schema.get("required").and_then(Value::as_array).unwrap_or(&[]);
                required.iter().all(|k| v.get(k.as_str().unwrap()).is_some())
                    && o.iter().enumerate().all(|(i, (k, x))| {
                        !o[..i].iter().any(|p| p.0 == *k)
                            && match (props.iter().find(|p| p.0 == *k), schema.get("additionalProperties")) {
                                (Some((_, s)), _) => valid(x, s, root),
                                (None, Some(s @ Value::Object(_))) => valid(x, s, root),
                                (None, _) => props.is_empty() && schema.get("additionalProperties") != Some(&Value::Bool(false)),
                            }
                    })
            }
            _ => true,
        }
    }

    /// The round trip the other way, by random walks through the grammar: at each step a token the mask allows, chosen at random and then, once the call has some
    /// length, the one that ends it soonest. Whatever a walk writes, the reader reads as one whole call of a function of the request, its arguments JSON that is
    /// valid against the tool's schema (the tests' own check: `valid`), and the call written again in the syntax is the walk's text: nothing the grammar lets a
    /// model write is lost or changed by the reader. The marks are special tokens here, as Gemma 4's tokenizer has them.
    #[test]
    fn whatever_the_grammar_lets_a_model_write_the_reader_reads_as_that_call() {
        const SCHEMA: &str = r##"[{"type":"function","function":{"name":"book","parameters":{"type":"object","properties":{
            "who":{"type":"string"},
            "n":{"type":"integer","minimum":-5,"maximum":40},
            "price":{"type":["number","null"]},
            "ok":{"type":"boolean"},
            "kind":{"enum":["a","b c",3,null,true,["x",1],{"k":"v"}]},
            "seat":{"anyOf":[{"type":"integer"},{"type":"string"},{"const":"any"}]},
            "tags":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":3},
            "at":{"type":"array","prefixItems":[{"type":"number"},{"type":"boolean"}],"items":{"type":"null"},"maxItems":4},
            "more":{"type":"object","properties":{"deep":{"$ref":"#/$defs/node"},"z":{"type":"number","nullable":true}},"required":["z"]},
            "map":{"type":"object","additionalProperties":{"type":"integer"}},
            "free":{},
            "the key":{"type":"string"}},
            "required":["n","who"],
            "$defs":{"node":{"type":"object","properties":{"name":{"type":"string"},"kids":{"type":"array","items":{"$ref":"#/$defs/node"},"maxItems":2}},"required":["name"]}}}}},
            {"type":"function","function":{"name":"noop","parameters":{"type":"object","properties":{}}}}]"##;
        let t = tools(SCHEMA);
        let row = Row::gemma_calls();
        let marks = ["<|tool_call>", "<tool_call|>", QUOTE, "<|end|>"];
        let special = |n: &str| [&[TokTrie::SPECIAL_TOKEN_MARKER][..], n.as_bytes()].concat();
        let g = Grammars::new((0..=255u8).map(|b| vec![b]).chain(marks.iter().map(|m| special(m))).collect(), &[259], 300).unwrap();
        let ids: Vec<(String, u32)> = marks[..3].iter().enumerate().map(|(i, m)| (m.to_string(), 256 + i as u32)).collect();
        let lark = auto_grammar_with(&t, &row, Hold { ids: &ids, free: false }).unwrap();
        let c = g.compile(&Spec::Grammar(lark.clone())).unwrap_or_else(|e| panic!("{e}\n{lark}"));
        let (close, quote) = (257usize, 258usize);
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let (mut calls, mut longest, mut exact) = (std::collections::BTreeMap::<String, usize>::new(), 0, 0);
        for round in 0..300 {
            let mut gram = c.start();
            let mut text: Vec<u8> = Vec::new();
            let mut steps = 0;
            while !gram.accepting() {
                steps += 1;
                assert!(steps < 4000, "round {round}: a walk without an end: {}", String::from_utf8_lossy(&text));
                let allowed = gram.allowed();
                let open: Vec<usize> = (0..259).filter(|&i| allowed[i]).collect();
                assert!(!open.is_empty(), "round {round}: no token is allowed after {}", String::from_utf8_lossy(&text));
                // (the walk's wish: at random among what is allowed, text's printable characters before its other bytes; then what ends the call soonest)
                let ending = [close, quote, b'}' as usize, b']' as usize, b',' as usize].into_iter().find(|i| allowed[*i]);
                let printable: Vec<usize> = open.iter().copied().filter(|&i| (32..127).contains(&i) || i >= 256).collect();
                let tok = match ending {
                    Some(e) if steps > 30 + round % 60 => e,
                    Some(q) if q == quote && below(&mut state, 6) == 0 => q,
                    _ if !printable.is_empty() && below(&mut state, 8) > 0 => printable[below(&mut state, printable.len())],
                    _ => open[below(&mut state, open.len())],
                };
                gram.consume(tok as u32);
                match tok {
                    256..=258 => text.extend_from_slice(marks[tok - 256].as_bytes()),
                    b => text.push(b as u8),
                }
            }
            let text = String::from_utf8(text).unwrap_or_else(|e| panic!("round {round}: a walk that is not text: {e}"));
            longest = longest.max(text.len());
            let (name, args) = call_of(&format!("<|tool_call>{text}"));
            let tool =
                t.iter().find(|x| name_of(x) == Some(name.as_str())).unwrap_or_else(|| panic!("round {round}: {name:?} is no tool of the request: {text}"));
            let schema = tool.get("function").and_then(|f| f.get("parameters")).unwrap();
            assert!(valid(&args, schema, schema), "round {round}: {} is not the schema's: {text}", json::to_compact(&args));
            // (written again as the template writes it: the walk's own text, but where the schema names no keys (`noop`, `free`, `map`), which a walk may write in
            // another order, or between the quote marks where the template writes them bare)
            if name == "book" && args.get("free").is_none() && args.get("map").is_none() {
                exact += 1;
                assert_eq!(format!("{}<tool_call|>", write_call(&name, &args, "call:", QUOTE).unwrap()), text.trim_start(), "round {round}");
            }
            *calls.entry(name).or_default() += 1;
        }
        assert!(calls.len() == 2 && longest > 80 && exact > 20, "{calls:?}, the longest {longest}, {exact} written again the same");
    }
}
