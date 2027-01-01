//! JSON as people write it: with comments, commas after the last member, and an order of their own. A value is put into such a file, or taken out of it, and every other word of it stays letter
//! for letter (the settings of a person's tools, src/connect/files.rs, and the tool servers of Glyd Code's agent, src/code/tool_servers.rs).

use serde_json::{json, Value};

/// A place in a JSON file: a member by its name, or the one element of a list whose member has a value.
#[derive(Clone, Copy)]
pub(crate) enum Step<'a> {
    Key(&'a str),
    With(&'a str, &'a str),
}
pub(crate) use Step::{Key, With};

/// The members of an object or the elements of a list, each as (its key, where its value begins and ends), and where the bracket that closes it is.
struct Inside {
    parts: Vec<(String, usize, usize)>,
    end: usize,
}

/// The next place at or after `i` that is neither white space nor a comment.
fn next(b: &[u8], mut i: usize) -> usize {
    loop {
        match b.get(i) {
            Some(b' ' | b'\t' | b'\r' | b'\n') => i += 1,
            Some(b'/') if b.get(i + 1) == Some(&b'/') => i = b[i..].iter().position(|c| *c == b'\n').map_or(b.len(), |n| i + n),
            Some(b'/') if b.get(i + 1) == Some(&b'*') => i = b[i + 2..].windows(2).position(|w| w == b"*/").map_or(b.len(), |n| i + n + 4),
            _ => return i,
        }
    }
}

/// Where the value that begins at `i` ends.
fn end_of(b: &[u8], i: usize) -> Option<usize> {
    match b.get(i)? {
        b'"' => {
            let mut j = i + 1;
            while *b.get(j)? != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            Some(j + 1)
        }
        b'{' | b'[' => inside(b, i).map(|x| x.end + 1),
        _ => Some(b[i..].iter().position(|c| b",]}/ \t\r\n".contains(c)).map_or(b.len(), |n| i + n)).filter(|e| *e > i),
    }
}

/// What the object or list that begins at `i` holds. `None`: it is not one, or it is broken.
fn inside(b: &[u8], i: usize) -> Option<Inside> {
    let close = match b.get(i)? {
        b'{' => b'}',
        b'[' => b']',
        _ => return None,
    };
    let (mut parts, mut j) = (Vec::new(), next(b, i + 1));
    while *b.get(j)? != close {
        let mut key = String::new();
        if close == b'}' {
            let e = end_of(b, j).filter(|_| b[j] == b'"')?;
            key = serde_json::from_slice(&b[j..e]).ok()?;
            j = next(b, e);
            if *b.get(j)? != b':' {
                return None;
            }
            j = next(b, j + 1);
        }
        let e = end_of(b, j)?;
        parts.push((key, j, e));
        j = next(b, e);
        match b.get(j)? {
            b',' => j = next(b, j + 1),
            c if *c == close => {}
            _ => return None,
        }
    }
    Some(Inside { parts, end: j })
}

/// `text` read as JSON with comments and commas after the last member; nothing at all is an empty object.
pub(crate) fn read(text: &str) -> Result<Value, String> {
    fn value(b: &[u8], i: usize) -> Option<Value> {
        match b.get(i)? {
            b'{' => inside(b, i)?.parts.into_iter().map(|(k, at, _)| Some((k, value(b, at)?))).collect::<Option<serde_json::Map<_, _>>>().map(Value::Object),
            b'[' => inside(b, i)?.parts.into_iter().map(|(_, at, _)| value(b, at)).collect::<Option<Vec<_>>>().map(Value::Array),
            _ => serde_json::from_slice(&b[i..end_of(b, i)?]).ok(),
        }
    }
    let b = text.trim_start_matches('\u{feff}').as_bytes();
    let i = next(b, 0);
    if i >= b.len() {
        return Ok(json!({}));
    }
    let whole = end_of(b, i).is_some_and(|e| next(b, e) >= b.len());
    value(b, i).filter(|v| whole && v.is_object()).ok_or_else(|| "it cannot be read as JSON: mend it first".to_string())
}

/// `v` as indented JSON whose first line stands `depth` steps in.
pub(crate) fn pretty(v: &Value, depth: usize) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default().replace('\n', &format!("\n{}", "  ".repeat(depth)))
}

/// Whether the part of an object or a list with this key, whose value begins at `s`, is the one that `step` means.
fn is_at(b: &[u8], step: &Step, key: &str, s: usize) -> bool {
    match step {
        Key(name) => key == *name,
        With(name, is) => {
            inside(b, s).is_some_and(|o| o.parts.iter().any(|(n, s, e)| n == name && serde_json::from_slice::<Value>(&b[*s..*e]).ok() == Some(json!(is))))
        }
    }
}

/// `text` with `value` at `path`: what is there is replaced, what is not is added as the last of its place, and all the rest stays letter for letter. The result
/// is read again and compared with the change made to the values themselves: a text that does not come out as that is not given back.
pub(crate) fn put(text: &str, path: &[Step], value: &Value) -> Result<String, String> {
    let mut want = read(text)?;
    set(&mut want, path, value)?;
    let mut out = if next(text.as_bytes(), 0) >= text.len() { format!("{text}{{}}\n") } else { text.to_string() };
    let (mut at, mut k) = (next(out.trim_start_matches('\u{feff}').as_bytes(), 0) + if out.starts_with('\u{feff}') { 3 } else { 0 }, 0);
    let broken = || "it cannot be read as JSON: mend it first".to_string();
    let (from, to, new) = loop {
        let b = out.as_bytes();
        let here = inside(b, at).ok_or_else(broken)?;
        let found = here.parts.iter().find(|(key, s, _)| is_at(b, &path[k], key, *s));
        match found {
            Some((_, s, e)) if k + 1 == path.len() => break (*s, *e, pretty(value, k + 1)),
            Some((_, s, _)) => (at, k) = (*s, k + 1),
            None => {
                // (the rest of the path is new: its members around the value)
                let rest = path[k + 1..].iter().rev().fold(value.clone(), |v, s| match s {
                    Key(name) => json!({(*name): v}),
                    With(..) => json!([v]),
                });
                let word = match path[k] {
                    Key(name) => format!("{}: {}", json!(name), pretty(&rest, k + 1)),
                    With(..) => pretty(&rest, k + 1),
                };
                let (inner, outer) = ("  ".repeat(k + 1), "  ".repeat(k));
                break match here.parts.last() {
                    None => (at + 1, here.end, format!("\n{inner}{word}\n{outer}")),
                    Some((_, _, e)) => {
                        // (after a comma that is there already, else with one; and after what the person says of the member before it on its line)
                        let c = next(b, *e);
                        let (comma, after) = if b[c] == b',' { ("", c + 1) } else { (",", *e) };
                        let line = b[after..here.end].iter().position(|c| b"\r\n".contains(c)).map(|n| after + n);
                        let to = line.filter(|l| next(b, after) >= *l).unwrap_or(after);
                        (*e, to, format!("{}{comma}{}\n{inner}{word}", &out[*e..after], &out[after..to]))
                    }
                };
            }
        }
    };
    out.replace_range(from..to, &new);
    match read(&out) {
        Ok(got) if got == want => Ok(out),
        _ => Err("Glyd's lines cannot be put into it as it is written".into()),
    }
}

/// `text` without what is at `path`, and without the objects and lists around it that hold nothing then; all the rest stays letter for letter. Where nothing is there, `text`.
/// The result is read again and compared, as `put`'s is.
pub(crate) fn cut(text: &str, path: &[Step]) -> Result<String, String> {
    let broken = || "it cannot be read as JSON: mend it first".to_string();
    let mut want = read(text)?;
    let depth = unset(&mut want, path);
    if depth == 0 {
        return Ok(text.to_string());
    }
    let mut out = text.to_string();
    let b = text.as_bytes();
    let mut at = next(text.trim_start_matches('\u{feff}').as_bytes(), 0) + if text.starts_with('\u{feff}') { 3 } else { 0 };
    for (k, step) in path[..depth].iter().enumerate() {
        let here = inside(b, at).ok_or_else(broken)?;
        let i = here.parts.iter().position(|(key, s, _)| is_at(b, step, key, *s)).ok_or_else(broken)?;
        let (_, s, e) = here.parts[i];
        if k + 1 < depth {
            at = s;
            continue;
        }
        // (from its key: after the comma before it, or after the bracket)
        let before = i.checked_sub(1).map(|j| here.parts[j].2);
        let comma = before.map(|e| next(b, e));
        let from = next(b, comma.map_or(at, |c| c) + 1);
        let after = next(b, e);
        let (mut from, mut to) = match (b[after] == b',', comma) {
            (true, _) => (from, after + 1),
            // (the last one: the comma before it goes too, where it is all there is between the two)
            (false, Some(c)) if text[c + 1..from].trim().is_empty() => (c, e),
            (false, _) => (from, e),
        };
        // (its line goes with it where nothing else is on it)
        let line = text[..from].rfind('\n').map_or(0, |n| n + 1);
        let end = text[to..].find('\n').map_or(text.len(), |n| to + n + 1);
        if text[line..from].trim().is_empty() && text[to..end].trim().is_empty() && b[from] != b',' {
            (from, to) = (line, end);
        }
        out.replace_range(from..to, "");
    }
    match read(&out) {
        Ok(got) if got == want => Ok(out),
        _ => Err("Glyd's lines cannot be taken out of it as it is written".into()),
    }
}

/// `cut` on the values themselves: how much of `path` it is whose last step goes. 0: nothing is there.
fn unset(v: &mut Value, path: &[Step]) -> usize {
    let Some((step, rest)) = path.split_first() else { return 0 };
    let below = |v: &mut Value| if rest.is_empty() { 0 } else { unset(v, rest) };
    // (what is above goes too where it held nothing else)
    let empty = |v: &Value| v.as_object().is_some_and(|o| o.is_empty()) || v.as_array().is_some_and(|l| l.is_empty());
    match step {
        Key(name) => {
            let Some(one) = v.get_mut(*name) else { return 0 };
            let n = below(one);
            if !rest.is_empty() && !(n == 1 && empty(one)) {
                return if n == 0 { 0 } else { n + 1 };
            }
            v.as_object_mut().and_then(|o| o.remove(*name));
        }
        With(name, is) => {
            let Some(l) = v.as_array_mut() else { return 0 };
            let Some(i) = l.iter().position(|x| x[*name] == *is) else { return 0 };
            let n = below(&mut l[i]);
            if !rest.is_empty() && !(n == 1 && empty(&l[i])) {
                return if n == 0 { 0 } else { n + 1 };
            }
            l.remove(i);
        }
    }
    1
}

/// `put` on the values themselves.
fn set(v: &mut Value, path: &[Step], value: &Value) -> Result<(), String> {
    let Some(step) = path.first() else {
        *v = value.clone();
        return Ok(());
    };
    match step {
        Key(name) => {
            let o = v.as_object_mut().ok_or_else(|| format!("what holds \"{name}\" in it is not an object"))?;
            set(o.entry(*name).or_insert(if matches!(path.get(1), Some(With(..))) { json!([]) } else { json!({}) }), &path[1..], value)
        }
        With(name, is) => {
            let l = v.as_array_mut().ok_or("a list was expected in it, and something else is there")?;
            match l.iter().position(|x| x[*name] == *is) {
                Some(i) => set(&mut l[i], &path[1..], value),
                None => {
                    l.push(json!({}));
                    set(l.last_mut().expect("just pushed"), &path[1..], value)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_in_json_is_put_and_the_rest_left() {
        let p = |t: &str, path: &[Step], v: Value| put(t, path, &v);
        assert_eq!(p("", &[Key("a"), Key("b")], json!(1)).unwrap(), "{\n  \"a\": {\n    \"b\": 1\n  }\n}\n");
        assert_eq!(p("{\"a\":[1,2]}", &[Key("b")], json!("x")).unwrap(), "{\"a\":[1,2],\n  \"b\": \"x\"}");
        assert_eq!(p("{\"a\": 1,}", &[Key("a")], json!(2)).unwrap(), "{\"a\": 2,}");
        // the one element of a list, by a member of it
        let l = p("{\"l\": [{\"name\": \"other\"}]}", &[Key("l"), With("name", "G")], json!({"name": "G", "id": 1})).unwrap();
        let l = p(&l, &[Key("l"), With("name", "G")], json!({"name": "G", "id": 2})).unwrap();
        assert_eq!(read(&l).unwrap(), json!({"l": [{"name": "other"}, {"name": "G", "id": 2}]}));
        // what is not JSON, or is of another shape, is not touched
        for bad in ["{\"a\": ", "[1]", "{\"a\": 1} x", "{a: 1}", "{\"b\": 3 \"c\": 4}"] {
            assert!(p(bad, &[Key("b")], json!(1)).is_err(), "{bad}");
        }
        assert!(p("{\"a\": 1}", &[Key("a"), Key("b")], json!(1)).is_err());
        assert!(p("{\"a\": {}}", &[Key("a"), With("name", "G")], json!(1)).is_err());
    }
}
