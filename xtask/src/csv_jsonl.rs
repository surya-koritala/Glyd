//! CSV rows as JSON objects, one a line, up to 128 MiB: numbers stay numbers, empty fields become null (scripts/download_ext_corpus.sh's JSON-lines
//! twins of the telemetry sets).
//!
//!     cargo xtask csv-jsonl IN.csv OUT.jsonl NAME,NAME,...
//!
//! scripts/ext2_jsonl.py in Rust, byte for byte on the same input: a line is split at every comma (no quoting), a row whose count of fields is not
//! the names' is left out; a field of ASCII digits (after any leading minus signs) is an integer, else a float as Python's float() reads it, else
//! text; floats written as Python's repr writes them (NaN, Infinity), text as json.dumps does (every character outside ' '..'~' escaped). The
//! file ends after the line that passes 128 MiB. (One difference: Python's int() also read digits of other scripts than ASCII, such as fullwidth
//! ones; here such a field is text. The sets this runs on are ASCII.)

use crate::{fail, py, usage, Res};
use std::io::{BufRead, Write};

const USAGE: &str = "usage: cargo xtask csv-jsonl IN.csv OUT.jsonl NAME,NAME,...";
const LIMIT: usize = 128 << 20;

pub fn main(args: &[String], out: &mut String) -> Res<()> {
    let [src, dst, names] = args else { return Err(usage(USAGE)) };
    let names: Vec<&str> = names.split(',').collect();
    let input = std::fs::File::open(src).map_err(|e| fail(format!("{src}: {e}")))?;
    let output = std::fs::File::create(dst).map_err(|e| fail(format!("{dst}: {e}")))?;
    let (rows, bytes) = convert(std::io::BufReader::new(input), std::io::BufWriter::new(output), &names, LIMIT)?;
    *out += &format!("{dst}: {rows} rows, {bytes} bytes\n");
    Ok(())
}

/// The rows of `input` as JSON lines into `output`, until `limit` bytes are written: how many rows, and bytes.
fn convert(mut input: impl BufRead, mut output: impl Write, names: &[&str], limit: usize) -> Res<(usize, usize)> {
    let (mut rows, mut written) = (0, 0);
    let mut line = Vec::new();
    let io = |e: std::io::Error| fail(format!("csv-jsonl: {e}"));
    loop {
        line.clear();
        if input.read_until(b'\n', &mut line).map_err(io)? == 0 {
            break;
        }
        while line.last() == Some(&b'\n') {
            line.pop();
        }
        let fields: Vec<&[u8]> = line.split(|&c| c == b',').collect();
        if fields.len() != names.len() {
            continue;
        }
        // (a dict: a name given twice keeps its first place and its last value)
        let mut obj: Vec<(&str, String)> = Vec::new();
        for (k, v) in names.iter().zip(&fields) {
            let value = if v.is_empty() {
                "null".to_string()
            } else {
                let s = std::str::from_utf8(v).map_err(|_| fail(format!("csv-jsonl: a field that is not UTF-8 in row {}", rows + 1)))?;
                value(s)
            };
            match obj.iter_mut().find(|(n, _)| n == k) {
                Some(slot) => slot.1 = value,
                None => obj.push((k, value)),
            }
        }
        let mut text = String::from("{");
        for (i, (k, v)) in obj.iter().enumerate() {
            if i > 0 {
                text.push(',');
            }
            text += &string(k);
            text.push(':');
            text += v;
        }
        text += "}\n";
        output.write_all(text.as_bytes()).map_err(io)?;
        rows += 1;
        written += text.len();
        if written >= limit {
            break;
        }
    }
    output.flush().map_err(io)?;
    Ok((rows, written))
}

/// A field's JSON: an integer, a float, or text, as the script decided.
fn value(s: &str) -> String {
    let digits = s.trim_start_matches('-');
    if !digits.is_empty() && digits.bytes().all(|c| c.is_ascii_digit()) {
        // int(s): one sign at most, else ValueError, and the field is text
        return match s.strip_prefix('-') {
            Some(d) if d == digits => match d.trim_start_matches('0') {
                "" => "0".to_string(),
                n => format!("-{n}"),
            },
            Some(_) => string(s),
            None => match s.trim_start_matches('0') {
                "" => "0".to_string(),
                n => n.to_string(),
            },
        };
    }
    match float(s) {
        Some(x) => repr(x),
        None => string(s),
    }
}

/// Python's float() of a string: whitespace around it, underscores between digits, and the forms Rust's parser takes (inf, infinity, nan, exponents).
fn float(s: &str) -> Option<f64> {
    let s = py::strip(s);
    let b = s.as_bytes();
    if b.iter().enumerate().any(|(i, &c)| c == b'_' && !(i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(u8::is_ascii_digit))) {
        return None;
    }
    let t = s.replace('_', "");
    // (Rust reads "infinity" and "nan" with a sign in any case, as Python does; it reads no "in" or "infinit")
    t.parse::<f64>().ok()
}

/// repr(float): the shortest digits that read back, in fixed notation from 1e-4 up to 1e16 (with ".0" where it is whole), else in exponent form.
fn repr(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let e = format!("{x:e}");
    let (mantissa, exp) = e.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("an integer exponent");
    let (sign, mantissa) = match mantissa.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mantissa),
    };
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if !(-4..16).contains(&exp) {
        let (first, rest) = digits.split_at(1);
        let rest = if rest.is_empty() { String::new() } else { format!(".{rest}") };
        return format!("{sign}{first}{rest}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    // (decpt: where the point goes in the digits)
    let decpt = exp + 1;
    let n = digits.len() as i32;
    let body = if decpt <= 0 {
        format!("0.{}{digits}", "0".repeat((-decpt) as usize))
    } else if decpt >= n {
        format!("{digits}{}.0", "0".repeat((decpt - n) as usize))
    } else {
        let (a, b) = digits.split_at(decpt as usize);
        format!("{a}.{b}")
    };
    format!("{sign}{body}")
}

/// json.dumps of a string with ensure_ascii: quoted, every character outside ' '..'~' escaped (\uXXXX, a pair of them past the BMP).
fn string(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o += "\\\"",
            '\\' => o += "\\\\",
            '\n' => o += "\\n",
            '\r' => o += "\\r",
            '\t' => o += "\\t",
            '\u{8}' => o += "\\b",
            '\u{c}' => o += "\\f",
            ' '..='~' => o.push(c),
            c => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    o += &format!("\\u{u:04x}");
                }
            }
        }
    }
    o.push('"');
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The CSV and what scripts/ext2_jsonl.py wrote of it (Python 3.14, names a,b,c,d,e,f), recorded once: integers, floats in every notation,
    /// NaN and the infinities, underscores, signs, whitespace, a carriage return, escapes, a short row and a long one left out, no last newline.
    const CSV: &str = "m_1,0,12.5,-3,,abc\nm_2,007,1e5,-0,x,\"q\"\nm_3,123456789012345678901,.5,5.,1E-7,back\\slash\nm_4,-0.0,1e16,1e15,0.0001,0.00001\n\
m_5,nan,inf,-Infinity,1_000,1__0\nm_6,--5, 7,+8,8.,1.5e+300\ntoo,few\nm_7,\u{e9},\u{1f4a1},tab\tin,ctl,~\nm_8,123.456,0.1,2.5e-5,1e-4,100\nm_9,a,b,c,d,e,f\n\
m_10,1,2,3,4,5\r\nm_11,x,y,z,w,v";
    const PYTHON: &str = r#"{"a":"m_1","b":0,"c":12.5,"d":-3,"e":null,"f":"abc"}
{"a":"m_2","b":7,"c":100000.0,"d":0,"e":"x","f":"\"q\""}
{"a":"m_3","b":123456789012345678901,"c":0.5,"d":5.0,"e":1e-07,"f":"back\\slash"}
{"a":"m_4","b":-0.0,"c":1e+16,"d":1000000000000000.0,"e":0.0001,"f":1e-05}
{"a":"m_5","b":NaN,"c":Infinity,"d":-Infinity,"e":1000.0,"f":"1__0"}
{"a":"m_6","b":"--5","c":7.0,"d":8.0,"e":8.0,"f":1.5e+300}
{"a":"m_7","b":"\u00e9","c":"\ud83d\udca1","d":"tab\tin","e":"ctl","f":"~"}
{"a":"m_8","b":123.456,"c":0.1,"d":2.5e-05,"e":0.0001,"f":100}
{"a":"m_10","b":1,"c":2,"d":3,"e":4,"f":5.0}
{"a":"m_11","b":"x","c":"y","d":"z","e":"w","f":"v"}
"#;

    fn run(csv: &str, names: &[&str], limit: usize) -> (String, usize) {
        let mut out = Vec::new();
        let (rows, bytes) = convert(csv.as_bytes(), &mut out, names, limit).unwrap();
        assert_eq!(bytes, out.len());
        (String::from_utf8(out).unwrap(), rows)
    }

    #[test]
    fn the_rows_are_what_the_python_script_wrote() {
        let (text, rows) = run(CSV, &["a", "b", "c", "d", "e", "f"], LIMIT);
        assert_eq!(text, PYTHON);
        assert_eq!(rows, 10);
    }

    #[test]
    fn the_file_ends_after_the_line_that_passes_the_limit() {
        let line = "{\"a\":1,\"b\":2}\n".len();
        let (text, rows) = run("1,2\n1,2\n1,2\n1,2\n", &["a", "b"], 2 * line + 1);
        assert_eq!((rows, text.len()), (3, 3 * line));
        // (a name given twice: its first place, its last value)
        assert_eq!(run("1,2,3\n", &["a", "b", "a"], LIMIT).0, "{\"a\":3,\"b\":2}\n");
    }

    #[test]
    fn floats_as_python_writes_them() {
        for (x, want) in [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (0.1, "0.1"),
            (1e-4, "0.0001"),
            (1.5e-5, "1.5e-05"),
            (9999999999999998.0, "9999999999999998.0"),
            (1e16, "1e+16"),
            (1.2345e20, "1.2345e+20"),
            (5e-324, "5e-324"),
            (f64::MAX, "1.7976931348623157e+308"),
            (-123.25, "-123.25"),
        ] {
            assert_eq!(repr(x), want, "{x}");
        }
        assert_eq!(float(" 1_5.2_5 "), Some(15.25));
        for bad in ["1_", "_1", "1__0", "1._5", "infinit", "", "0x10"] {
            assert_eq!(float(bad), None, "{bad}");
        }
        assert_eq!(string("\u{7f}\u{1}é"), "\"\\u007f\\u0001\\u00e9\"");
    }

    #[test]
    fn the_task_writes_the_file() {
        let d = std::env::temp_dir().join(format!("xtask-csv-jsonl-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("in.csv"), CSV).unwrap();
        let p = |n: &str| d.join(n).display().to_string();
        let mut out = String::new();
        main(&[p("in.csv"), p("out.jsonl"), "a,b,c,d,e,f".into()], &mut out).unwrap();
        assert_eq!(std::fs::read_to_string(d.join("out.jsonl")).unwrap(), PYTHON);
        assert!(out.ends_with(&format!("out.jsonl: 10 rows, {} bytes\n", PYTHON.len())), "{out}");
        assert_eq!(main(&[p("in.csv")], &mut out).unwrap_err().code, 2);
        assert_eq!(main(&[p("none.csv"), p("o"), "a".into()], &mut out).unwrap_err().code, 1);
        std::fs::write(d.join("bad.csv"), b"\xff\xfe\n").unwrap();
        assert_eq!(main(&[p("bad.csv"), p("o"), "a".into()], &mut out).unwrap_err().code, 1);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
