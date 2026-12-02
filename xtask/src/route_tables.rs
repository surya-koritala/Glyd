//! The sweep's winners (a sweep's JSON, one a GPU) as route tables, and gpu/route_tables.h from them.
//!
//! For each GPU class, layout, size class of a matrix (its weights, O K: BINS) and tokens a step measured, every config's time summed over
//! the class's matrices; the fastest config the library can be told to take (a route, the prompt kernel's plan; not a development
//! variable) replaces today's route there only where it took at least GAIN less time over the class and no matrix of the class took more
//! than WORST of today's time. A row of the table spans the measured token counts in a run that chose the same config (the counts between
//! two of them too, never past the last); everywhere else the library's own route stays. Kept as they are: the routes that decode a
//! prompt ahead (AHEAD: the library overlaps that decode with the products before it, which the sweep does not), and the tiered layout's
//! products of up to 64 tokens on compute capability 12 and on Hopper (another change measures those).
//!
//!     cargo xtask route-tables SWEEP.json|LAYOUTS_DIR [...] --record DIR [--header gpu/route_tables.h]   (writes DIR/tables.json, DIR/summary.txt, the header)
//!     cargo xtask route-tables --render DIR/tables.json [--header ...]                                (the header again from a record)
//!     (DIR/sweep-CODE.json: each GPU's input, as a sweep: `cargo xtask route-tables DIR/sweep-*.json --record DIR` derives the record again)
//!
//! The checks of the tables are this module's tests (`cargo test -p xtask`, the Versions agree job): gpu/route_tables.h is the record's
//! (--render), the record derives again from its inputs where they are in the tree, the rules (GAIN, WORST, the routes kept) hold on a made-up
//! sweep, and the header's tuned_route, compiled by the C++ compiler where there is one, answers as `lookup` does.
//!
//! This is tools/autotune/tables.py and test_tables.py in Rust (through v0.35.1): the same tables, header, record and summary. Where two
//! configs take exactly the same time the first in their order is the best (the script took the first in its set's order, which was not fixed).

use crate::json::Json;
use crate::{fail, py, usage, Res};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const BINS: [i128; 9] = [0, 4_000_000, 12_000_000, 24_000_000, 40_000_000, 64_000_000, 128_000_000, 384_000_000, 1 << 62];
const GAIN: f64 = 1.03;
const WORST: f64 = 1.01;
/// (the library's GLYD_GPU_ROUTE_*)
const ROUTES: [(&str, i128); 5] = [("decode", 0), ("gemm", 1), ("mid", 2), ("wg", 3), ("big", 4)];
const AHEAD: i128 = 5;
/// A step through a model: each matrix's count (layers of each kind; q, k, v and gate, up joined, as vLLM runs them).
const MIX: [(&str, &[(&str, i128)]); 7] = [
    ("Qwen3.5-9B", &[("gate_up", 32), ("down", 32), ("qkv", 8), ("o", 8), ("gdn_in", 24), ("gdn_out", 24), ("head-Qwen3.5-9B/lm_head", 1)]),
    ("Qwen3.5-27B", &[("gate_up", 64), ("down", 64), ("qkv", 16), ("o", 16), ("gdn_in", 48), ("gdn_out", 48)]),
    ("Qwen3.8-27B", &[("gate_up", 64), ("down", 64), ("qkv", 16), ("o", 16), ("gdn_in", 48), ("gdn_out", 48)]),
    ("Qwen3.5-35B-A3B", &[("qkv", 10), ("o", 10), ("gdn_in", 30), ("gdn_out", 30), ("shared_gate_up", 40), ("shared_down", 40)]),
    ("gemma-4-12B-it", &[("gate_up", 48), ("down", 48), ("qkv", 40), ("o", 40), ("qk_global", 8), ("o_global", 8)]),
    ("gemma-4-31B-it", &[("gate_up", 60), ("down", 60), ("qkv", 50), ("o", 50), ("qk_global", 10), ("o_global", 10)]),
    ("granite-4.2-8b", &[("gate_up", 40), ("down", 40), ("qkv", 40), ("o", 40)]),
];
const STEPS: [i128; 6] = [1, 8, 32, 64, 512, 2048];

fn route_of(name: &str) -> Option<i128> {
    ROUTES.iter().find(|r| r.0 == name).map(|r| r.1)
}

fn route_name(n: i128) -> Option<&'static str> {
    ROUTES.iter().find(|r| r.1 == n).map(|r| r.0).or(match n {
        5 => Some("ahead"),
        6 => Some("split"),
        _ => None,
    })
}

/// math.fsum: the sum of the floats correctly rounded (Shewchuk's partials, as CPython computes it), the same bits whatever their order.
pub fn fsum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut p: Vec<f64> = Vec::new();
    for mut x in xs {
        let mut i = 0;
        for j in 0..p.len() {
            let mut y = p[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                p[i] = lo;
                i += 1;
            }
            x = hi;
        }
        p.truncate(i);
        if x != 0.0 {
            p.push(x);
        }
    }
    let Some(mut hi) = p.pop() else { return 0.0 };
    let mut lo = 0.0;
    while let Some(y) = p.pop() {
        let x = hi;
        hi = x + y;
        lo = y - (hi - x);
        if lo != 0.0 {
            break;
        }
    }
    // (half-even rounding across several partials)
    if let Some(&last) = p.last() {
        if (lo < 0.0 && last < 0.0) || (lo > 0.0 && last > 0.0) {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
            }
        }
    }
    hi
}

fn size_bin(w: i128) -> usize {
    (0..BINS.len() - 1).find(|&i| BINS[i] <= w && w < BINS[i + 1]).unwrap_or(BINS.len() - 2)
}

/// The points another change measures (the tiered layout's products of up to 64 tokens on compute capability 12 and Hopper).
fn others(code: i128, layout: &str, m: i128) -> bool {
    layout == "mma" && m <= 64 && [120, 90].contains(&code.rem_euclid(1000))
}

/// A config a row measured: its route, the prompt kernel's plan, the development variables (by name: their values as Python's repr and str have them).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Cfg {
    route: String,
    variant: i128,
    env: Vec<(String, String, String)>,
}

/// Today's route, or a config: a matrix's timings by them.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Key {
    Today,
    Cfg(Cfg),
}

fn label(c: &Cfg) -> String {
    let mut s = c.route.clone();
    if c.route == "big" {
        s += &format!("/{}", c.variant);
    }
    for (k, _, v) in &c.env {
        s += &format!(" {k}={v}");
    }
    s
}

fn shippable(c: &Cfg) -> bool {
    route_of(&c.route).is_some() && c.env.is_empty()
}

fn field<'a>(r: &'a Json, k: &str) -> Res<&'a Json> {
    r.get(k).ok_or_else(|| fail(format!("a row has no {}", py::repr(k))))
}

fn int(r: &Json, k: &str) -> Res<i128> {
    match field(r, k)?.num() {
        Some(crate::json::Num::Int(i)) => Ok(i),
        _ => Err(fail(format!("a row's {k} is not an integer"))),
    }
}

fn float(r: &Json, k: &str) -> Res<f64> {
    field(r, k)?.num().map(|n| n.f()).ok_or_else(|| fail(format!("a row's {k} is not a number")))
}

fn text(r: &Json, k: &str) -> Res<String> {
    Ok(field(r, k)?.text())
}

fn cfg(r: &Json) -> Res<Cfg> {
    let mut env: Vec<(String, String, String)> = match field(r, "env")? {
        Json::Obj(o) => o.iter().map(|(k, v)| (k.clone(), v.repr(), v.text())).collect(),
        _ => return Err(fail("a row's env is not an object")),
    };
    env.sort();
    Ok(Cfg { route: text(r, "route")?, variant: int(r, "variant")?, env })
}

fn key(r: &Json) -> Res<Key> {
    Ok(if field(r, "default")?.truthy() { Key::Today } else { Key::Cfg(cfg(r)?) })
}

fn num(x: f64) -> Json {
    Json::Num(crate::json::Num::Float(x).to_string())
}

fn inum(x: i128) -> Json {
    Json::Num(x.to_string())
}

fn opt(x: Option<Json>) -> Json {
    x.unwrap_or(Json::Null)
}

/// gpu/layouts.py's runs (DIR/layouts-*.json: today's route, gemm, big with the prompt kernel's own plan, decode; the rows of no
/// development variable) as a sweep.
fn from_layouts(d: &Path) -> Res<Json> {
    let mut sweep = Json::Obj(vec![("rows".into(), Json::Arr(vec![])), ("failed".into(), Json::Arr(vec![]))]);
    let mut names: Vec<String> =
        std::fs::read_dir(d).map_err(|e| fail(format!("{}: {e}", d.display())))?.filter_map(|e| e.ok()?.file_name().into_string().ok()).collect();
    names.sort();
    let mut rows = Vec::new();
    for f in names.iter().filter(|f| f.starts_with("layouts-") && f.ends_with(".json")) {
        let j = Json::parse(&py::read(&d.join(f))?)?;
        for k in ["gpu", "code", "cc"] {
            sweep.set(k, field(&j, k)?.clone());
        }
        for r in field(&j, "rows")?.arr() {
            if r.get("variant").is_some_and(|v| v.str() != Some("base")) {
                continue;
            }
            let route = text(r, "route")?;
            let default = route == "default";
            rows.push(Json::Obj(vec![
                ("model".into(), Json::Str(f["layouts-".len()..f.len() - ".json".len()].to_string())),
                ("name".into(), field(r, "name")?.clone()),
                ("O".into(), field(r, "O")?.clone()),
                ("K".into(), field(r, "K")?.clone()),
                ("M".into(), field(r, "M")?.clone()),
                ("layout".into(), field(r, "layout")?.clone()),
                ("way".into(), field(r, "way")?.clone()),
                ("head".into(), Json::Bool(f.contains("head-"))),
                ("route".into(), field(r, "route")?.clone()),
                ("variant".into(), inum(if default { -1 } else { 0 })),
                ("env".into(), Json::Obj(vec![])),
                ("default".into(), Json::Bool(default)),
                ("us".into(), field(r, "us")?.clone()),
                ("err".into(), r.get("err").cloned().unwrap_or(Json::Null)),
            ]));
        }
    }
    let mut all = field(&sweep, "rows")?.arr().to_vec();
    all.extend(rows);
    sweep.set("rows", Json::Arr(all));
    Ok(sweep)
}

/// Per layout and size class, by tokens: today's time, the best config's and the best shippable one's (summed over the class), and
/// the row shipped where it qualifies; then the rows of the table (runs of measured counts with the same shipped config).
fn decide(sweep: &Json) -> Res<(Vec<Json>, Vec<Json>)> {
    let code = int(sweep, "code")?;
    type Mats = BTreeMap<String, BTreeMap<Key, f64>>;
    let mut by: BTreeMap<(String, usize, i128), (Vec<String>, Mats)> = BTreeMap::new();
    let mut ways: BTreeMap<(String, usize, i128), BTreeMap<String, i128>> = BTreeMap::new();
    for r in field(sweep, "rows")?.arr() {
        let k = (text(r, "layout")?, size_bin(int(r, "O")? * int(r, "K")?), int(r, "M")?);
        let m = format!("{}/{}", text(r, "model")?, text(r, "name")?);
        let (order, mats) = by.entry(k.clone()).or_default();
        if !mats.contains_key(&m) {
            order.push(m.clone());
        }
        mats.entry(m.clone()).or_default().insert(key(r)?, float(r, "us")?);
        if field(r, "default")?.truthy() {
            ways.entry(k).or_default().insert(m, int(r, "way")?);
        }
    }
    struct Point {
        layout: String,
        bin: usize,
        m: i128,
        json: Vec<(String, Json)>,
        ship: Option<Cfg>,
        shipped: bool,
    }
    let mut points = Vec::new();
    for ((layout, b, m), (order, mats)) in &by {
        let mut names: Vec<&String> = order.iter().filter(|n| mats[*n].contains_key(&Key::Today)).collect();
        let mats: Vec<&BTreeMap<Key, f64>> = names.iter().map(|n| &mats[*n]).collect();
        names.sort();
        if mats.is_empty() {
            continue;
        }
        let today = fsum(mats.iter().map(|t| t[&Key::Today]));
        let common: Vec<&Cfg> = mats[0]
            .keys()
            .filter_map(|k| match k {
                Key::Cfg(c) if mats.iter().all(|t| t.contains_key(k)) => Some(c),
                _ => None,
            })
            .collect();
        let total: Vec<(&Cfg, f64)> = common.iter().map(|c| (*c, fsum(mats.iter().map(|t| t[&Key::Cfg((*c).clone())])))).collect();
        // (min(..., key=total.get): the first of the least)
        let least = |only_shippable: bool| {
            total.iter().filter(|(c, _)| !only_shippable || shippable(c)).fold(None::<(&Cfg, f64)>, |best, &(c, t)| {
                if best.is_none_or(|b| t < b.1) {
                    Some((c, t))
                } else {
                    best
                }
            })
        };
        let (best, ship) = (least(false), least(true));
        let mut wset: Vec<i128> = ways.get(&(layout.clone(), *b, *m)).map(|w| w.values().copied().collect()).unwrap_or_default();
        wset.sort();
        wset.dedup();
        let why: Option<String> = if total.is_empty() {
            Some("no other route measured here".into())
        } else if ship.is_none() {
            Some("no config the library can be told to take".into())
        } else if today / ship.unwrap().1 < GAIN {
            Some(format!("under {GAIN:.2}x"))
        } else if mats.iter().any(|t| t[&Key::Cfg(ship.unwrap().0.clone())] > WORST * t[&Key::Today]) {
            Some(format!("a matrix over {WORST:.2}x today's"))
        } else if wset.contains(&AHEAD) {
            Some("today's route decodes ahead (kept)".into())
        } else if others(code, layout, *m) {
            Some("measured by another change (kept)".into())
        } else {
            None
        };
        let json = vec![
            ("layout".into(), Json::Str(layout.clone())),
            ("bin".into(), inum(*b as i128)),
            ("M".into(), inum(*m)),
            ("matrices".into(), Json::Arr(names.iter().map(|n| Json::Str((*n).clone())).collect())),
            ("ways".into(), Json::Arr(wset.iter().map(|w| inum(*w)).collect())),
            ("today_us".into(), num(today)),
            ("best".into(), opt(best.map(|b| Json::Str(label(b.0))))),
            ("best_us".into(), opt(best.map(|b| num(b.1)))),
            ("ship".into(), opt(ship.map(|s| Json::Str(label(s.0))))),
            ("ship_us".into(), opt(ship.map(|s| num(s.1)))),
            ("gain".into(), opt(ship.map(|s| num(today / s.1)))),
            ("shipped".into(), Json::Bool(why.is_none())),
            ("why".into(), opt(why.clone().map(Json::Str))),
        ];
        points.push(Point { layout: layout.clone(), bin: *b, m: *m, json, ship: ship.map(|s| s.0.clone()), shipped: why.is_none() });
    }
    struct Run {
        c: Option<Cfg>,
        mlo: i128,
        mhi: i128,
        twelve: i128,
        bin: usize,
    }
    let mut rows: Vec<Run> = Vec::new();
    for layout in ["mma", "mma12"] {
        for b in 0..BINS.len() - 1 {
            let mut run: Option<Run> = None;
            let mut these: Vec<&Point> = points.iter().filter(|p| p.layout == layout && p.bin == b).collect();
            these.sort_by_key(|p| p.m);
            for p in these {
                let c = if p.shipped { p.ship.clone() } else { None };
                if let Some(r) = run.as_mut().filter(|r| r.c == c) {
                    r.mhi = p.m;
                    continue;
                }
                if let Some(r) = run.take().filter(|r| r.c.is_some()) {
                    rows.push(r);
                }
                run = Some(Run { c, mlo: p.m, mhi: p.m, twelve: i128::from(layout == "mma12"), bin: b });
            }
            if let Some(r) = run.filter(|r| r.c.is_some()) {
                rows.push(r);
            }
        }
    }
    let mut table = Vec::new();
    for r in rows {
        let c = r.c.expect("a run of the table has a config");
        table.push(Json::Obj(vec![
            ("gpu".into(), inum(code)),
            ("twelve".into(), inum(r.twelve)),
            ("wlo".into(), inum(BINS[r.bin])),
            ("whi".into(), inum(BINS[r.bin + 1])),
            ("mlo".into(), inum(r.mlo)),
            ("mhi".into(), inum(r.mhi)),
            ("route".into(), inum(route_of(&c.route).ok_or_else(|| fail(format!("no route {}", c.route)))?)),
            ("variant".into(), inum(c.variant)),
            ("config".into(), Json::Str(label(&c))),
        ]));
    }
    Ok((points.into_iter().map(|p| Json::Obj(p.json)).collect(), table))
}

/// The header's tuned_route in Rust (the tests compare the two): (route, variant), or (-1, 0).
fn lookup(table: &[Json], gpu: i128, twelve: i128, o: i128, k: i128, m: i128) -> Res<(i128, i128)> {
    let w = o * k;
    for t in table {
        if int(t, "gpu")? == gpu && int(t, "twelve")? == twelve && int(t, "wlo")? <= w && w < int(t, "whi")? && int(t, "mlo")? <= m && m <= int(t, "mhi")? {
            let route = int(t, "route")?;
            let (gemm, k64) = (route == 1, k % 64 == 0);
            if (gemm && (m > 64 || o % 64 != 0 || k % 16 != 0)) || (route > 1 && !k64) || ((route == 2 || route == 3) && twelve == 0) {
                return Ok((-1, 0));
            }
            return Ok((route, int(t, "variant")?));
        }
    }
    Ok((-1, 0))
}

/// The header of a record.
fn render(rec: &Json) -> Res<String> {
    let mut rows = String::new();
    for g in field(rec, "gpus")?.arr() {
        for t in field(g, "table")?.arr() {
            let v = |k: &str| -> Res<String> { text(t, k) };
            rows += &format!(
                "    {{{}, {}, {}, {}, {}, {}, {}, {}}},  // {}\n",
                v("gpu")?,
                v("twelve")?,
                v("wlo")?,
                v("whi")?,
                v("mlo")?,
                v("mhi")?,
                v("route")?,
                v("variant")?,
                v("config")?
            );
        }
    }
    Ok(format!(
        "// The routes measured faster than the library's own on a GPU's class, by layout, a matrix's size and tokens a step (generated by
// cargo xtask route-tables from benchmarks/gpu/{record}/tables.json; do not edit). A row: the GPU's code (glyd_gpu_gpu's, without
// GLYD_GPU_WITH_SPLIT), the layout (1: 12-bit), the matrix's weights O K in [wlo, whi), tokens in [mlo, mhi], the route
// (GLYD_GPU_ROUTE_*) and the prompt kernel's plan there (0: its own choice).
#pragma once
#include <stdint.h>

static const int64_t TUNED_ROUTES[][8] = {{
{rows}    {{-1, 0, 0, 0, 0, 0, 0, 0}},  // (the end: no GPU's code)
}};

// The row's route for M tokens of W [O, K] on the GPU of this code and layout, its plan in *variant (where given), or -1: no row, or
// the row's route does not take this matrix (GEMM: to 64 tokens, O a multiple of 64 and K of 16; the others: K a multiple of 64; MID
// and WG: the 12-bit layout's alone).
static inline int tuned_route(bool twelve, int64_t gpu, int64_t O, int64_t K, int64_t M, int* variant) {{
    const int64_t w = O * K;
    for (const auto& t : TUNED_ROUTES)
        if (t[0] == gpu && t[1] == (int64_t)twelve && w >= t[2] && w < t[3] && M >= t[4] && M <= t[5]) {{
            if (t[6] == 1 ? (M > 64 || O % 64 || K % 16) : (t[6] > 1 && K % 64) || ((t[6] == 2 || t[6] == 3) && !twelve)) return -1;
            if (variant) *variant = (int)t[7];
            return (int)t[6];
        }}
    return -1;
}}
",
        record = text(rec, "record")?
    ))
}

/// A step's products by model: (today, with the table), us.
type Steps = BTreeMap<&'static str, (f64, f64)>;

/// Per model: the products of a step of M tokens through its layers, us, by today's routes and by the table's (a matrix the table
/// does not change: today's time), with the matrices of the model the sweep has.
fn step_us(sweep: &Json, layout: &str, m: i128, table: &[Json]) -> Res<Steps> {
    let mut t: BTreeMap<String, BTreeMap<Key, &Json>> = BTreeMap::new();
    for r in field(sweep, "rows")?.arr() {
        if text(r, "layout")? == layout && int(r, "M")? == m {
            t.entry(format!("{}/{}", text(r, "model")?, text(r, "name")?)).or_default().insert(key(r)?, r);
        }
    }
    let mut out = BTreeMap::new();
    'model: for (model, mix) in MIX {
        let (mut before, mut after) = (0.0f64, 0.0f64);
        for &(name, n) in mix {
            let key = if name.contains('/') { name.to_string() } else { format!("{model}/{name}") };
            let Some(today) = t.get(&key).and_then(|k| k.get(&Key::Today)) else { continue 'model };
            let (route, variant) = lookup(table, int(sweep, "code")?, i128::from(layout == "mma12"), int(today, "O")?, int(today, "K")?, m)?;
            let c = (route >= 0).then(|| Key::Cfg(Cfg { route: route_name(route).unwrap_or("").into(), variant, env: vec![] }));
            before += n as f64 * float(today, "us")?;
            after += n as f64
                * match c.and_then(|c| t[&key].get(&c).copied()) {
                    Some(r) => float(r, "us")?,
                    None => float(today, "us")?,
                };
        }
        out.insert(model, (before, after));
    }
    Ok(out)
}

/// Python's `{:g}`: six significant digits, no trailing zeros, an exponent below 1e-4 and from 1e6.
fn fmt_g(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    let sci = format!("{x:.5e}");
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if !(-4..6).contains(&exp) {
        let mant = if mant.contains('.') { mant.trim_end_matches('0').trim_end_matches('.') } else { mant };
        return format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
    }
    let s = format!("{x:.*}", (5 - exp) as usize);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

fn summary(rec: &Json, sweeps: &[Json]) -> Res<String> {
    let mut lines = Vec::new();
    for (g, sw) in field(rec, "gpus")?.arr().iter().zip(sweeps) {
        let table = field(g, "table")?.arr();
        lines.push(format!(
            "######## {} (code {}): {} timings, {} failed checks; table rows {}",
            text(g, "name")?,
            text(g, "code")?,
            field(sw, "rows")?.arr().len(),
            field(sw, "failed")?.arr().len(),
            table.len()
        ));
        for t in table {
            lines.push(format!(
                "  {} weights [{}M, {}M) tokens {}-{}: {}",
                if field(t, "twelve")?.truthy() { "12-bit" } else { "tiered" },
                fmt_g(float(t, "wlo")? / 1e6),
                fmt_g(float(t, "whi")? / 1e6),
                text(t, "mlo")?,
                text(t, "mhi")?,
                text(t, "config")?
            ));
        }
        lines.push("  points where a config was faster than today's by GAIN but not shipped:".into());
        for p in field(g, "points")?.arr() {
            let gain = field(p, "gain")?;
            if !field(p, "shipped")?.truthy() && gain.truthy() && gain.num().is_some_and(|n| n.f() >= GAIN) {
                lines.push(format!(
                    "    {:5} bin {} M={:5}: {} {:.3}x ({})",
                    text(p, "layout")?,
                    text(p, "bin")?,
                    int(p, "M")?,
                    text(p, "ship")?,
                    float(p, "gain")?,
                    text(p, "why")?
                ));
            }
        }
        for layout in ["mma", "mma12"] {
            lines.push(format!(
                "  {}: a step's products through the layers, us, today -> with the table (after / before)",
                if layout == "mma" { "tiered" } else { "12-bit" }
            ));
            let cols: Vec<(i128, Steps)> = STEPS.iter().map(|&m| Ok((m, step_us(sw, layout, m, table)?))).collect::<Res<_>>()?;
            for (model, _) in MIX {
                let cells: Vec<String> =
                    cols.iter().filter_map(|(m, c)| c.get(model).map(|&(b, a)| format!("{m}: {b:8.0} -> {a:8.0} ({:.3})", a / b))).collect();
                if !cells.is_empty() {
                    lines.push(format!("    {model:16} {}", cells.join(" | ")));
                }
            }
        }
    }
    Ok(lines.join("\n") + "\n")
}

fn read_json(p: &Path) -> Res<Json> {
    Json::parse(&py::read(p)?).map_err(|e| fail(format!("{}: {}", p.display(), e.msg)))
}

pub fn main(repo: &Path, args: &[String], out: &mut String) -> Res<()> {
    let (mut sweeps, mut record, mut render_from, mut header) = (Vec::new(), None, None, repo.join("gpu").join("route_tables.h"));
    let mut it = args.iter();
    let use_ = "usage: cargo xtask route-tables SWEEP.json|LAYOUTS_DIR [...] --record DIR [--header H] | --render TABLES.json [--header H]";
    while let Some(a) = it.next() {
        match a.as_str() {
            "--record" => record = Some(PathBuf::from(it.next().ok_or_else(|| usage(use_))?)),
            "--render" => render_from = Some(PathBuf::from(it.next().ok_or_else(|| usage(use_))?)),
            "--header" => header = PathBuf::from(it.next().ok_or_else(|| usage(use_))?),
            s if s.starts_with('-') => return Err(usage(use_)),
            s => sweeps.push(PathBuf::from(s)),
        }
    }
    if let Some(r) = render_from {
        return py::write(&header, &render(&read_json(&r)?)?);
    }
    let record = record.ok_or_else(|| usage(use_))?;
    let sweeps: Vec<Json> = sweeps.iter().map(|f| if f.is_dir() { from_layouts(f) } else { read_json(f) }).collect::<Res<_>>()?;
    // (os.path.basename(os.path.normpath(DIR)))
    let name = crate::gen_reference::normpath(&record.to_string_lossy()).rsplit('/').next().unwrap_or("").to_string();
    let mut gpus = Vec::new();
    for sw in &sweeps {
        let (points, table) = decide(sw)?;
        gpus.push(Json::Obj(vec![
            ("name".into(), field(sw, "gpu")?.clone()),
            ("code".into(), field(sw, "code")?.clone()),
            ("cc".into(), field(sw, "cc")?.clone()),
            ("points".into(), Json::Arr(points)),
            ("table".into(), Json::Arr(table)),
        ]));
    }
    let rec = Json::Obj(vec![
        ("record".into(), Json::Str(name)),
        ("gain".into(), num(GAIN)),
        ("worst".into(), num(WORST)),
        ("bins".into(), Json::Arr(BINS.iter().map(|b| inum(*b)).collect())),
        ("gpus".into(), Json::Arr(gpus)),
    ]);
    std::fs::create_dir_all(&record).map_err(|e| fail(format!("{}: {e}", record.display())))?;
    // (the record's inputs: every config's time, from which it is derived again)
    for sw in &sweeps {
        py::write(&record.join(format!("sweep-{}.json", text(sw, "code")?)), &sw.dump(None, true))?;
    }
    py::write(&record.join("tables.json"), &rec.dump(Some(1), true))?;
    let said = summary(&rec, &sweeps)?;
    py::write(&record.join("summary.txt"), &said)?;
    py::write(&header, &render(&rec)?)?;
    *out += &said;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const REC: &str = "benchmarks/gpu/autotune-2026-10-06";

    fn rec() -> Json {
        read_json(&crate::repo().join(REC).join("tables.json")).unwrap()
    }

    /// gpu/route_tables.h is the record's (--render).
    #[test]
    fn the_header_is_the_records() {
        let h = std::fs::read_to_string(crate::repo().join("gpu").join("route_tables.h")).unwrap();
        assert_eq!(h, render(&rec()).unwrap(), "gpu/route_tables.h is not `cargo xtask route-tables --render` of the record");
    }

    /// The record derives again from its inputs (the raw sweeps are out of the tree since 7d79a7e1: they stay at 7d9e9be6).
    #[test]
    fn the_record_derives_again() {
        for g in field(&rec(), "gpus").unwrap().arr() {
            let sweep = crate::repo().join(REC).join(format!("sweep-{}.json", text(g, "code").unwrap()));
            if !sweep.exists() {
                println!("the record: {} skipped, {} is not in the tree", text(g, "name").unwrap(), sweep.file_name().unwrap().to_string_lossy());
                continue;
            }
            let (points, table) = decide(&read_json(&sweep).unwrap()).unwrap();
            assert!(Json::Arr(table).same(field(g, "table").unwrap()) && Json::Arr(points).same(field(g, "points").unwrap()), "{}", text(g, "name").unwrap());
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn row(layout: &str, m: i128, o: i128, k: i128, route: &str, us: f64, default: bool, way: i128, variant: i128, env: &str) -> Json {
        Json::parse(&format!(
            r#"{{"model": "m", "name": "{o}x{k}", "O": {o}, "K": {k}, "M": {m}, "layout": "{layout}", "head": false, "way": {way}, "route": "{route}", "variant": {variant}, "env": {env}, "default": {default}, "us": {us:?}, "err": 0.0}}"#
        ))
        .unwrap()
    }

    /// GeForce Ada (1089), 12-bit, two matrices of one size class: big/1 10% faster on both at 32 and 48 (a row 32-48), at 64 one
    /// matrix 2% slower (none), at 128 today's route decoding ahead (kept), a development variable's 20% (not shipped); compute
    /// capability 12 (1120), tiered: big/1 faster at 32 (another change's: kept) and at 128 (a row 128-128).
    fn made_up() -> (Json, Json) {
        let mut rows = Vec::new();
        for (o, k) in [(4096, 4096), (4096, 5120)] {
            for m in [32, 48, 64] {
                rows.push(row("mma12", m, o, k, "default", 100.0, true, 2, 0, "{}"));
                rows.push(row("mma12", m, o, k, "big", if (m, k) == (64, 5120) { 102.0 } else { 90.0 }, false, 1, 1, "{}"));
                rows.push(row("mma12", m, o, k, "gemm", 80.0, false, 1, 0, r#"{"GLYD_GPU_PFD": "2"}"#));
                rows.push(row("mma12", m, o, k, "decode", 300.0, false, 1, 0, "{}"));
            }
            rows.push(row("mma12", 128, o, k, "decode", 100.0, true, 5, 0, "{}"));
            rows.push(row("mma12", 128, o, k, "big", 50.0, false, 1, 1, "{}"));
        }
        let a = Json::Obj(vec![
            ("gpu".into(), Json::Str("Ada".into())),
            ("code".into(), inum(1089)),
            ("cc".into(), Json::Str("8.9".into())),
            ("rows".into(), Json::Arr(rows)),
            ("failed".into(), Json::Arr(vec![])),
        ]);
        let mut rows = Vec::new();
        for (m, way) in [(32, 1), (128, 4)] {
            rows.push(row("mma", m, 4096, 4096, "default", 100.0, true, way, 0, "{}"));
            rows.push(row("mma", m, 4096, 4096, "big", 50.0, false, 1, 1, "{}"));
        }
        let b = Json::Obj(vec![
            ("gpu".into(), Json::Str("cc12".into())),
            ("code".into(), inum(1120)),
            ("cc".into(), Json::Str("12.0".into())),
            ("rows".into(), Json::Arr(rows)),
            ("failed".into(), Json::Arr(vec![])),
        ]);
        (a, b)
    }

    /// The rules (GAIN, WORST, the routes kept) on a made-up sweep.
    #[test]
    fn the_rules_hold() {
        let (a, b) = made_up();
        let (points, table) = decide(&a).unwrap();
        let want = r#"[{"gpu": 1089, "twelve": 1, "wlo": 12000000, "whi": 24000000, "mlo": 32, "mhi": 48, "route": 4, "variant": 1, "config": "big/1"}]"#;
        assert!(Json::Arr(table.clone()).same(&Json::parse(want).unwrap()), "{}", Json::Arr(table).dump(None, true));
        let why = |m: i128| points.iter().find(|p| int(p, "M").unwrap() == m).map(|p| text(p, "why").unwrap()).unwrap();
        assert!(why(64).starts_with("a matrix over") && why(128).contains("ahead"), "{} {}", why(64), why(128));
        // (the fastest, reported; a variable is never shipped)
        assert_eq!(points.iter().find(|p| int(p, "M").unwrap() == 32).map(|p| text(p, "best").unwrap()).unwrap(), "gemm GLYD_GPU_PFD=2");
        let (points, table) = decide(&b).unwrap();
        let rows: Vec<(i128, i128, i128)> = table.iter().map(|t| (int(t, "mlo").unwrap(), int(t, "mhi").unwrap(), int(t, "twelve").unwrap())).collect();
        assert_eq!(rows, [(128, 128, 0)]);
        assert!(points.iter().find(|p| int(p, "M").unwrap() == 32).map(|p| text(p, "why").unwrap()).unwrap().contains("another change"));
    }

    fn queries() -> Vec<[i128; 5]> {
        let mut q = Vec::new();
        for g in [1089, 1120, 4089, 7090, 80] {
            for tw in [0, 1] {
                for (o, k) in [(4096, 4096), (4096, 4100), (4100, 4096), (2048, 512), (248320, 4096), (34816, 5120)] {
                    for m in [0, 1, 16, 17, 31, 32, 48, 49, 64, 65, 127, 128, 129, 512, 2048, 4096] {
                        q.push([g, tw, o, k, m]);
                    }
                }
            }
        }
        q
    }

    /// tuned_route's answers to the queries from the header, compiled.
    fn compiled(cxx: &Path, header: &str) -> Vec<(i128, i128)> {
        use std::io::Write;
        let d = std::env::temp_dir().join(format!("xtask-route-tables-{}-{}", std::process::id(), header.len()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("route_tables.h"), header).unwrap();
        std::fs::write(
            d.join("t.cpp"),
            "#include \"route_tables.h\"\n#include <cstdio>\nint main() {\n    long long g, tw, O, K, M;\n    while (scanf(\"%lld %lld %lld %lld %lld\", &g, &tw, &O, &K, &M) == 5) {\n        \
             int v = 0, r = tuned_route(tw != 0, g, O, K, M, &v);\n        printf(\"%d %d\\n\", r, r >= 0 ? v : 0);\n    }\n}\n",
        )
        .unwrap();
        let built = std::process::Command::new(cxx).args(["-std=c++17", "-Wall", "-Werror", "-o"]).arg(d.join("t")).arg(d.join("t.cpp")).status().unwrap();
        assert!(built.success(), "{} did not compile the header", cxx.display());
        let mut child = std::process::Command::new(d.join("t")).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn().unwrap();
        let input: String = queries().iter().map(|q| q.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(" ") + "\n").collect();
        child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
        let out = child.wait_with_output().unwrap();
        std::fs::remove_dir_all(&d).unwrap();
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|l| {
                let mut w = l.split_whitespace().map(|x| x.parse().unwrap());
                (w.next().unwrap(), w.next().unwrap())
            })
            .collect()
    }

    /// The header's tuned_route, compiled by the C++ compiler where there is one, answers as `lookup` does (the shipped header and a made-up one).
    #[test]
    fn the_compiled_header_answers_as_lookup() {
        let cxx = ["g++", "c++"].iter().find_map(|c| std::env::var_os("PATH").and_then(|p| std::env::split_paths(&p).map(|d| d.join(c)).find(|f| f.is_file())));
        let Some(cxx) = cxx else {
            println!("  (no C++ compiler here: tuned_route not compiled)");
            return;
        };
        let made = Json::parse(
            r#"{"record": "made-up", "gpus": [{"table": [
            {"gpu": 1089, "twelve": 1, "wlo": 12000000, "whi": 24000000, "mlo": 17, "mhi": 64, "route": 4, "variant": 2, "config": "big/2"},
            {"gpu": 1089, "twelve": 0, "wlo": 0, "whi": 24000000, "mlo": 1, "mhi": 128, "route": 1, "variant": 0, "config": "gemm"},
            {"gpu": 1120, "twelve": 1, "wlo": 12000000, "whi": 4611686018427387904, "mlo": 32, "mhi": 512, "route": 2, "variant": 0, "config": "mid"},
            {"gpu": 7090, "twelve": 0, "wlo": 0, "whi": 4611686018427387904, "mlo": 129, "mhi": 4096, "route": 0, "variant": 0, "config": "decode"},
            {"gpu": 4089, "twelve": 0, "wlo": 0, "whi": 4611686018427387904, "mlo": 1, "mhi": 64, "route": 2, "variant": 0, "config": "mid (refused: tiered)"}]}]}"#,
        )
        .unwrap();
        for r in [rec(), made.clone()] {
            let table: Vec<Json> = field(&r, "gpus").unwrap().arr().iter().flat_map(|g| field(g, "table").unwrap().arr().to_vec()).collect();
            let want: Vec<(i128, i128)> =
                queries().iter().map(|q| lookup(&table, q[0], q[1], q[2], q[3], q[4]).unwrap()).map(|(rt, v)| (rt, if rt >= 0 { v } else { 0 })).collect();
            assert_eq!(compiled(&cxx, &render(&r).unwrap()), want, "{}", text(&r, "record").unwrap());
        }
        let table = field(&field(&made, "gpus").unwrap().arr()[0], "table").unwrap().arr().to_vec();
        assert!(queries().iter().any(|q| lookup(&table, q[0], q[1], q[2], q[3], q[4]).unwrap().0 >= 0));
        assert!(queries().iter().filter(|q| q[0] == 4089).all(|q| lookup(&table, q[0], q[1], q[2], q[3], q[4]).unwrap().0 < 0));
    }

    #[test]
    fn sums_and_numbers_as_python() {
        // (math.fsum and format(x, "g") gave these, run once on the same values)
        assert_eq!(fsum([0.1; 10]), 1.0);
        assert_eq!(fsum([1e100, 1.0, -1e100, 1e-100, 1e50, -1.0, -1e50]), 1e-100);
        assert_eq!((fsum([55.1, 0.3, 1e-9, 7.77]), 55.1 + 0.3 + 1e-9 + 7.77), (63.170000001, 63.17000000099999));
        assert_eq!((fsum([1.0, 1e-16, 1e-16]), fsum([0.1, 0.2, 0.3, -0.6]), fsum([])), (1.0000000000000002, 2.7755575615628914e-17, 0.0));
        // (and `{:8.0f}` rounds a tie to the even, as Rust's `{:8.0}` does)
        assert_eq!([0.5, 1.5, 2.5, 1234.5].map(|x| format!("{x:8.0}")), ["       0", "       2", "       2", "    1234"]);
        for (x, want) in [
            (12.0, "12"),
            (0.0, "0"),
            (4.0, "4"),
            (384.0, "384"),
            (4611686018427.388, "4.61169e+12"),
            (0.00001234, "1.234e-05"),
            (123456.7, "123457"),
            (1234567.0, "1.23457e+06"),
            (999999.5, "1e+06"),
            (0.0001, "0.0001"),
            (0.00009999, "9.999e-05"),
        ] {
            assert_eq!(fmt_g(x), want, "{x}");
        }
    }
}
