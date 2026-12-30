//! What a bench of a cluster (`glyd cluster bench`, or `--against` one of its machines) keeps beside its figures: the machines, what was measured between them and which layers
//! each held when it began, and what their GPUs did while each load ran, as the cluster's own record says it (`GET /v1/cluster`, read once a second).
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Where a cluster's machine gives the record. A server that is none answers 404.
const PATH: &str = "/v1/cluster";
const EVERY: Duration = Duration::from_secs(1);
/// The shortest time whose energy is worked out from numbers a second apart.
const LEAST: f64 = 3.0;

/// A machine's GPUs at one moment: None where one of them does not say.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Now {
    /// Of all its GPUs together.
    watts: Option<f64>,
    /// Percent, the mean over its GPUs; and the hottest of them in degrees Celsius.
    load: Option<f64>,
    heat: Option<f64>,
}

/// The machines of `view` as they are now, in its order.
fn now(view: &Value) -> Vec<Now> {
    let each = |m: &Value| {
        let gpus = m["facts"]["gpus"].as_array().map_or(&[][..], |g| g);
        let all = |k: &str| (!gpus.is_empty()).then(|| gpus.iter().map(|g| g[k].as_f64()).collect::<Option<Vec<f64>>>()).flatten();
        Now {
            watts: all("watts").map(|w| w.iter().sum()),
            load: all("load").map(|l| l.iter().sum::<f64>() / l.len() as f64),
            heat: all("heat").and_then(|h| h.into_iter().reduce(f64::max)),
        }
    };
    view["machines"].as_array().map_or(Vec::new(), |m| m.iter().map(each).collect())
}

/// What the figures were measured on: no address and no id is in it, so that a result can be shown to others.
fn setup(view: &Value) -> Value {
    let list = |v: &Value, f: &dyn Fn(&Value) -> Value| Value::Array(v.as_array().map_or(Vec::new(), |a| a.iter().map(f).collect()));
    let total = |v: &Value| v["total"].clone();
    json!({
        "machines": list(&view["machines"], &|m| {
            let f = &m["facts"];
            json!({"name": f["name"], "system": f["system"], "processor": f["processor"], "release": f["release"], "memory": total(&f["memory"]), "coordinates": m["coordinates"],
                "gpus": list(&f["gpus"], &|g| json!({"name": g["name"], "memory": total(&g["memory"])}))})
        }),
        "links": view["links"],
        "models": list(&view["models"], &|m| json!({"model": m["model"], "level": m["level"], "context": m["context"], "sessions": m["sessions"], "layers": m["layers"],
            "parts": list(&m["parts"], &|p| json!({"machine": p["machine"], "layers": p["layers"], "bytes": p["bytes"], "device": p["device"]}))})),
    })
}

/// The area under `seen` (time in seconds, value) from `from` to `to`, straight between two neighbours and level past the first and the last. None: too short, or a neighbour is
/// more than five seconds away.
fn area(seen: &[(f64, f64)], from: f64, to: f64) -> Option<f64> {
    if to - from < LEAST {
        return None;
    }
    let at = |t: f64| {
        let after = seen.partition_point(|s| s.0 < t);
        let near = [after.checked_sub(1).and_then(|i| seen.get(i)), seen.get(after)];
        if near.iter().flatten().all(|s| (s.0 - t).abs() > 5.0) {
            return None;
        }
        match near {
            [Some(a), Some(b)] if b.0 > a.0 => Some(a.1 + (b.1 - a.1) * (t - a.0) / (b.0 - a.0)),
            [Some(one), _] | [_, Some(one)] => Some(one.1),
            _ => None,
        }
    };
    let mut points = vec![(from, at(from)?)];
    points.extend(seen.iter().filter(|s| s.0 > from && s.0 < to));
    points.push((to, at(to)?));
    points.windows(2).map(|w| (w[1].0 - w[0].0 <= 5.0).then(|| (w[1].0 - w[0].0) * (w[0].1 + w[1].1) / 2.0)).sum()
}

/// Reads the record each second until it is dropped.
pub(super) struct Watch {
    pub setup: Value,
    seen: Arc<Mutex<Vec<(f64, Vec<Now>)>>>,
    stop: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Watch {
    /// None: the server at `url` is no machine of a cluster. `own`: the Glyd that `agent` speaks to alone, where it is one: a connection it did not prove itself
    /// on ends the watch.
    pub fn start(agent: crate::net::Client, own: Option<Arc<crate::service::OwnGlyd>>, url: &str) -> Option<Watch> {
        let at = format!("{url}{PATH}");
        let first = super::get_json_by(&agent, &at).filter(|v| v["machines"].is_array())?;
        let (seen, stop) = (Arc::new(Mutex::new(Vec::new())), Arc::new(AtomicBool::new(false)));
        let (notes, ends) = (seen.clone(), stop.clone());
        let thread = std::thread::Builder::new().name("bench-cluster".into()).spawn(move || {
            while !ends.load(Ordering::Relaxed) && own.as_ref().is_none_or(|o| o.refused().is_none()) {
                if let Some(view) = super::get_json_by(&agent, &at) {
                    notes.lock().unwrap_or_else(|e| e.into_inner()).push((super::unix_now(), now(&view)));
                }
                // (woken at its end: `drop`)
                std::thread::park_timeout(EVERY);
            }
        });
        Some(Watch { setup: setup(&first), seen, stop, thread: Some(thread.ok()?) })
    }

    /// What the machines' GPUs did between the two moments, and the energy of each of the `tokens` made then.
    pub fn of(&self, [from, to]: [f64; 2], tokens: u64) -> Value {
        let seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        told(&seen, [from, to], tokens)
    }
}
impl Drop for Watch {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            t.join().ok();
        }
    }
}

fn told(seen: &[(f64, Vec<Now>)], [from, to]: [f64; 2], tokens: u64) -> Value {
    let round = |x: f64| (x * 100.0).round() / 100.0;
    let machines = seen.iter().map(|s| s.1.len()).max().unwrap_or(0);
    let of = |k: usize, f: &dyn Fn(&Now) -> Option<f64>| -> Vec<(f64, f64)> { seen.iter().filter_map(|(t, all)| Some((*t, f(all.get(k)?)?))).collect() };
    let within = |v: Vec<(f64, f64)>| v.into_iter().filter(|s| s.0 >= from && s.0 <= to).map(|s| s.1).collect::<Vec<f64>>();
    let mut joules = Vec::new();
    let each: Vec<Value> = (0..machines)
        .map(|k| {
            let load = within(of(k, &|n| n.load));
            let energy = area(&of(k, &|n| n.watts), from, to);
            joules.push(energy);
            json!({"load_pct": (!load.is_empty()).then(|| round(load.iter().sum::<f64>() / load.len() as f64)),
                "heat_max_c": within(of(k, &|n| n.heat)).into_iter().reduce(f64::max), "joules": energy.map(round)})
        })
        .collect();
    // (a machine that does not say its power: the sum would be that of the others alone)
    let all = joules.into_iter().collect::<Option<Vec<f64>>>().filter(|j| !j.is_empty()).map(|j| j.iter().sum::<f64>());
    json!({"machines": each, "joules_per_token": all.filter(|_| tokens > 0).map(|j| round(j / tokens as f64))})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(watts: [Option<u32>; 2]) -> Value {
        json!({"cluster": "11111111-1111-4111-8111-111111111111", "machines": [
            {"nodes": ["22222222-2222-4222-8222-222222222222"], "coordinates": true, "facts": {"name": "anna", "memory": {"total": 64, "free": 2},
                "networks": [{"name": "eth0", "address": "10.0.0.7"}],
                "gpus": [{"name": "A", "load": 50, "heat": 60, "watts": watts[0], "memory": {"total": 16, "free": 1}}, {"name": "A", "load": 100, "heat": 71, "watts": 100}]}},
            {"nodes": [], "coordinates": false, "facts": {"name": "berta", "gpus": [{"name": "B", "load": 10, "heat": 40, "watts": watts[1]}]}},
            {"nodes": [], "coordinates": false, "facts": null}],
            "links": [{"from": 0, "to": 1, "round_trip_us": 200}],
            "models": [{"id": "ab", "model": "m", "level": "wren", "layers": 24, "parts": [{"node": "22222222-2222-4222-8222-222222222222", "machine": 0, "layers": [0, 12]}]}]})
    }

    #[test]
    fn a_result_says_what_it_was_measured_on_and_no_address() {
        let said = setup(&view([Some(50), Some(30)]));
        assert_eq!(said["machines"][0]["gpus"][0], json!({"name": "A", "memory": 16}));
        assert_eq!((&said["machines"][1]["name"], &said["machines"][2]["name"]), (&json!("berta"), &Value::Null));
        assert_eq!((&said["links"][0]["round_trip_us"], &said["models"][0]["parts"][0]["layers"]), (&json!(200), &json!([0, 12])));
        for secret in ["10.0.0.7", "22222222", "11111111", "eth0"] {
            assert!(!said.to_string().contains(secret), "{secret}");
        }
    }

    #[test]
    fn a_loads_energy_is_the_area_under_its_seconds() {
        let level: Vec<(f64, f64)> = (0..20).map(|t| (t as f64, 100.0)).collect();
        assert_eq!(area(&level, 2.5, 12.5), Some(1000.0));
        // (straight between two: half way up at half the time)
        let rises: Vec<(f64, f64)> = (0..=10).map(|t| (t as f64, 10.0 * t as f64)).collect();
        assert!((area(&rises, 2.5, 7.5).unwrap() - 250.0).abs() < 1e-9);
        // (level past the ends, but not for long; too short; a gap; nothing seen)
        assert_eq!(area(&level, 17.0, 21.0), Some(400.0));
        assert_eq!(area(&level, 17.0, 27.0), None);
        assert_eq!(area(&level, 2.0, 4.9), None);
        assert_eq!(area(&[(0.0, 1.0), (1.0, 1.0), (9.0, 1.0), (10.0, 1.0)], 0.5, 9.5), None);
        assert_eq!(area(&[], 0.0, 10.0), None);
    }

    #[test]
    fn a_load_says_what_each_machine_did() {
        let seen = |watts: [Option<u32>; 2]| -> Vec<(f64, Vec<Now>)> { (0..11).map(|t| (t as f64, now(&view(watts)))).collect() };
        let said = told(&seen([Some(50), Some(30)]), [0.0, 10.0], 100);
        assert_eq!(said["machines"][0], json!({"load_pct": 75.0, "heat_max_c": 71.0, "joules": 1500.0}));
        assert_eq!(said["machines"][1]["joules"], 300.0);
        // (the third says nothing of a GPU: the energy of all is not known)
        assert_eq!((&said["machines"][2]["joules"], &said["joules_per_token"]), (&Value::Null, &Value::Null));
        let two: Vec<(f64, Vec<Now>)> = seen([Some(50), Some(30)]).into_iter().map(|(t, n)| (t, n[..2].to_vec())).collect();
        assert_eq!(told(&two, [0.0, 10.0], 100)["joules_per_token"], 18.0);
        assert_eq!(told(&two, [0.0, 10.0], 0)["joules_per_token"], Value::Null);
        // (one of two GPUs does not say its power: nor does the machine)
        assert_eq!(told(&seen([None, Some(30)]), [0.0, 10.0], 100)["machines"][0]["joules"], Value::Null);
        assert_eq!(told(&[], [0.0, 10.0], 100), json!({"machines": [], "joules_per_token": null}));
    }

    /// A machine of a cluster that proves itself, and then another program in its place on the same port: the key is in each request on a connection that was proved, and in
    /// nothing the other program is sent, which is one challenge and no more. The watch ends, and every request after says why.
    #[test]
    fn the_key_is_sent_on_proved_connections_alone() {
        use std::io::{Read, Write};
        // (a request's head, or what came of one before the other side closed or said nothing for a while)
        fn head(c: &mut std::net::TcpStream) -> String {
            c.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
            let (mut got, mut byte) = (Vec::new(), [0u8]);
            while !got.ends_with(b"\r\n\r\n") && c.read(&mut byte).is_ok_and(|n| n == 1) {
                got.push(byte[0]);
            }
            String::from_utf8_lossy(&got).into_owned()
        }
        fn answer(c: &mut std::net::TcpStream, connection: &str, body: &str) {
            let n = body.len();
            let _ = c.write_all(
                format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {n}\r\nConnection: {connection}\r\n\r\n{body}").as_bytes(),
            );
        }
        // (the first look of `OwnGlyd::at`, a request, the watch's first record: then the port is the other program's)
        const PROVED: usize = 3;
        let port_of = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = port_of.local_addr().unwrap();
        let heard: Arc<Mutex<[Vec<String>; 2]>> = Default::default();
        let hears = heard.clone();
        std::thread::spawn(move || {
            for (k, c) in port_of.incoming().flatten().enumerate() {
                let (mut c, other) = (c, k >= PROVED);
                let first = head(&mut c);
                if let Some(challenge) = first.split("challenge=").nth(1).and_then(|r| r.split('&').next()) {
                    let proof = if other { "0".repeat(64) } else { crate::service::tests::serve_proof_for_test(addr.port(), challenge) };
                    answer(&mut c, "keep-alive", &json!({"status": "ok", "proof": proof}).to_string());
                    hears.lock().unwrap()[usize::from(other)].push(first);
                } else {
                    hears.lock().unwrap()[usize::from(other)].extend([String::new(), first]);
                    answer(&mut c, "close", &view([Some(1), Some(1)]).to_string());
                    continue;
                }
                let second = head(&mut c);
                answer(&mut c, "close", &view([Some(1), Some(1)]).to_string());
                hears.lock().unwrap()[usize::from(other)].push(second);
            }
        });
        let url = format!("http://{addr}");
        let own = Arc::new(crate::service::OwnGlyd::at(addr).unwrap());
        let client = || crate::net::Client::own(own.clone(), "the-key", |b| b.timeout_global(Some(Duration::from_secs(20))));
        let ours = client();
        assert!(super::super::get_json_by(&ours, &format!("{url}{PATH}")).is_some_and(|v| v["machines"].is_array()));
        let watch = Watch::start(client(), Some(own.clone()), &url).expect("a machine of a cluster");
        let until = std::time::Instant::now() + Duration::from_secs(20);
        // (each connection's two parts: the challenge, and what came after it)
        let told = |of: usize| heard.lock().unwrap()[of].clone();
        while told(1).len() < 2 {
            assert!(std::time::Instant::now() < until, "nothing came to the other program");
            std::thread::sleep(Duration::from_millis(20));
        }
        let keys = |all: &[String]| all.iter().filter(|r| r.contains("the-key")).count();
        assert_eq!(keys(&told(1)), 0, "{:?}", told(1));
        while !watch.thread.as_ref().unwrap().is_finished() {
            assert!(std::time::Instant::now() < until, "the watch goes on");
            std::thread::sleep(Duration::from_millis(20));
        }
        let why = own.refused().expect("no reason").to_string();
        assert!(why.contains("does not prove this account's secret") && !why.contains("the-key"), "{why}");
        for _ in 0..3 {
            let said = ours.get(&url).unwrap().call().unwrap_err().to_string();
            assert!(said.contains(&why), "{said}");
        }
        let [proved, other] = [told(0), told(1)];
        assert_eq!(keys(&proved), PROVED - 1, "{proved:?}");
        assert!(proved.iter().step_by(2).all(|r| r.starts_with("GET /health?challenge=") && !r.contains("the-key")), "{proved:?}");
        assert_eq!((other.len(), keys(&other), other[1].as_str()), (2, 0, ""), "{other:?}");
        assert!(other[0].starts_with("GET /health?challenge="), "{other:?}");
    }
}
