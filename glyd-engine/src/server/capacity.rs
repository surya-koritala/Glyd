//! `POST /v1/glyd/capacity/benchmark` (#589): a short self-benchmark, so that the capacity profile (`ops::Steps::profile`, in `/v1/glyd/status`'s
//! `capacity.profile`) has this server's steps to be fitted from before users' requests come. The account's own route (this computer's own address and its
//! secret in X-Glyd-Auth, as the KV files' routes; `dispatch` made the check). It runs a few rounds of made-up sequences through the scheduler as any
//! request's are: one sequence, then as many as the scheduler runs at once, at a short and at a longer prompt, each writing `TOKENS` tokens. It does not run
//! while users' requests are present (counted from the moment one is accepted, before its first step) or their sequences run or wait, unless
//! `{"force": true}`, and one runs at a time. A user who arrives while it runs ends it: its sequences are stopped at their next step, and it answers the
//! rounds it measured, the last marked `"yielded": true` (#1287).

use super::*;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// The tokens each made-up sequence writes.
const TOKENS: usize = 32;
/// The most time one round may take before its sequences are ended and the benchmark answers what it has.
const ROUND: Duration = Duration::from_secs(120);
/// How often a round looks for a user who arrived, between its sequences' events.
const LOOK: Duration = Duration::from_millis(10);

static RUNNING: AtomicBool = AtomicBool::new(false);

/// The rounds the benchmark runs: (sequences at once, prompt tokens), each prompt at most half the context and at least a block.
pub(super) fn rounds(users: usize, window: usize) -> Vec<(usize, usize)> {
    let mut rows = vec![1, users.max(1)];
    rows.dedup();
    let mut lengths = vec![256.min(window / 4), 4096.min(window / 2)];
    lengths.dedup();
    lengths.retain(|&l| l >= 16 && l + TOKENS < window);
    rows.iter().flat_map(|&r| lengths.iter().map(move |&l| (r, l))).collect()
}

pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    let answer = |s: &mut dyn Conn, code: u16, body: String| respond_with(s, code, "application/json", cors, body.as_bytes());
    let force = match json_body(req).map(|b| if b.is_empty() { Some(Value::Null) } else { read_json(req, b) }) {
        Ok(Some(Value::Null)) => false,
        Ok(Some(v @ Value::Object(_))) => match v.get("force") {
            None => false,
            Some(Value::Bool(f)) => *f,
            Some(_) => return answer(s, 400, error_body("force: true or false", 400)),
        },
        Ok(_) => return answer(s, 400, error_body("the body is a JSON object ({\"force\": true}) or empty", 400)),
        Err((code, why)) => return answer(s, code, error_body(&why, code)),
    };
    let (running, waiting) = (sh.rt.sched[5].load(Relaxed), sh.rt.sched[6].load(Relaxed));
    let present = sh.rt.users.load(Relaxed);
    if (present > 0 || running + waiting > 0) && !force {
        return answer(
            s,
            409,
            error_body(
                &format!(
                    "{present} users' requests are being answered ({running} sequences run and {waiting} wait): the benchmark would share the steps with them ({{\"force\": true}} runs it anyway)"
                ),
                409,
            ),
        );
    }
    // (a user who arrives from now on ends the benchmark; with force, those present at its start are beside it)
    let arrived = || sh.rt.users.load(Relaxed) > present;
    if RUNNING.swap(true, Ordering::AcqRel) {
        return answer(s, 409, error_body("a self-benchmark is running: one runs at a time", 409));
    }
    let users = sh.rt.figures.capacity.users.load(Relaxed) as usize;
    let mut ran = Vec::new();
    let mut seed = crate::service::now_secs() ^ 0x9e37_79b9_7f4a_7c15;
    for (rows, prompt) in rounds(users, sh.window) {
        let t0 = Instant::now();
        let mut ends = Vec::new();
        for _ in 0..rows {
            // (a prompt of tokens no request shares: none of it is in the cache, and it leaves nothing a request finds, in a scope of its own)
            let tokens: Vec<u32> = (0..prompt)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    (seed % (sh.vocab.max(2) as u64 - 1)) as u32 + 1
                })
                .collect();
            let (out, events) = std::sync::mpsc::channel();
            let abort = Arc::new(AtomicBool::new(false));
            let sub = crate::sched::Submit {
                prompt: tokens,
                reply: crate::sched::Reply { max_new: TOKENS, ignore_eos: true, ..Default::default() },
                out,
                abort: abort.clone(),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: seed | 1,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            };
            if tx.send(Job::Seq(sub)).is_err() {
                RUNNING.store(false, Ordering::Release);
                return answer(s, 503, error_body("the engine is not running", 503));
            }
            ends.push((events, abort));
        }
        let (mut done, mut yielded) = (0, false);
        'round: for (events, abort) in &ends {
            loop {
                if arrived() {
                    yielded = true;
                    break 'round;
                }
                let left = ROUND.saturating_sub(t0.elapsed());
                match events.recv_timeout(left.min(LOOK)) {
                    Ok(crate::sched::Ev::End(_)) => {
                        done += 1;
                        break;
                    }
                    Ok(_) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) if !left.is_zero() => {}
                    Err(_) => {
                        abort.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        }
        let yielded_field = if yielded { ",\"yielded\":true" } else { "" };
        ran.push(format!(
            "{{\"rows\":{rows},\"prompt_tokens\":{prompt},\"tokens\":{TOKENS},\"ended\":{done},\"seconds\":{:.3}{yielded_field}}}",
            t0.elapsed().as_secs_f64()
        ));
        if yielded || done < rows || s.gone() {
            for (_, abort) in &ends {
                abort.store(true, Ordering::Release);
            }
            break;
        }
    }
    RUNNING.store(false, Ordering::Release);
    let lengths = sh.rt.figures.capacity.lengths();
    let profile = crate::monitor::profile(&sh.rt, users as u64, &lengths);
    answer(s, 200, format!("{{\"rounds\":[{}],\"profile\":{profile}}}", ran.join(",")))
}

#[cfg(test)]
mod tests {
    use crate::sched::tests::Fake;

    /// The benchmark runs one at a time in a process (`RUNNING`): the tests that run it take turns.
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn post(addr: std::net::SocketAddr, body: &str, auth: bool) -> (u16, String) {
        use std::io::{Read, Write};
        let path = "/v1/glyd/capacity/benchmark";
        let mac = crate::service::control_auth(crate::service::tests::SECRET, addr.port(), "POST", path, body, crate::service::now_secs());
        let auth = if auth { format!("X-Glyd-Auth: {mac}\r\n") } else { String::new() };
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let head =
            format!("POST {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
        c.write_all(format!("{head}{body}").as_bytes()).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), rest.to_string())
    }

    /// Returns once no request is there and no sequence runs or waits, by the figures that the benchmark looks at. A reply is with its client a moment before the
    /// scheduler's round that ended it writes them, and a benchmark asked for in that moment is refused.
    fn idle(rt: &crate::runtime::context::Context) {
        use std::sync::atomic::Ordering::Relaxed;
        let since = std::time::Instant::now();
        let left = || (rt.users.load(Relaxed), rt.sched[5].load(Relaxed), rt.sched[6].load(Relaxed));
        while left() != (0, 0, 0) {
            assert!(since.elapsed().as_secs() < 20, "requests, sequences that run and that wait: {:?}", left());
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// The rounds: one sequence then the scheduler's most, at a short and a longer prompt, each within the context.
    #[test]
    fn the_rounds_are_one_row_and_the_most_at_two_lengths() {
        assert_eq!(super::rounds(4, 8192), [(1, 256), (1, 4096), (4, 256), (4, 4096)]);
        assert_eq!(super::rounds(1, 1024), [(1, 256), (1, 512)]);
        assert_eq!(super::rounds(0, 64), [(1, 16)]);
        assert!(super::rounds(2, 16).is_empty(), "no prompt fits beside the tokens written");
    }

    /// The self-benchmark (#589) on the made-up model: the account's secret needed; it runs its rounds and the profile it answers (and `/v1/glyd/status`
    /// then has) is fitted from them; a body it does not take is refused.
    #[test]
    fn the_self_benchmark_fills_the_capacity_profile() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let rt = crate::runtime::context::Context::new();
        let addr = crate::server::tests::serve_fake_in(Fake::new(64, 32), None, 2, false, None, &[], rt.clone());
        assert_eq!(rt.figures.steps.profile(), None, "nothing served yet");
        assert_eq!(post(addr, "", false).0, 403, "the account's own route");
        assert_eq!(post(addr, r#"{"force":"yes"}"#, true).0, 400);
        let (code, body) = post(addr, "", true);
        assert_eq!(code, 200, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        let rounds = v["rounds"].as_array().unwrap();
        assert!(rounds.len() == 4 && rounds.iter().all(|r| r["ended"] == r["rows"]), "{body}");
        assert!(v["profile"]["decode_steps"].as_f64().unwrap() >= 8.0, "{body}");
        assert!(rt.figures.steps.profile().is_some());
    }

    /// A user's request counts from the moment it is accepted, before its first step: the benchmark does not start beside it (#1287).
    #[test]
    fn the_benchmark_does_not_start_beside_a_user_just_accepted() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let rt = crate::runtime::context::Context::new();
        let mut f = Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(100);
        let addr = crate::server::tests::serve_fake_in(f, None, 2, false, None, &[], rt.clone());
        let user = std::thread::spawn(move || crate::server::tests::call(addr, "/v1/completions", r#"{"prompt":" w1 w2 w3","max_tokens":6,"temperature":0}"#));
        let t = std::time::Instant::now();
        while rt.users.load(std::sync::atomic::Ordering::Relaxed) == 0 && t.elapsed().as_secs() < 5 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let (code, body) = post(addr, "", true);
        assert!(code == 409 && body.contains("1 users' requests"), "{code} {body}");
        assert_eq!(user.join().unwrap().0, 200);
    }

    /// A client that only asks for the model list, the Ollama routes' list and a count of tokens is no user: the benchmark runs every round beside it,
    /// without `force` (#1287).
    #[test]
    fn a_client_that_only_lists_models_does_not_end_the_benchmark() {
        use std::io::{Read, Write};
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let rt = crate::runtime::context::Context::new();
        let mut f = Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(5);
        let addr = crate::server::tests::serve_fake_in(f, None, 2, false, None, &[], rt.clone());
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let lister = {
            let stop = stop.clone();
            std::thread::spawn(move || {
                let mut n = 0;
                while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                    for (m, path, body) in [
                        ("GET", "/v1/models", ""),
                        ("GET", "/api/tags", ""),
                        ("POST", "/api/show", r#"{"model":"x"}"#),
                        ("POST", "/v1/messages/count_tokens", r#"{"model":"x","messages":[{"role":"user","content":"hi"}]}"#),
                    ] {
                        let mut c = std::net::TcpStream::connect(addr).unwrap();
                        let head = format!(
                            "{m} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        c.write_all(format!("{head}{body}").as_bytes()).unwrap();
                        let mut raw = Vec::new();
                        let _ = c.read_to_end(&mut raw);
                        n += 1;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                n
            })
        };
        std::thread::sleep(std::time::Duration::from_millis(50));
        let (code, body) = post(addr, "", true);
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        let listed = lister.join().unwrap();
        assert_eq!(code, 200, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        let rounds = v["rounds"].as_array().unwrap();
        assert!(rounds.len() == 4 && rounds.iter().all(|r| r["yielded"] != true && r["ended"] == r["rows"]), "{body}");
        assert!(listed >= 8, "the lister asked {listed} times");
        assert_eq!(rt.users.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    /// A user who arrives while the benchmark runs ends it at once (its sequences stopped, the rounds it measured answered, the last marked yielded), and
    /// is answered as soon as it would be with no benchmark, not after the benchmark's rounds (#1287).
    #[test]
    fn a_user_who_arrives_ends_the_benchmark() {
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let rt = crate::runtime::context::Context::new();
        let mut f = Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(20);
        let addr = crate::server::tests::serve_fake_in(f, None, 1, false, None, &[], rt.clone());
        let ask = |prompt: &str| {
            let asked = std::time::Instant::now();
            let body = format!(r#"{{"prompt":"{prompt}","max_tokens":8,"temperature":0}}"#);
            let (code, reply) = crate::server::tests::call(addr, "/v1/completions", &body);
            assert_eq!(code, 200, "{reply}");
            asked.elapsed()
        };
        let alone = ask(" w4 w5 w6");
        idle(&rt);
        let t = std::time::Instant::now();
        let bench = std::thread::spawn(move || post(addr, "", true));
        std::thread::sleep(std::time::Duration::from_millis(150));
        let waited = ask(" w1 w2 w3");
        let (code, body) = bench.join().unwrap();
        let took = t.elapsed();
        assert_eq!(code, 200, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        let rounds = v["rounds"].as_array().unwrap();
        assert!(rounds.len() < 2 && rounds.last().unwrap()["yielded"] == true, "{body}");
        // (the benchmark's whole run is 2 rounds of 32 steps at least, 8 times the user's 8 tokens; the user's are held to what they take with no benchmark, on this machine)
        let most = 4 * alone + std::time::Duration::from_millis(200);
        assert!(waited < most, "the user waited {waited:?}, {alone:?} with no benchmark (the benchmark took {took:?}): {body}");
    }
}
