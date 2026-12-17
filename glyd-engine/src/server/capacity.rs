//! `POST /v1/glyd/capacity/benchmark` (#589): a short self-benchmark, so that the capacity profile (`ops::Steps::profile`, in `/v1/glyd/status`'s
//! `capacity.profile`) has this server's steps to be fitted from before users' requests come. The account's own route (this computer's own address and its
//! secret in X-Glyd-Auth, as the KV files' routes; `dispatch` made the check). It runs a few rounds of made-up sequences through the scheduler as any
//! request's are: one sequence, then as many as the scheduler runs at once, at a short and at a longer prompt, each writing `TOKENS` tokens. It does not run
//! while users' sequences run or wait, unless `{"force": true}`, and one runs at a time.

use super::*;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

/// The tokens each made-up sequence writes.
const TOKENS: usize = 32;
/// The most time one round may take before its sequences are ended and the benchmark answers what it has.
const ROUND: Duration = Duration::from_secs(120);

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
    let force = match json_body(req).map(|b| if b.is_empty() { Some(Value::Null) } else { std::str::from_utf8(&b).ok().and_then(|t| json::parse(t).ok()) }) {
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
    if running + waiting > 0 && !force {
        return answer(
            s,
            409,
            error_body(
                &format!("{running} sequences run and {waiting} wait: the benchmark would share the steps with them ({{\"force\": true}} runs it anyway)"),
                409,
            ),
        );
    }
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
                salt: seed | 1,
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
        let mut done = 0;
        for (events, abort) in &ends {
            loop {
                match events.recv_timeout(ROUND.saturating_sub(t0.elapsed())) {
                    Ok(crate::sched::Ev::End(_)) => {
                        done += 1;
                        break;
                    }
                    Ok(_) => {}
                    Err(_) => {
                        abort.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        }
        ran.push(format!("{{\"rows\":{rows},\"prompt_tokens\":{prompt},\"tokens\":{TOKENS},\"ended\":{done},\"seconds\":{:.3}}}", t0.elapsed().as_secs_f64()));
        if done < rows || s.gone() {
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
}
