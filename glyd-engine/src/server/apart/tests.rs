use super::*;
use crate::runtime::context::Context;
use crate::sched::tests::{collect, reference, Fake};
use crate::sched::{Finish, Sched};
use std::io::Cursor;

fn args(line: &str) -> crate::args::Args {
    crate::args::Args::from(line.split_whitespace().map(str::to_string))
}

/// An engine of the made-up model with its host tier on, on a thread of its own: its server's parts, its queue, and the prompt tokens it has run.
fn engine(name: &str) -> (Arc<Shared>, Sender<Job>, Arc<AtomicUsize>) {
    engine_in(name, Context::new())
}

fn engine_in(name: &str, rt: Arc<Context>) -> (Arc<Shared>, Sender<Job>, Arc<AtomicUsize>) {
    rt.tell_cached.store(true, Relaxed);
    let f = Fake::new(64, 32);
    let (window, ran) = (f.store.len() * PAGE, f.prefilled.clone());
    let shared = Arc::new(Shared {
        tok: crate::tok::tests::toy(&[" w1", " w2"]),
        chat: None,
        name: name.to_string(),
        defaults: Default::default(),
        window,
        vocab: 2048,
        operator: Default::default(),
        refused: &[],
        rt: rt.clone(),
    });
    let (tx, rx) = std::sync::mpsc::channel();
    let (sh, out) = (shared.clone(), tx.clone());
    std::thread::spawn(move || super::super::work_with(&mut Sched::new(f, 1).in_context(rt).host_tier(1 << 20), sh, &rx, &out));
    (shared, tx, ran)
}

/// `engine` as the writing side, whose prompts `peer` reads; a handover for any whole block.
fn writer(peer: impl Peer + 'static) -> (Arc<Shared>, Sender<Job>, Arc<AtomicUsize>) {
    writer_in(peer, Context::new())
}

fn writer_in(peer: impl Peer + 'static, rt: Arc<Context>) -> (Arc<Shared>, Sender<Job>, Arc<AtomicUsize>) {
    let e = engine_in("m", rt);
    assert!(e.0.rt.apart.set(Arc::new(Apart::new(Side::Answers, Some(Box::new(peer)), 1))).is_ok());
    e
}

fn loopback(at: SocketAddr) -> Loopback {
    Loopback { at, key: crate::service::handover_key().unwrap() }
}

fn prompt(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 1 + (seed * 7919 + i * 104_729) % 2000).collect()
}

/// A prompt asked of the engine, as a request's thread does: its reply, how it ended, and the tokens said to have been cached.
fn ask(sh: &Shared, tx: &Sender<Job>, p: &[u32], n: usize, scope: u64) -> (Vec<u32>, Finish, u32) {
    let params = crate::sampler::Params { temperature: 0.0, ..Default::default() };
    let reply = Reply { params, max_new: n, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
    let h = super::super::Remote { tx: tx.clone(), window: sh.window }.start_in(p, Vec::new(), &reply, (scope, 0, 0)).unwrap();
    let (out, end) = collect(&h.events);
    (out, end, h.cached.load(Relaxed))
}

/// The writing side's counts once no room is open: the prompts handed over, their tokens, and those read alone by why.
fn counts(sh: &Shared) -> (u64, u64, Vec<(&'static str, u64)>) {
    let kept = &sh.rt.figures.kv_host.reserved;
    let until = Instant::now() + Duration::from_secs(10);
    while kept.load(Relaxed) > 0 {
        assert!(Instant::now() < until, "{} bytes are kept still", kept.load(Relaxed));
        std::thread::sleep(Duration::from_millis(5));
    }
    let a = sh.rt.apart.get().unwrap();
    let alone = lock(&a.alone).iter().map(|(&k, &n)| (k, n)).collect();
    (a.prompts.load(Relaxed), a.tokens.load(Relaxed), alone)
}

/// #202: two engines, one reading the prompts and one writing the answers, over a real connection: the tokens are one process's; the writing side runs only what
/// is after the last whole block; a conversation's next turn sends only the blocks the writing side has not; another scope finds none of them.
#[test]
fn a_prompt_read_by_one_server_is_answered_by_the_other_as_by_one() {
    let (reads, rtx, read) = engine("m");
    let at = listen(&reads, &rtx, "127.0.0.1:0".parse().unwrap()).unwrap();
    let (sh, tx, ran) = writer(loopback(at));
    let p = prompt(1, 200);
    assert_eq!(ask(&sh, &tx, &p, 20, 7), (reference(&p, 20), Finish::Length, 0));
    assert_eq!(counts(&sh), (1, 192, vec![]));
    assert_eq!((read.load(Relaxed), ran.load(Relaxed)), (192, 8));
    // the next turn: the first 13 blocks (the prompt's and the reply's first) are the writing side's own
    let next: Vec<u32> = [&p[..], &reference(&p, 20)[..], &prompt(2, 60)[..]].concat();
    assert_eq!(ask(&sh, &tx, &next, 12, 7), (reference(&next, 12), Finish::Length, 13 * PAGE as u32));
    assert_eq!(counts(&sh), (2, 192 + 4 * PAGE as u64, vec![]));
    // another scope: read anew, on both sides
    let before = read.load(Relaxed);
    assert_eq!(ask(&sh, &tx, &p, 20, 8), (reference(&p, 20), Finish::Length, 0));
    assert_eq!((counts(&sh).0, read.load(Relaxed) - before), (3, 192));
    // held already, and a prompt of no whole block: nothing to hand over
    assert_eq!(ask(&sh, &tx, &p, 5, 7).0, reference(&p, 5));
    assert_eq!(ask(&sh, &tx, &p[..9], 5, 7).0, reference(&p[..9], 5));
    assert_eq!(counts(&sh).2, vec![("held", 1), ("short", 1)]);
    let v = json::parse(&crate::sched::stats_json_of(&sh.rt)).unwrap();
    let h = v.get("handover").unwrap();
    assert_eq!((h.get("role").and_then(Value::as_str), h.get("prompts").and_then(Value::as_u64)), (Some("answers"), Some(3)));
}

/// A reading side of a test's making.
struct Made<F>(F);

impl<F: Fn(&Order) -> Result<Sent, Fault> + Send + Sync> Peer for Made<F> {
    fn ask(&self, order: &Order, _: &Arc<AtomicBool>) -> Result<Box<dyn KvSource>, Fault> {
        (self.0)(order).map(|s| Box::new(s) as Box<dyn KvSource>)
    }
}

/// A transfer as it comes: its header, its blocks, and how it ends.
struct Sent {
    header: Header,
    tokens: Vec<u32>,
    blocks: Vec<Block>,
    end: Result<(), String>,
}

impl KvSource for Sent {
    fn take(
        &mut self,
        _: Limits,
        accept: &mut dyn FnMut(&Header, &[u32]) -> Result<(), String>,
        place: &mut dyn FnMut(Block) -> Result<(), String>,
    ) -> Result<Receipt, String> {
        accept(&self.header, &self.tokens)?;
        for b in &self.blocks {
            place(b.clone())?;
        }
        self.end.clone().map(|()| Receipt { blocks: self.blocks.len() as u32, bytes: 0 })
    }
}

/// The whole and right transfer for `order` (a block of the made-up model is its tokens).
fn right(o: &Order) -> Sent {
    let root = crate::kv::block_root(o.scope);
    let tokens = o.tokens[o.from * PAGE..].to_vec();
    let names = crate::kv::block_names(root, &o.tokens, &[]);
    let blocks = tokens
        .chunks_exact(PAGE)
        .zip(&names[o.from..])
        .map(|(t, &key)| Block { key, bytes: t.iter().flat_map(|t| t.to_le_bytes()).collect(), states: None })
        .collect();
    Sent { header: header(&o.about, Form::Bf16, root), tokens, blocks, end: Ok(()) }
}

/// #202: whatever goes wrong, the writing side reads the prompt itself: the reply is the one it would have made alone, no room stays kept, and why is counted.
#[test]
fn every_failure_ends_with_the_prompt_read_where_it_is_answered() {
    type Way = (&'static str, u64, fn(&Order) -> Result<Sent, Fault>);
    let ways: Vec<Way> = vec![
        ("", 1, |o| Ok(right(o))),
        ("peer", 0, |_| Err(Fault::Lost("not there".into()))),
        ("refused", 0, |_| Err(Fault::Refused("another model".into()))),
        ("peer", 0, |o| {
            let mut s = right(o);
            s.blocks.truncate(2);
            s.end = Err("the transfer ends before it is done".into());
            Ok(s)
        }),
        ("peer", 0, |o| {
            let mut s = right(o);
            s.blocks.pop();
            Ok(s)
        }),
        ("peer", 0, |o| {
            let mut s = right(o);
            s.header.level = "another".into();
            Ok(s)
        }),
        ("peer", 0, |o| {
            let mut s = right(o);
            s.header.form = "neither".into();
            Ok(s)
        }),
        ("peer", 0, |o| Ok(right(&Order { scope: o.scope + 1, ..o.clone() }))),
        ("peer", 0, |o| {
            let mut s = right(o);
            s.blocks[1].key ^= 1;
            Ok(s)
        }),
        ("peer", 0, |o| {
            let mut s = right(o);
            s.tokens[3] += 1;
            Ok(s)
        }),
        ("refused", 0, |o| {
            let mut s = right(o);
            s.blocks[3].bytes.pop();
            Ok(s)
        }),
    ];
    for (i, (why, handed, way)) in ways.into_iter().enumerate() {
        let (sh, tx, _) = writer(Made(way));
        let p = prompt(3, 100);
        assert_eq!(ask(&sh, &tx, &p, 10, 1), (reference(&p, 10), Finish::Length, 0), "way {i}");
        let (prompts, _, alone) = counts(&sh);
        assert_eq!((prompts, alone), (handed, if why.is_empty() { vec![] } else { vec![(why, 1)] }), "way {i}");
    }
}

/// /stats of a server that does not tell what was found in its cache: a prompt held already, one handed over and one that found nobody look the same but for the
/// last failure's word, whose words and numbers are left out with every count that depends on the cache.
#[test]
fn what_the_cache_holds_is_not_told_where_the_server_does_not_tell_it() {
    let (sh, tx, _) = writer(Made(|o: &Order| if o.scope == 9 { Err(Fault::Lost("123 bytes".into())) } else { Ok(right(o)) }));
    let field = |tell: bool, room: u64| {
        let v = json::parse(&format!("{{{}}}", &sh.rt.apart.get().unwrap().stats_field(tell, room)[1..])).unwrap();
        json::to_compact(v.get("handover").unwrap())
    };
    let p = prompt(8, 100);
    ask(&sh, &tx, &p[..9], 2, 1);
    let quiet = r#"{"role":"answers","prompts":null,"tokens":null,"alone":{"short":1},"room_bytes":null,"last_failure":null}"#;
    assert_eq!(field(false, 0), quiet);
    ask(&sh, &tx, &p, 2, 1);
    assert_eq!(field(false, 4096), quiet, "handed over");
    ask(&sh, &tx, &p, 2, 1);
    assert_eq!(field(false, 0), quiet, "held already");
    assert_eq!(field(true, 64), r#"{"role":"answers","prompts":1,"tokens":96,"alone":{"held":1,"short":1},"room_bytes":64,"last_failure":null}"#);
    ask(&sh, &tx, &p, 2, 9);
    assert_eq!(field(false, 0), quiet.replace(r#""last_failure":null"#, r#""last_failure":"peer""#));
    assert!(field(true, 0).contains(r#""last_failure":"123 bytes""#));
    sh.rt.tell_cached.store(false, Relaxed);
    assert!(crate::sched::stats_json_of(&sh.rt).contains(r#""room_bytes":null,"last_failure":"peer""#));
}

/// The tokens /metrics says were charged to API keys.
fn charged(sh: &Shared) -> u64 {
    let life = crate::ops::Life::default();
    let text = crate::ops::render_of(&sh.rt, &crate::ops::State { model: "m", ready: true, life: &life, engine: true });
    let of = |l: &str| l.starts_with("glyd_key_tokens_total{").then(|| l.rsplit(' ').next().unwrap().parse::<f64>().unwrap() as u64);
    text.lines().filter_map(of).sum()
}

/// Over two servers a key is charged what one server charges it, by the one that writes the answer: for a prompt handed over, for the same one held already, and
/// for one whose handover failed. The reading side counts nothing to a key.
#[test]
fn a_key_is_charged_for_a_prompt_once_over_the_two_servers() {
    let ruled = || {
        let rt = Context::new();
        let keys = crate::ops::KeyPolicy { keys: Vec::new(), other: crate::ops::KeyRule::new("other") };
        rt.admission.set(crate::ops::Admission { keys: Some(keys), ..Default::default() }).unwrap();
        rt
    };
    let p = prompt(9, 200);
    let asks = |sh: &Shared, tx: &Sender<Job>| {
        super::super::as_caller(Some("Bearer k"), || {
            [0; 2].map(|_| {
                assert_eq!(ask(sh, tx, &p, 6, 3).0, reference(&p, 6));
                charged(sh)
            })
        })
    };
    let (one, tx, _) = engine_in("m", ruled());
    let alone = asks(&one, &tx);
    assert!(alone[0] >= 200 && alone[1] < 2 * alone[0], "{alone:?}");
    let (reads, rtx, _) = engine_in("m", ruled());
    let at = listen(&reads, &rtx, "127.0.0.1:0".parse().unwrap()).unwrap();
    let (sh, tx, _) = writer_in(loopback(at), ruled());
    assert_eq!((asks(&sh, &tx), counts(&sh).0, charged(&reads)), (alone, 1, 0));
    let (sh, tx, _) = writer_in(Made(|_: &Order| Err(Fault::Lost("not there".into()))), ruled());
    assert_eq!((asks(&sh, &tx), counts(&sh).0), (alone, 0));
}

/// A server that listens at the address and does `f` with each connection.
fn stands_in(f: impl Fn(TcpStream, SocketAddr) + Send + 'static) -> SocketAddr {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let at = l.local_addr().unwrap();
    std::thread::spawn(move || l.incoming().flatten().for_each(|c| f(c, at)));
    at
}

/// The same over a real connection: nobody there, one that says nothing, one that is not this account's (which is sent nothing of the prompt), one that dies in the
/// middle of the transfer; and a reading side of another model, which says so. One that was not there is not asked again at once.
#[test]
fn a_reading_side_that_is_not_there_or_stops_is_done_without() {
    let p = prompt(4, 100);
    let alone = |at: SocketAddr, why: &'static str| {
        let (sh, tx, _) = writer(loopback(at));
        assert_eq!(ask(&sh, &tx, &p, 10, 1), (reference(&p, 10), Finish::Length, 0), "{why}");
        assert_eq!(counts(&sh), (0, 0, vec![(why, 1)]));
        (sh, tx)
    };
    // (port 1: the system gives it to no server that asks for any port)
    let (sh, tx) = alone(SocketAddr::from(([127, 0, 0, 1], 1)), "peer");
    assert_eq!(ask(&sh, &tx, &prompt(5, 100), 3, 1).0, reference(&prompt(5, 100), 3));
    assert_eq!(counts(&sh).2, vec![("peer", 2)]);
    alone(
        stands_in(|c, _| {
            std::thread::sleep(GREET + Duration::from_secs(1));
            drop(c);
        }),
        "peer",
    );
    let (saw, seen) = std::sync::mpsc::channel();
    alone(
        stands_in(move |mut c, at| {
            assert!(greet_answers(&mut c, [1; 32], at).is_err());
            let mut rest = Vec::new();
            let _ = c.read_to_end(&mut rest);
            let _ = saw.send(rest);
        }),
        "peer",
    );
    assert_eq!(seen.recv().unwrap(), Vec::<u8>::new(), "nothing after the greeting");
    alone(
        stands_in(|mut c, at| {
            let proofs = greet_answers(&mut c, crate::service::handover_key().unwrap(), at).unwrap();
            let o = Order::read(&mut c, &proofs, 1 << 20).unwrap();
            answer(&mut c, &Ok(o.about.clone())).unwrap();
            let all = right(&o);
            let mut w = kvwire::Wire::new(c);
            w.register(&all.header, &all.tokens).unwrap();
            w.post(&all.blocks[0]).unwrap();
        }),
        "peer",
    );
    let (other, otx, _) = engine("another");
    let at = listen(&other, &otx, "127.0.0.1:0".parse().unwrap()).unwrap();
    let (sh, _tx) = alone(at, "refused");
    let said = lock(&sh.rt.apart.get().unwrap().failed).clone().unwrap().1;
    assert!(said.contains("not the same in: model") && said.contains("another"), "{said}");
}

/// A request that ends while its prompt is being handed over ends at once, and its room is given back.
#[test]
fn a_request_that_ends_ends_its_handover() {
    let (sh, tx, _) = writer(loopback(stands_in(|c, _| {
        std::thread::sleep(Duration::from_secs(5));
        drop(c);
    })));
    let reply = Reply { params: Default::default(), max_new: 5, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
    let h = super::super::Remote { tx, window: sh.window }.start(&prompt(6, 100), &reply).unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let t = Instant::now();
    h.abort.store(true, Relaxed);
    assert_eq!(collect(&h.events).1, Finish::Stopped);
    assert!(t.elapsed() < GREET, "{:?}", t.elapsed());
    assert_eq!(counts(&sh).2, vec![("stopped", 1)]);
}

fn order() -> Order {
    let s = |x: &str| x.to_string();
    let about = About { build: s("1"), model: s("m"), revision: s("r"), level: s("penguin"), pack: s("p"), engine: s("bytes-64") };
    Order { about, scope: u64::MAX - 1, from: 1, priority: -3, tokens: (0..48).collect() }
}

/// An order reads back as written; with any byte changed or cut short it is refused, and so are one past the bound, one of no whole blocks and one that asks for none
/// of its own; a length past the bound is refused before its bytes are waited for. What another connection's order says is not this one's.
#[test]
fn an_order_reads_back_as_written_and_refuses_damage() {
    let at: SocketAddr = "127.0.0.1:8100".parse().unwrap();
    let p = proofs([7; 32], at, &[1; 32], &[2; 32]);
    let o = order();
    let b = o.bytes(&p);
    assert_eq!(Order::read(&mut Cursor::new(&b), &p, 48), Ok(o.clone()));
    for i in 0..b.len() {
        let mut d = b.clone();
        d[i] ^= 0x20;
        assert!(Order::read(&mut Cursor::new(&d), &p, 48).is_err(), "byte {i} changed and read");
        assert!(Order::read(&mut Cursor::new(&b[..i]), &p, 48).is_err(), "{i} bytes read as an order");
    }
    let refused = |o: &Order, most: usize| Order::read(&mut Cursor::new(o.bytes(&p)), &p, most).unwrap_err();
    assert!(refused(&o, 32).contains("past the 32"));
    assert!(refused(&Order { tokens: (0..40).collect(), ..o.clone() }, 48).contains("whole blocks"));
    assert!(refused(&Order { tokens: vec![], ..o.clone() }, 48).contains("whole blocks"));
    assert!(refused(&Order { from: 3, ..o.clone() }, 48).contains("make 3"));
    assert!(Order::read(&mut Cursor::new(u32::MAX.to_le_bytes()), &p, 48).unwrap_err().contains("past"));
    for other in [
        proofs([8; 32], at, &[1; 32], &[2; 32]),
        proofs([7; 32], "127.0.0.1:8101".parse().unwrap(), &[1; 32], &[2; 32]),
        proofs([7; 32], at, &[1; 32], &[3; 32]),
    ] {
        assert!(Order::read(&mut Cursor::new(&b), &other, 48).unwrap_err().contains("not those that were sent"));
    }
    // and the answer to one
    let mut said = Vec::new();
    answer(&mut said, &Ok(o.about.clone())).unwrap();
    assert_eq!(answered(&mut Cursor::new(&said)), Ok(o.about.clone()));
    said.clear();
    answer(&mut said, &Err("no".into())).unwrap();
    assert!(matches!(answered(&mut Cursor::new(&said)), Err(Fault::Refused(why)) if why.ends_with(": no")));
    assert!(matches!(answered(&mut Cursor::new([0, 255, 255, 255, 255])), Err(Fault::Lost(why)) if why.contains("past")));
    let other = About { level: "wren".into(), pack: "q".into(), ..o.about.clone() };
    assert!(o.about.same(&other).unwrap_err().contains("level, pack"));
}

/// The two know each other by the account's secret for the address dialled: with another key, or by way of another address, neither goes on.
#[test]
fn the_two_sides_prove_themselves_for_the_address_dialled() {
    let greet = |theirs: [u8; 32], dialled: Option<SocketAddr>| {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let other = std::thread::spawn(move || greet_answers(&mut l.accept().unwrap().0, theirs, at).map(|p| p.mac("order", b"x")));
        let mine = greet_prompts(&mut TcpStream::connect(at).unwrap(), [5; 32], dialled.unwrap_or(at)).map(|p| p.mac("order", b"x"));
        (mine, other.join().unwrap())
    };
    let (a, b) = greet([5; 32], None);
    assert!(a.is_ok() && a == b);
    for (a, b) in [greet([6; 32], None), greet([5; 32], Some("127.0.0.1:1".parse().unwrap()))] {
        assert!(a.unwrap_err().contains("did not prove") && b.is_err());
    }
}

/// A role is taken with an address of this computer, and refused with none, with another's, and with what does not go with it; a server without one does both.
#[test]
fn a_role_is_asked_for_with_an_address_of_this_computer() {
    let of = |line: &str| asked(&args(line)).map_err(|r| r.to_string());
    assert_eq!((of("serve m"), of("serve m --role both")), (Ok(None), Ok(None)));
    assert_eq!(of("serve m --role prompts --handover 127.0.0.1:8100"), Ok(Some((Side::Prompts, "127.0.0.1:8100".parse().unwrap()))));
    assert_eq!(of("serve m --role answers --handover [::1]:8100"), Ok(Some((Side::Answers, "[::1]:8100".parse().unwrap()))));
    for (line, why) in [
        ("--role reader --handover 127.0.0.1:1", "not a role"),
        ("--role prompts", "no --handover"),
        ("--handover 127.0.0.1:1", "itself"),
        ("--role prompts --handover 0.0.0.0:8100", "this computer alone"),
        ("--role answers --handover 192.168.1.4:8100", "this computer alone"),
        ("--role answers --handover 127.0.0.1:0", "this computer alone"),
        ("--role answers --handover here", "not an address"),
        ("--role answers --handover 127.0.0.1:1 --with n", "two models"),
        ("--role answers --handover 127.0.0.1:1 --exact-replies", "one process"),
        ("--role answers --handover 127.0.0.1:1 --kv-host-memory 0", "host tier"),
    ] {
        let said = of(&format!("serve m {line}")).unwrap_err();
        assert!(said.contains(why), "{line}: {said}");
    }
}
