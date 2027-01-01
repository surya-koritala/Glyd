//! Every layer across the GPUs of several machines: a group of glyd processes, one on each, whose GPUs are one group of src/dynamic/tp.rs (issue 600; experimental,
//! off unless `glyd serve` is given the `--group-...` options).
//!
//! One machine leads. It has the server, the scheduler and the plan, and tells every other machine's process each step as the GPUs of one machine are told it: a
//! small message (`msg`), answered when that machine's GPUs have run it. The others have no server and choose nothing. The GPUs' own slices go over NCCL, whose ids
//! the leader makes and hands over.
//!
//! The machines talk over TLS 1.3 with keys made of a secret file all of them hold (`link`), on two connections each: one for the steps, one on which both sides say
//! every second that they are there. Before a weight is loaded each machine says what it runs (`msg::Hello`) and the leader refuses, in words, one that is not
//! the same (`judge`).
//!
//! A machine that dies, falls silent or does not answer in time ends the whole group (`Ties::lose`): the connections are closed, the waits in NCCL are stopped, the
//! requests end with an error and every process ends, by itself or (`EXIT`) by force. Started again, the group is a new one: its session, its NCCL ids.
//!
//! What is to come has its place here: `glyd cluster` giving the machines their places in place of the options (`Place`), and the planner counting what a gather
//! costs over the machines' network (`cli::load_group` prints no speed until it does).

mod link;
pub(super) mod msg;

use crate::args::Args;
use crate::dev::Gpu;
use crate::ffi::{err, Error, Result};
use crate::ui::{Done, Refusal};
use link::{Conn, NoConn, Secret, Side};
use msg::{Card, Hello, Load, Role};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

pub(super) use link::Conn as Link;

/// The most machines of a group.
pub const MACHINES: usize = 16;
/// How often each side says it is there, and how long it may be silent before the group ends.
const BEAT: Duration = Duration::from_secs(1);
const SILENT: Duration = Duration::from_secs(10);
/// How long the machines wait for each other at the start.
const GATHER: Duration = Duration::from_secs(600);
/// How long after the group ended a process that did not end by itself is ended.
const EXIT: Duration = Duration::from_secs(30);
/// The connections looked at at once while the leader waits: more are closed.
const LOOKED_AT: usize = 32;
/// The number between two machines' GPUs in a plan over all of them: GPU i of machine k is `k * STRIDE + i`.
const STRIDE: i32 = 1000;
/// What the machines' packs are laid out as: a machine with another would hold other slices.
const LAYOUTS: &str = "glyd-v7";

/// The options, as `serve` takes them.
pub const FLAGS: [&str; 5] = ["group-leader", "group-size", "group-rank", "group-secret", "group-interface"];

/// Where this process is in a group of machines.
pub struct Place {
    /// The leader's address, as it was given and as it is reached.
    pub leader: String,
    at: SocketAddr,
    pub machines: usize,
    /// This machine's place: 0 leads.
    pub machine: usize,
    secret: Secret,
    pub interface: String,
}

/// Whether the command line asks for a group of machines.
pub fn wanted(a: &Args) -> bool {
    FLAGS.iter().any(|f| a.has(f))
}

/// The place the options give this process; None where none is given.
pub fn asked(a: &Args) -> Done<Option<Place>> {
    if !wanted(a) {
        // (whole experts on each GPU are a group's alone)
        if let Some(f) = super::wide::FLAGS.iter().find(|f| a.has(f)) {
            return Err(Refusal::new(format!("--{f} is of a group of machines, and none is given"), "Give it with --group-leader and its options"));
        }
        return Ok(None);
    }
    super::wide::asked(a)?;
    let all = "All five go together: --group-leader HOST:PORT --group-size MACHINES --group-rank THIS_ONE --group-secret FILE --group-interface NAME";
    let given = |f: &str| a.flag(f).map(str::trim).filter(|v| !v.is_empty()).ok_or_else(|| Refusal::new(format!("a group of machines needs --{f}"), all));
    let (leader, size, rank) = (given("group-leader")?, given("group-size")?, given("group-rank")?);
    let (secret, interface) = (given("group-secret")?, given("group-interface")?);
    let machines = size
        .parse::<usize>()
        .ok()
        .filter(|n| (2..=MACHINES).contains(n))
        .ok_or_else(|| Refusal::new(format!("--group-size {size}: not a number of machines from 2 to {MACHINES}"), all))?;
    let machine = rank.parse::<usize>().ok().filter(|k| *k < machines).ok_or_else(|| {
        Refusal::new(format!("--group-rank {rank}: not a place in a group of {machines}"), format!("0 is the leader, then 1 to {}", machines - 1))
    })?;
    // (what a group of machines does not do yet, or does one way)
    for (f, why) in [
        ("split", "it cuts the layers over GPUs, and a group puts every layer across them"),
        ("with", "a group serves one model"),
        ("keep-weights", "a group's weights are its processes' own"),
        ("share-weights", "a group's machines each read their own copy of the model"),
        ("lora", "no adapter runs with the layers across GPUs yet"),
        ("lora-dir", "no adapter runs with the layers across GPUs yet"),
    ] {
        if a.has(f) {
            return Err(Refusal::new(format!("--{f} does not go with a group of machines: {why}"), "Leave one of the two out"));
        }
    }
    if a.flag("collectives").is_some_and(|v| v != "nccl") {
        return Err(Refusal::new("a group of machines gathers with NCCL: glyd's own gathers stay in one machine", "Leave out --collectives"));
    }
    if a.flag("load-mode") == Some("stream") {
        return Err(Refusal::new("--load-mode stream does not go with a group of machines yet", "Leave it out: each machine reads its own copy of the model"));
    }
    let at = leader.to_socket_addrs().ok().and_then(|mut x| x.next()).ok_or_else(|| {
        Refusal::new(
            format!("--group-leader {leader}: not an address and a port this computer can find"),
            "As --group-leader 10.0.0.1:29600: the leader's own address",
        )
    })?;
    if at.ip().is_unspecified() || at.port() == 0 {
        return Err(Refusal::new(
            format!("--group-leader {leader}: every machine needs the leader's own address and port"),
            "Give the address of its private network, as --group-leader 10.0.0.1:29600",
        ));
    }
    let plain = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | ':');
    if interface.len() > 15 || !interface.chars().all(plain) {
        return Err(Refusal::new(format!("--group-interface {interface}: not a network interface's name"), "ip -brief address lists them"));
    }
    let secret = Secret::read(Path::new(secret)).map_err(|why| Refusal::new(format!("--group-secret: {why}"), link::MAKE_SECRET))?;
    Ok(Some(Place { leader: leader.to_string(), at, machines, machine, secret, interface: interface.to_string() }))
}

impl Place {
    pub fn leads(&self) -> bool {
        self.machine == 0
    }

    /// This computer made ready for the group's NCCL, before the library is first asked anything: its sockets on the interface the operator named and no other, and
    /// none of the ways that would leave it (InfiniBand, a network plugin, its status port, an address given for its start).
    pub fn ready_nccl(&self) -> Done<()> {
        if !cfg!(target_os = "linux") {
            return Err(Refusal::unsupported("a group of machines needs Linux on each: NCCL runs there alone", "Start it on Linux machines"));
        }
        if !Path::new("/sys/class/net").join(&self.interface).exists() {
            return Err(Refusal::new(
                format!("--group-interface {}: this computer has no such network interface", self.interface),
                "ip -brief address lists them: name the one on the machines' private network",
            ));
        }
        for (k, v) in [
            ("NCCL_SOCKET_IFNAME", format!("={}", self.interface)),
            ("NCCL_NET", "Socket".into()),
            ("NCCL_NET_PLUGIN", "none".into()),
            ("NCCL_IB_DISABLE", "1".into()),
            ("NCCL_RAS_ENABLE", "0".into()),
        ] {
            std::env::set_var(k, v);
        }
        std::env::remove_var("NCCL_COMM_ID");
        Ok(())
    }
}

/// What ties the group's machines together in this process: why the group ended, once it has, and the connections to close then.
pub(super) struct Ties {
    lost: Mutex<Option<String>>,
    /// The group was ended in good order: a connection that closes after is no loss.
    done: AtomicBool,
    /// The model is loaded on every machine: an end after it is the server's, before it a load that failed.
    serves: AtomicBool,
    socks: Mutex<Vec<TcpStream>>,
    /// A lost group ends the process (`EXIT`; a test's does not).
    ends: bool,
}

impl Ties {
    fn new(ends: bool) -> Arc<Ties> {
        Arc::new(Ties { lost: Mutex::new(None), done: AtomicBool::new(false), serves: AtomicBool::new(false), socks: Mutex::new(Vec::new()), ends })
    }

    /// The group is over, and why; the first word stands. The connections close, so every machine's wait on one ends too.
    pub fn lose(&self, why: &str) {
        if self.done.load(Ordering::Acquire) {
            return;
        }
        {
            let mut l = self.lost.lock().unwrap_or_else(|e| e.into_inner());
            if l.is_some() {
                return;
            }
            *l = Some(why.to_string());
        }
        self.close();
        if self.ends {
            eprintln!("glyd: the group of machines ended: {}", crate::ui::clean(why));
            crate::runtime::context::Context::current().fail(why);
            // (a thread may wait in the driver or in NCCL for ever: the process does not wait for it)
            std::thread::spawn(|| {
                std::thread::sleep(EXIT);
                hard_exit(crate::ui::DEVICE_LOST)
            });
        }
    }

    pub fn lost(&self) -> Option<String> {
        self.lost.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// The group ends in good order from here on.
    pub fn finish(&self) {
        self.done.store(true, Ordering::Release);
    }

    /// Every machine has loaded the model.
    pub fn serve(&self) {
        self.serves.store(true, Ordering::Release);
    }

    pub fn unserved(&self) -> bool {
        !self.serves.load(Ordering::Acquire)
    }

    fn finished(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    fn close(&self) {
        for s in self.socks.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }

    /// `c` closed with the group, also where it is over already.
    fn hold(&self, c: &Conn) -> Result<()> {
        let s = c.sock()?;
        self.socks.lock().unwrap_or_else(|e| e.into_inner()).push(s);
        if self.lost().is_some() {
            self.close();
        }
        Ok(())
    }
}

/// The process ends now, with nothing run on the way out: a handler of the driver's could wait as the thread it is ended for does.
fn hard_exit(code: i32) -> ! {
    #[cfg(unix)]
    // SAFETY: no memory is touched; the process ends.
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

/// The words both sides say on their second connection: a side silent for `silent` ends the group. `speaks`: this one says each word first.
fn beats(mut c: Conn, ties: Arc<Ties>, who: String, speaks: bool, silent: Duration) -> Result<()> {
    c.waits(Some(silent), Some(silent))?;
    ties.hold(&c)?;
    let t = std::thread::Builder::new().name("glyd-group-beat".into());
    t.spawn(move || loop {
        let r = if speaks { c.send(msg::BEAT, &[]).and_then(|_| c.recv()) } else { c.recv().and_then(|m| c.send(msg::BEAT, &[]).map(|_| m)) };
        if ties.finished() || ties.lost().is_some() {
            return;
        }
        match r {
            Ok((msg::BEAT, _)) => {}
            Ok((k, _)) => return ties.lose(&format!("{who} sent a message of kind {k} where it says that it is there")),
            Err(e) => return ties.lose(&format!("{who} is gone: {}", e.msg)),
        }
        if speaks {
            std::thread::sleep(BEAT.min(silent / 4));
        }
    })
    .map(|_| ())
    .map_err(|e| Error(format!("a thread of the group: {e}")))
}

/// Who this machine is, for the others: the model's files in `dir`, at `level`, on `gpus`.
pub fn hello(p: &Place, level: &str, dir: &Path, gpus: &[Gpu]) -> Result<Me> {
    let cards = gpus.iter().map(|g| Card { name: g.name.clone(), cc: g.cc, sms: g.sms, driver: g.driver, total: g.total, free: g.free }).collect::<Vec<_>>();
    if cards.is_empty() || cards.len() > msg::GPUS {
        return err(format!("{} GPUs: a machine of a group has 1 to {}", cards.len(), msg::GPUS));
    }
    Ok(Me(Hello {
        role: Role::Work,
        machine: p.machine,
        machines: p.machines,
        session: String::new(),
        engine: env!("CARGO_PKG_VERSION").into(),
        layouts: LAYOUTS.into(),
        nccl: crate::nccl::lib()?.version.clone(),
        level: level.into(),
        model: files_digest(dir)?,
        cards,
    }))
}

/// What this machine says of itself (`hello`).
pub struct Me(Hello);

/// A digest of a model's files by which two machines' copies are told apart: the config, and each weight file's name, size, first bytes (its list of tensors) and
/// sixteen stretches of it. Not every byte: a release is read in full once, by the load.
fn files_digest(dir: &Path) -> Result<[u8; 32]> {
    use sha2::Digest;
    use std::io::{Read, Seek, SeekFrom};
    const STRETCH: u64 = 64 << 10;
    let mut h = sha2::Sha256::new();
    let at = |p: &Path, e: std::io::Error| Error(format!("{}: {e}", p.display()));
    crate::gguf_served::whole(dir, "a cluster", &|l| eprintln!("{l}")).map_err(|e| Error(e.what))?;
    let config = dir.join("config.json");
    h.update(std::fs::read(&config).map_err(|e| at(&config, e))?);
    let files = crate::load_mode::weight_files(dir);
    if files.is_empty() {
        return err(format!("{}: no files of weights", dir.display()));
    }
    for p in files {
        let mut f = std::fs::File::open(&p).map_err(|e| at(&p, e))?;
        let n = f.metadata().map_err(|e| at(&p, e))?.len();
        let name = p.strip_prefix(dir).unwrap_or(&p).to_string_lossy().replace('\\', "/");
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update(n.to_le_bytes());
        let mut b = Vec::new();
        for (from, len) in std::iter::once((0, 1 << 20)).chain((1..=16).map(|k| ((n / 16 * k + n % 16 * k / 16).saturating_sub(STRETCH), STRETCH))) {
            b.clear();
            f.seek(SeekFrom::Start(from)).and_then(|_| f.by_ref().take(len).read_to_end(&mut b)).map_err(|e| at(&p, e))?;
            h.update(&b);
        }
    }
    Ok(h.finalize().into())
}

/// Why the leader (`me`) does not take a machine that says `h`, in words for whoever started it; None: it is taken. `here`: the machines that are there.
fn judge(me: &Hello, h: &Hello, here: &[usize]) -> Option<String> {
    let other = |what: &str, a: &str, b: &str| (a != b).then(|| format!("{what}: {b} here, {a} on the leader"));
    if h.machines != me.machines {
        return Some(format!("--group-size {} here, {} on the leader", h.machines, me.machines));
    }
    if h.machine == 0 || h.machine >= me.machines {
        return Some(format!("--group-rank {} is not one of the machines that join: 1 to {}", h.machine, me.machines - 1));
    }
    if here.contains(&h.machine) {
        return Some(format!("another machine has --group-rank {} already", h.machine));
    }
    let same = other("another version of glyd", &me.engine, &h.engine)
        .or_else(|| other("another layout of the weights", &me.layouts, &h.layouts))
        .or_else(|| other("another version of NCCL", &me.nccl, &h.nccl))
        .or_else(|| other("another level of the model", &me.level, &h.level));
    if same.is_some() {
        return same;
    }
    if h.model != me.model {
        return Some("the model's files here are not the leader's: give both the same model, and the same revision of it".into());
    }
    let cc = me.cards.first().map(|c| c.cc);
    match h.cards.iter().find(|c| Some(c.cc) != cc) {
        _ if h.cards.is_empty() => Some("no GPU here".into()),
        Some(c) => Some(format!("the {} here is of another generation than the leader's {}", c.name, me.cards.first().map_or("GPU", |c| c.name.as_str()))),
        None => None,
    }
}

/// Another machine of the group, as the leader holds it: its connection for the steps and its GPUs.
pub(super) struct Machine {
    pub conn: Conn,
    pub machine: usize,
    pub gpus: usize,
}

/// The machines that joined the leader, before a weight is loaded. Let go without a load, they are told that there is none (`refuse`).
pub struct Machines {
    pub(super) all: Vec<Machine>,
    pub(super) ties: Arc<Ties>,
    /// Every machine's GPUs, the leader's first.
    cards: Vec<Vec<Card>>,
}

impl Machines {
    /// How many GPUs each machine has, the leader's first.
    pub fn counts(&self) -> Vec<usize> {
        self.cards.iter().map(Vec::len).collect()
    }

    /// The other machines' GPUs as the planner takes them: (number, name, compute capability, memory, free memory); GPU i of machine k is number `1000 k + i`.
    pub fn others(&self) -> Vec<(i32, String, (i32, i32), u64, u64)> {
        let of = |k: usize, i: usize, c: &Card| (k as i32 * STRIDE + i as i32, c.name.clone(), c.cc, c.total, c.free);
        self.cards.iter().enumerate().skip(1).flat_map(|(k, cs)| cs.iter().enumerate().map(move |(i, c)| of(k, i, c))).collect()
    }

    /// The other machines told why there is no load, each of whose processes then ends saying so.
    pub fn refuse(mut self, why: &str) {
        self.tell(why);
    }

    fn tell(&mut self, why: &str) {
        self.ties.finish();
        for m in &mut self.all {
            let _ = m.conn.send(msg::END, &msg::text(why));
        }
        self.all.clear();
    }
}

impl Drop for Machines {
    fn drop(&mut self) {
        if !self.all.is_empty() {
            self.tell("the leader did not load the model: its own lines say why");
        }
    }
}

/// The leader waits for every other machine of the group (`say`: a line for its terminal), and refuses those that are not the same.
pub fn gather(p: &Place, me: &Me, say: &dyn Fn(&str)) -> Result<Machines> {
    let l = TcpListener::bind(p.at).map_err(|e| Error(format!("--group-leader {}: {e}", p.leader)))?;
    gather_on(l, &p.secret, &me.0, (GATHER, SILENT), Ties::new(true), say)
}

fn gather_on(l: TcpListener, secret: &Secret, me: &Hello, (within, silent): (Duration, Duration), ties: Arc<Ties>, say: &dyn Fn(&str)) -> Result<Machines> {
    let t0 = Instant::now();
    let session = crate::service::random_hex(16);
    let (tx, rx) = mpsc::channel();
    // (the connections that have not said who they are yet: since when, to close one that takes too long, and whether it has)
    let mut looked: Vec<(Instant, TcpStream, Arc<AtomicBool>)> = Vec::new();
    // (each machine's connection for the steps and its GPUs, and whether its other one is there)
    let mut here: Vec<Option<(Conn, Vec<Card>, bool)>> = (0..me.machines).map(|_| None).collect();
    l.set_nonblocking(true).map_err(|e| Error(format!("the group's address: {e}")))?;
    say(&format!("Waiting for the other {} of the group's {} machines (up to {} s).", me.machines - 1, me.machines, within.as_secs()));
    while !here.iter().skip(1).all(|m| m.as_ref().is_some_and(|m| m.2)) {
        if let Some(why) = ties.lost() {
            return err(why);
        }
        if t0.elapsed() > within {
            let missing: Vec<String> = (1..me.machines).filter(|&k| !here[k].as_ref().is_some_and(|m| m.2)).map(|k| k.to_string()).collect();
            let why = format!("not every machine of the group came within {} s: --group-rank {} missing", within.as_secs(), missing.join(", "));
            ties.lose(&why);
            return err(why);
        }
        looked.retain(|(since, sock, said)| {
            let late = since.elapsed() > 2 * silent;
            if late && !said.load(Ordering::Acquire) {
                let _ = sock.shutdown(std::net::Shutdown::Both);
            }
            !late && !said.load(Ordering::Acquire)
        });
        let mut wait = Duration::from_millis(50);
        match l.accept() {
            Ok((sock, from)) => {
                // (the ones that did say it are heard between two that come)
                wait = Duration::ZERO;
                if let Some(held) = crate::os::another(&sock).ok().filter(|_| looked.len() < LOOKED_AT) {
                    let said = Arc::new(AtomicBool::new(false));
                    looked.push((Instant::now(), held, said.clone()));
                    let (tx, secret) = (tx.clone(), secret.clone());
                    std::thread::spawn(move || {
                        let r = link::over(sock, &secret, Side::Leads, silent).map(|mut c| {
                            let h = c.recv().and_then(|m| match m {
                                (msg::HELLO, b) => Hello::read(&b),
                                (k, _) => err(format!("a message of kind {k} where a machine says who it is")),
                            });
                            (c, h)
                        });
                        said.store(true, Ordering::Release);
                        let _ = tx.send((from, r));
                    });
                }
            }
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted | std::io::ErrorKind::ConnectionAborted) => {}
            Err(e) => return err(format!("the group's address: {e}")),
        }
        let Ok((from, r)) = rx.recv_timeout(wait) else { continue };
        let (mut c, h) = match r {
            Ok((c, Ok(h))) => (c, h),
            Ok((mut c, Err(e))) => {
                let _ = c.send(msg::REFUSED, &msg::text(&format!("the leader does not understand it: {}", e.msg)));
                say(&format!("A machine at {from} is refused: {}.", e.msg));
                continue;
            }
            Err(NoConn::Stranger) => {
                say(&format!("A connection from {from} is refused: it does not have the group's secret."));
                continue;
            }
            Err(NoConn::Gone(_)) => continue,
        };
        // (a machine's second connection: of this start, after its first)
        if h.role == Role::Beat {
            match here.get_mut(h.machine).and_then(Option::as_mut).filter(|m| h.session == session && !m.2) {
                Some(m) if c.send(msg::WELCOME, &msg::text(&session)).is_ok() => {
                    beats(c, ties.clone(), format!("machine {}", h.machine), false, silent)?;
                    m.2 = true;
                }
                _ => drop(c.send(msg::REFUSED, &msg::text("it belongs to no machine of this start"))),
            }
            continue;
        }
        let taken: Vec<usize> = (1..me.machines).filter(|&k| here[k].as_ref().is_some_and(|m| m.2)).collect();
        if let Some(why) = judge(me, &h, &taken) {
            let _ = c.send(msg::REFUSED, &msg::text(&why));
            say(&format!("The machine at {from} is refused: {why}."));
            continue;
        }
        if c.send(msg::WELCOME, &msg::text(&session)).is_ok() {
            let names = h.cards.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", ");
            say(&format!("Machine {} joined from {from}: {names}.", h.machine));
            here[h.machine] = Some((c, h.cards, false));
        }
    }
    let mut out = Machines { all: Vec::new(), ties, cards: vec![me.cards.clone()] };
    for (machine, m) in here.into_iter().enumerate().skip(1) {
        let (conn, cards, _) = m.ok_or_else(|| Error(format!("machine {machine} of the group is not there")))?;
        out.ties.hold(&conn)?;
        conn.waits(None, Some(silent))?;
        out.all.push(Machine { conn, machine, gpus: cards.len() });
        out.cards.push(cards);
    }
    Ok(out)
}

/// This machine in a group another one leads: the connection the steps come on.
pub struct Joined {
    pub(super) conn: Conn,
    pub(super) ties: Arc<Ties>,
}

impl Joined {
    /// What the leader has this machine load, once every machine is there and the leader has planned it; or why there is no load.
    pub(super) fn load(&mut self) -> Result<Load> {
        match self.conn.recv() {
            Ok((msg::LOAD, b)) => Load::read(&b),
            Ok((msg::END, b)) => {
                self.ties.finish();
                err(format!("the group's leader ended it: {}", msg::read_text(&b)?))
            }
            Ok((k, _)) => err(format!("the group's leader sent a message of kind {k} where the load comes")),
            Err(e) => err(self.ties.lost().unwrap_or(e.msg)),
        }
    }
}

/// This machine joins the leader, which may start later than it; an error where the leader refuses it, in the leader's words.
pub fn join(p: &Place, me: &Me, say: &dyn Fn(&str)) -> Result<Joined> {
    say(&format!("Joining the group's leader at {} as machine {} of {} (up to {} s).", p.leader, p.machine, p.machines, GATHER.as_secs()));
    join_at(p.at, &p.secret, &me.0, (GATHER, SILENT), Ties::new(true))
}

fn join_at(at: SocketAddr, secret: &Secret, me: &Hello, (within, silent): (Duration, Duration), ties: Arc<Ties>) -> Result<Joined> {
    let t0 = Instant::now();
    // (a connection on which `h` was said and welcomed: the session's name; None: the leader is not there yet)
    let say = |h: &Hello| -> Result<std::result::Result<(Conn, String), String>> {
        let sock = match TcpStream::connect_timeout(&at, silent) {
            Ok(s) => s,
            Err(e) => return Ok(Err(e.to_string())),
        };
        let mut c = match link::over(sock, secret, Side::Joins, silent) {
            Ok(c) => c,
            Err(NoConn::Gone(why)) => return Ok(Err(why)),
            Err(NoConn::Stranger) => {
                return err(format!("what listens at {at} does not have the group's secret: every machine needs the same --group-secret file"));
            }
        };
        if let Err(e) = c.send(msg::HELLO, &h.bytes()?) {
            return Ok(Err(e.msg));
        }
        match c.recv() {
            Ok((msg::WELCOME, b)) => Ok(Ok((c, msg::read_text(&b)?))),
            Ok((msg::REFUSED, b)) => err(format!("the group's leader refuses this machine: {}", msg::read_text(&b)?)),
            Ok((k, _)) => err(format!("the group's leader answered with a message of kind {k}")),
            Err(e) if e.msg.contains("version") => Err(e.context("the group's leader")),
            Err(e) => Ok(Err(e.msg)),
        }
    };
    loop {
        let why = match say(me)? {
            Ok((conn, session)) => match say(&Hello { role: Role::Beat, session, ..me.clone() })? {
                Ok((beat, _)) => {
                    conn.waits(None, Some(silent))?;
                    ties.hold(&conn)?;
                    beats(beat, ties.clone(), "the group's leader".into(), true, silent)?;
                    return Ok(Joined { conn, ties });
                }
                Err(why) => why,
            },
            Err(why) => why,
        };
        if t0.elapsed() > within {
            return err(format!("the group's leader at {at} did not answer within {} s: {why}", within.as_secs()));
        }
        std::thread::sleep(BEAT.min(within / 10));
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    const SOON: (Duration, Duration) = (Duration::from_secs(20), Duration::from_secs(2));

    fn secret(of: &str) -> Secret {
        let p = std::env::temp_dir().join(format!("glyd-group-{}-{of}-{}", std::process::id(), crate::service::random_hex(4)));
        std::fs::write(&p, of.repeat(40)).unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        let s = Secret::read(&p);
        let _ = std::fs::remove_file(&p);
        s.unwrap_or_else(|e| panic!("{e}"))
    }

    fn me(machine: usize, machines: usize) -> Hello {
        let card = Card { name: "a GPU".into(), cc: (9, 0), sms: 132, driver: 13000, total: 80 << 30, free: 79 << 30 };
        Hello {
            role: Role::Work,
            machine,
            machines,
            session: String::new(),
            engine: "1.2.3".into(),
            layouts: LAYOUTS.into(),
            nccl: "2.30.0".into(),
            level: "penguin".into(),
            model: [7; 32],
            cards: vec![card],
        }
    }

    /// A leader and a machine that joined it, on this computer's loopback address.
    pub fn pair() -> (Machines, Joined) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let t = std::thread::spawn(move || join_at(at, &secret("a"), &me(1, 2), SOON, Ties::new(false)));
        let m = gather_on(l, &secret("a"), &me(0, 2), SOON, Ties::new(false), &|_| ()).unwrap_or_else(|e| panic!("{}", e.msg));
        (m, t.join().unwrap().unwrap_or_else(|e| panic!("{}", e.msg)))
    }

    /// A leader and a machine that joined it and then says nothing more: its two connections, open for as long as they are held.
    pub fn mute() -> (Machines, [Conn; 2]) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let say = |h: &Hello| {
                let sock = TcpStream::connect(at).unwrap();
                let mut c = link::over(sock, &secret("a"), Side::Joins, SOON.0).unwrap();
                c.send(msg::HELLO, &h.bytes().unwrap()).unwrap();
                let (k, b) = c.recv().unwrap();
                assert_eq!(k, msg::WELCOME);
                (c, msg::read_text(&b).unwrap())
            };
            let (work, session) = say(&me(1, 2));
            [work, say(&Hello { role: Role::Beat, session, ..me(1, 2) }).0]
        });
        let m = gather_on(l, &secret("a"), &me(0, 2), SOON, Ties::new(false), &|_| ()).unwrap_or_else(|e| panic!("{}", e.msg));
        (m, t.join().unwrap())
    }

    #[test]
    fn machines_that_are_the_same_join_and_a_message_crosses() {
        let (mut m, mut j) = pair();
        assert_eq!((m.counts(), m.others().iter().map(|o| o.0).collect::<Vec<_>>()), (vec![1, 1], vec![1000]));
        m.all[0].conn.send(msg::STEP, &[4]).unwrap();
        assert_eq!(j.conn.recv().unwrap(), (msg::STEP, vec![4]));
        // (let go with no load: the other machine is told, and nothing counts as lost)
        m.refuse("it does not fit");
        let (k, b) = j.conn.recv().unwrap();
        assert_eq!((k, msg::read_text(&b).unwrap()), (msg::END, "it does not fit".to_string()));
    }

    /// Each thing that is to be the same on every machine, not the same: a refusal that names it.
    #[test]
    fn a_machine_that_is_not_the_same_is_refused_in_words() {
        let leader = me(0, 3);
        assert_eq!(judge(&leader, &me(1, 3), &[2]), None);
        let mut other = Vec::new();
        for (word, change) in [
            ("--group-size 2", (|h| h.machines = 2) as fn(&mut Hello)),
            ("--group-rank 0", |h| h.machine = 0),
            ("--group-rank 3", |h| h.machine = 3),
            ("--group-rank 2 already", |h| h.machine = 2),
            ("version of glyd: 1.2.4 here, 1.2.3 on the leader", |h| h.engine = "1.2.4".into()),
            ("layout of the weights", |h| h.layouts = "glyd-v8".into()),
            ("version of NCCL", |h| h.nccl = "2.31.0".into()),
            ("level of the model", |h| h.level = "wren".into()),
            ("the model's files", |h| h.model[31] = 8),
            ("another generation", |h| h.cards[0].cc = (8, 0)),
            ("no GPU", |h| h.cards.clear()),
        ] {
            let mut h = me(1, 3);
            change(&mut h);
            let why = judge(&leader, &h, &[2]).unwrap_or_default();
            if !why.contains(word) {
                other.push((word, why));
            }
        }
        assert!(other.is_empty(), "{other:?}");
    }

    /// The refusal crosses to the machine that is refused; one with another secret is not talked to; and the leader's wait for them has its end.
    #[test]
    fn a_refused_machine_and_a_stranger_do_not_join() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        let t = std::thread::spawn(move || {
            let other = Hello { engine: "9".into(), ..me(1, 2) };
            let refused = join_at(at, &secret("a"), &other, SOON, Ties::new(false)).err().map(|e| e.msg).unwrap_or_default();
            (refused, join_at(at, &secret("b"), &me(1, 2), SOON, Ties::new(false)).err().map(|e| e.msg).unwrap_or_default())
        });
        let short = (Duration::from_secs(4), SOON.1);
        let e = gather_on(l, &secret("a"), &me(0, 2), short, Ties::new(false), &|_| ()).err().map(|e| e.msg).unwrap_or_default();
        assert!(e.contains("--group-rank 1 missing"), "{e}");
        let (refused, stranger) = t.join().unwrap();
        assert!(refused.contains("another version of glyd: 9 here, 1.2.3 on the leader"), "{refused}");
        assert!(stranger.contains("does not have the group's secret"), "{stranger}");
    }

    /// Two copies of a model are told apart by a tensor's bytes, and a name; the same files are the same.
    #[test]
    fn the_digest_is_the_files() {
        let dir = std::env::temp_dir().join(format!("glyd-group-files-{}", std::process::id()));
        let make = |sub: &str, name: &str, last: u8| {
            let d = dir.join(sub);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("config.json"), "{}").unwrap();
            std::fs::write(d.join(name), [&[1u8; 3000][..], &[last]].concat()).unwrap();
            files_digest(&d).unwrap()
        };
        let a = make("a", "model.safetensors", 1);
        assert_eq!(a, make("b", "model.safetensors", 1));
        assert_ne!(a, make("c", "model.safetensors", 2));
        assert_ne!(a, make("d", "other.safetensors", 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The options are all there or refused by the one that is missing, and what does not go with them is.
    #[test]
    fn the_options_go_together() {
        let args = |more: &[&str]| Args::from(["serve", "x/y"].iter().chain(more).map(|s| s.to_string()));
        assert!(asked(&args(&[])).unwrap().is_none());
        let file = std::env::temp_dir().join(format!("glyd-group-options-{}", std::process::id()));
        std::fs::write(&file, "c".repeat(40)).unwrap();
        #[cfg(unix)]
        std::fs::set_permissions(&file, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
        let file = file.to_string_lossy().into_owned();
        let base = ["--group-leader", "127.0.0.1:29600", "--group-size", "2", "--group-rank", "1", "--group-secret", &file, "--group-interface", "eth0"];
        let p = asked(&args(&base)).unwrap_or_else(|r| panic!("{}", r.what)).unwrap();
        assert!((p.machine, p.machines, p.leads()) == (1, 2, false) && p.interface == "eth0");
        let why = |v: &[&str]| asked(&args(v)).err().map(|r| r.what).unwrap_or_default();
        assert!(why(&base[..2]).contains("--group-size"));
        let with = |at: usize, v: &'static str| {
            let mut b = base;
            b[at] = v;
            why(&b)
        };
        assert!(with(1, "0.0.0.0:29600").contains("the leader's own address") && with(3, "1").contains("2 to 16"));
        assert!(with(5, "2").contains("not a place") && with(9, "eth0;x").contains("interface"));
        assert!(why(&[&base[..], &["--split", "3"]].concat()).contains("--split"));
        assert!(why(&[&base[..], &["--collectives", "own"]].concat()).contains("NCCL"));
        let _ = std::fs::remove_file(&file);
    }
}
