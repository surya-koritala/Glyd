//! How the machines of a cluster come together. The first machine is announced to its network and
//! hears those that ask to be let in (`pairing`), one question on its screen at a time; a machine
//! that asks finds it (`nearby`), and both screens show the same words before either operator says
//! yes. The two codes carried by hand do the same where a network passes no multicast. Either way
//! the first machine ends with each other one's approval code, checked, and its key approved.
use super::*;
use crate::{
    console::{self, Heard, Screen, Typed},
    guests::{self, Answer, Guests, Left},
    nearby::{self, Announced, Cluster as Found, Look, News, Waits},
};
use starlings_protocol::ClusterId;
use starlings_security::{
    StateLock,
    pairing::{self, Asked, Guest, Refusal, Say},
};
use std::sync::mpsc;

/// How long the first machine waits for a word of a machine it said yes to, and for all of what
/// that machine does before it is ready (its files read, its engine asked).
const SILENT: Duration = Duration::from_secs(60);
const READY: Duration = Duration::from_secs(1800);
/// How often a machine that is at it says so.
const WORKING: Duration = Duration::from_secs(10);
/// How long `join` looks before it says why it may see nothing.
const LOOKED: Duration = Duration::from_secs(5);
/// How long a machine asks again by itself where others wait before it.
const ASKING: Duration = Duration::from_secs(600);

/// Where the first machine hears machines that ask to be let in, beside the registry's port.
pub(super) fn door_port() -> u16 {
    base() + 2
}
/// The directory in a coordinator's whose lock is held while machines may ask (`joining`).
const DOOR: &str = "door";

/// What the first machine tells one it said yes to: what a join code says but for the invitation,
/// which is made last, and where the cluster's registry is.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Welcome {
    code: JoinCode,
    registry: SocketAddr,
}

/// The first machine while others may ask: announced, heard and noted for `glyd cluster status`
/// from here to its end, and not a moment longer.
struct Waiting {
    guests: mpsc::Receiver<Guest>,
    stop: Arc<AtomicBool>,
    hears: Option<thread::JoinHandle<()>>,
    /// Why it is not announced, where it is to be.
    silent: Option<String>,
    _announced: Option<Announced>,
    _open: StateLock,
}
impl Waiting {
    fn open(coordinator: &Path, cluster: &Found, id: ClusterId, announce: bool) -> Result<Self> {
        let refused = |e: starlings_security::Error| match e {
            starlings_security::Error::AddressInUse => {
                format!("TCP {} is another program's here", cluster.at.port())
            }
            e => format!("{}: {e:?}", cluster.at),
        };
        let door = pairing::Door::open(cluster.at, &cluster.name, &cluster.release, id)
            .map_err(refused)?;
        // (a `status` that looks at the lock holds it for a moment)
        let mut tries = 0;
        let open = loop {
            match StateLock::acquire(&coordinator.join(DOOR)) {
                Ok(lock) => break lock,
                Err(_) if tries < 20 => {
                    tries += 1;
                    thread::sleep(Duration::from_millis(50));
                }
                Err(e) => return Err(refused(e)),
            }
        };
        let note = serde_json::json!({"name": cluster.name, "at": cluster.at,
            "announced": announce});
        write(&coordinator.join(DOOR), "door.json", &note)?;
        let (heard, guests) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = stop.clone();
        // (each that comes is heard on a thread of its own, for a few seconds at most, and as many
        // at once as the listener's budget lets in)
        let hear = move || {
            while !stopped.load(Ordering::Relaxed) {
                match door.try_accept() {
                    Ok(Some(arrival)) => {
                        let heard = heard.clone();
                        let _ = thread::Builder::new().spawn(move || {
                            if let Ok(guest) = arrival.hear() {
                                let _ = heard.send(guest);
                            }
                        });
                    }
                    Ok(None) => thread::sleep(Duration::from_millis(20)),
                    Err(_) => thread::sleep(Duration::from_secs(1)),
                }
            }
        };
        let hears = thread::Builder::new()
            .name("door".into())
            .spawn(hear)
            .map_err(|e| e.to_string())?;
        let (announced, silent) = match announce.then(|| Announced::start(cluster, Waits::New)) {
            None => (None, None),
            Some(Ok(announced)) => (Some(announced), nearby::blocked()),
            Some(Err(e)) => (None, Some(e)),
        };
        Ok(Self {
            guests,
            stop,
            hears: Some(hears),
            silent,
            _announced: announced,
            _open: open,
        })
    }
}
impl Drop for Waiting {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(hears) = self.hears.take() {
            let _ = hears.join();
        }
    }
}
/// Whether machines may ask a cluster to be let in now, and the same in words.
pub(crate) struct Joining {
    pub open: bool,
    pub words: String,
}
/// Whether machines may ask the cluster of `coordinator` to be let in now; None where no `up` of
/// several machines made it.
pub(crate) fn joining(coordinator: &Path) -> Option<Joining> {
    let door = coordinator.join(DOOR);
    let note = read_json(&door.join("door.json"));
    let (name, at) = (note["name"].as_str()?, note["at"].as_str()?);
    let open = matches!(
        StateLock::acquire(&door),
        Err(starlings_security::Error::ProfileInUse)
    );
    let words = match open {
        true => format!(
            "JOINING: open: this machine hears others that ask to join {name} at {at}, {}",
            match note["announced"] == true {
                true => "and is announced on its networks",
                false => "and is not announced",
            }
        ),
        false => format!("JOINING: closed: {name} waits for no machine"),
    };
    Some(Joining { open, words })
}

/// A machine that asks, and the question about it as it is on the screen.
struct Comes {
    guest: Guest,
    question: String,
}
/// A machine as this screen names it: its own name for itself and where it asks from.
fn named(guest: &Guest) -> String {
    format!(
        "{} ({})",
        cluster_plan::shown(&guest.machine().name, 63),
        guest.from()
    )
}
/// A place of the cluster while it forms.
enum Place {
    Free,
    /// Given to the machine named, which gets ready.
    Given(String),
    Taken(Box<ApprovalCode>),
}

/// What the cluster's first machine holds the others to as they come.
pub(super) struct Forming<'a> {
    pub o: &'a Options,
    /// This machine's GPU.
    mine: &'a Member,
    /// Whether a GPU, by its name and its MiB free, holds the model whole, as the engine said.
    whole: BTreeMap<(String, u64), bool>,
    pub state: &'a Path,
    pub coordinator: &'a Path,
    pub host: IpAddr,
    /// Its engine's release.
    pub release: String,
    pub boundary: &'a serde_json::Value,
    pub stop: &'a AtomicBool,
    screen: Screen,
    places: Vec<Place>,
    waiting: Option<Waiting>,
    asking: Guests<Comes>,
    /// Whether the codes to carry by hand are made.
    codes: bool,
    /// A pasted approval code whose check is to be typed, and its machine's name.
    check: Option<(Box<ApprovalCode>, String)>,
    ready: (mpsc::Sender<Readied>, mpsc::Receiver<Readied>),
}
/// A machine that was let in, by its place, once it said that it is ready or why it is not.
type Readied = (usize, Guest, Result<String>);

impl<'a> Forming<'a> {
    pub(super) fn new(
        o: &'a Options,
        mine: &'a Member,
        (state, coordinator): (&'a Path, &'a Path),
        host: IpAddr,
        release: String,
        boundary: &'a serde_json::Value,
        stop: &'a AtomicBool,
    ) -> Self {
        Self {
            places: (1..o.machines).map(|_| Place::Free).collect(),
            o,
            mine,
            whole: BTreeMap::new(),
            state,
            coordinator,
            host,
            release,
            boundary,
            stop,
            screen: Screen::default(),
            waiting: None,
            asking: Guests::default(),
            codes: false,
            check: None,
            ready: mpsc::channel(),
        }
    }
    /// Every other machine's approval code, in the order of their places, each one's key approved.
    pub(super) fn all(mut self) -> Result<Vec<ApprovalCode>> {
        self.open();
        if self.o.yes {
            self.make_codes()?;
        }
        while !self.places.iter().all(|p| matches!(p, Place::Taken(_))) {
            if self.stop.load(Ordering::Relaxed) {
                return Err("stopped".into());
            }
            self.hear();
            while let Ok((k, guest, ready)) = self.ready.1.try_recv() {
                self.settle(k, guest, ready);
            }
            self.ask()?;
            match console::next(Duration::from_millis(100)) {
                Heard::Line(typed) => {
                    self.screen.typed();
                    self.typed(typed)?;
                }
                Heard::Nothing => (),
                Heard::End => {
                    // (one that is let in already may still get ready)
                    if self.places.iter().any(|p| matches!(p, Place::Free)) {
                        self.screen.say("");
                        return Err("a machine is let in by an answer typed here, and this \
                                    command's input is at its end: run it in a terminal"
                            .into());
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
        }
        for mut comes in self.asking.close() {
            let _ = comes.guest.say(&Say::Refused(Refusal::Full));
        }
        if self.waiting.take().is_some() {
            self.screen.say(&format!(
                "All {} machines are here: this one hears no more of them, and is announced no \
                 longer.",
                self.o.machines
            ));
        }
        let taken = |place| match place {
            Place::Taken(peer) => Some(*peer),
            Place::Free | Place::Given(_) => None,
        };
        Ok(self.places.into_iter().filter_map(taken).collect())
    }
    /// Announced and heard, where that can be, and how the others join in words.
    fn open(&mut self) {
        let cluster = Found {
            name: self.o.cluster.clone().unwrap_or_else(nearby::own_name),
            release: crate::app::release().into(),
            at: SocketAddr::new(self.host, door_port()),
        };
        let config = private(self.coordinator)
            .and_then(|dir| crate::cluster::read::<crate::cluster::Config>(&dir, "config.json"));
        let opened = config
            .and_then(|c| Waiting::open(self.coordinator, &cluster, c.cluster, self.o.announce));
        let program = crate::app::host().name;
        println!(
            "\nOn each other machine, run\n  {program} join\nand answer here as it asks. It uses \
             its own copy of the model where it has one, else it takes the files from this \
             machine; a Mac needs a copy of its own ({program} join --model {}).",
            self.o.model.display()
        );
        match opened {
            Ok(waiting) => {
                let heard = format!(
                    "{program} join --at {}\nfinds it where the network passes no multicast.",
                    self.host
                );
                match (&waiting.silent, self.o.announce) {
                    (Some(why), _) => println!(
                        "This machine cannot announce itself to its networks: {why}. On a Mac, \
                         allow this program in System Settings > Privacy & Security > Local \
                         Network. Until then,\n  {heard}"
                    ),
                    (None, true) => println!(
                        "Until all are here, this machine is announced as \"{}\" to the private \
                         networks it is on, with its Glyd release and address, and hears those \
                         that ask on TCP {}.\n  {heard}",
                        cluster.name,
                        door_port()
                    ),
                    (None, false) => println!(
                        "Until all are here, this machine hears those that ask on TCP {}. It is \
                         not announced:\n  {heard}",
                        door_port()
                    ),
                }
                self.waiting = Some(waiting);
            }
            Err(why) => {
                println!("Machines cannot ask to join here ({why}): use the codes carried by hand.")
            }
        }
    }
    /// The first place that no machine has; where the codes are given out, the last one, whose
    /// code is used last.
    fn free(&self) -> Option<usize> {
        let mut places = self.places.iter();
        let free = |p: &Place| matches!(p, Place::Free);
        match self.codes {
            true => places.rposition(free),
            false => places.position(free),
        }
        .map(|i| i + 1)
    }
    fn code(&self, k: usize, invitation: serde_json::Value) -> JoinCode {
        JoinCode {
            invitation,
            index: k as u32,
            machines: self.o.machines,
            context: self.o.context,
            sessions: self.o.sessions,
            drafts: self.o.drafts,
            manifest: self.o.model_files.clone(),
            release: self.release.clone(),
            files: self.o.files.clone(),
            listing: crate::model_files::listing(&self.o.assets),
            hub: hub_name(&self.o.model),
        }
    }
    /// #1316: a join code is good for five minutes from when it is made, and a machine reads its
    /// model files, minutes for a large release, before it asks for one: the codes are made once
    /// the operator asks for them; with `--yes`, at once.
    fn make_codes(&mut self) -> Result<()> {
        self.codes = true;
        self.screen.say(&format!(
            "Paste each machine's own join code when it asks (each is good for five minutes, and \
             is also in {}):",
            self.state.display()
        ));
        let mut cluster = String::new();
        for k in 1..self.o.machines as usize {
            if !matches!(self.places[k - 1], Place::Free) {
                continue;
            }
            let dir = self.state.join(format!("stage{k}"));
            let invitation = read_json(&invite(self.coordinator, "worker", &dir)?);
            cluster = cluster_check(&invitation);
            let code = encode(&self.code(k, pack(invitation)))?;
            write(self.state, &code_file(k), &code)?;
            self.screen.say(&format!(
                "\nmachine {} of {}:\n{code}",
                k + 1,
                self.o.machines
            ));
        }
        self.screen.say(&format!(
            "\nEach shows this cluster check; it must read the same there: {cluster}\n"
        ));
        Ok(())
    }
    /// Those that came to ask, and those that went.
    fn hear(&mut self) {
        let now = Instant::now();
        while let Some(mut guest) = self.waiting.as_ref().and_then(|w| w.guests.try_recv().ok()) {
            if guest.machine().release != crate::app::release() {
                let _ = guest.say(&Say::Refused(Refusal::Release));
                continue;
            }
            let from = guest.from();
            let question = String::new();
            if let Err((mut comes, why)) = self.asking.arrive(from, Comes { guest, question }, now)
            {
                let _ = comes.guest.say(&Say::Refused(why));
            }
        }
        if self.asking.crowded(now) {
            self.screen.say(&format!(
                "{} machines have asked to join within {} minutes, which is more than this one \
                 hears: others are turned away for a while. The codes carried by hand work as \
                 before.",
                guests::TRIES_ALL,
                guests::WINDOW.as_secs() / 60
            ));
        }
        for (mut comes, why, on_screen) in self.asking.tend(now, |c| c.guest.gone()) {
            let name = named(&comes.guest);
            let words = match why {
                Left::Gone => format!("{name} asks no longer."),
                Left::Unanswered => {
                    let _ = comes.guest.say(&Say::Refused(Refusal::Unanswered));
                    format!("{name} was not answered in time: it is to ask again.")
                }
            };
            if on_screen {
                self.screen.say(&words);
            }
        }
    }
    /// Puts what is to be typed next on the screen, where it is not there already.
    fn ask(&mut self) -> Result<()> {
        if let Some((_, name)) = &self.check {
            let question = format!("To approve {name}, type the check it shows: ");
            return self.screen.ask(&question).map(drop);
        }
        let free = self.free().is_some();
        // (the first machine's number is told as the question is put, and never before)
        while free && let Some(comes) = self.asking.next() {
            let name = named(&comes.guest);
            let machine = comes.guest.machine();
            // (a Mac's is known with its approval code, and asked about there)
            let theirs = Member {
                gpu: machine.gpu.clone(),
                total: u64::from(machine.total) << 20,
                free: u64::from(machine.free) << 20,
                reads: 0,
                ..self.mine.clone()
            };
            if self.mine.vendor == cluster_plan::Vendor::Nvidia
                && !theirs.gpu.is_empty()
                && theirs.free > self.mine.free
                && holds(&mut self.whole, self.o, self.state, &theirs)
            {
                let _ = comes.guest.say(&Say::Refused(Refusal::Whole));
                let why = cluster_plan::fits_one(&cluster_plan::shown(&theirs.gpu, 64));
                self.asking.skip();
                self.screen.say(&format!("{name} is not let in: {why}."));
                continue;
            }
            let gpu = match machine.gpu.is_empty() {
                true => "its GPU not known before it has the model".into(),
                false => format!(
                    "{}, {} of {} free",
                    cluster_plan::shown(&machine.gpu, 64),
                    gib(u64::from(machine.free) << 20),
                    gib(u64::from(machine.total) << 20)
                ),
            };
            let Ok(words) = comes.guest.words() else {
                self.asking.skip();
                continue;
            };
            comes.question = format!(
                "{name} asks to join: {gpu}\n  check words: {words}\nDoes its screen show the \
                 same words? Let it in? [y/N] "
            );
            let question = comes.question.clone();
            self.screen.ask(&question)?;
            self.asking.shown(Instant::now());
            return Ok(());
        }
        if let Some(comes) = self.asking.asked() {
            return self.screen.ask(&comes.question).map(drop);
        }
        let left = self
            .places
            .iter()
            .filter(|p| !matches!(p, Place::Taken(_)))
            .count();
        let question = if free && self.asking.held() {
            "Another machine asks to join: press Enter to see it: ".into()
        } else if self.codes {
            format!("Paste the code another machine shows ({left} to come): ")
        } else if free {
            format!("Waiting for {left} to join. For codes to carry by hand, press Enter here: ")
        } else {
            let ready = self.places.iter().filter_map(|p| match p {
                Place::Given(name) => Some(name.as_str()),
                _ => None,
            });
            let names: Vec<&str> = ready.collect();
            if names.is_empty() {
                return Ok(());
            }
            format!("Waiting for {} to get ready... ", names.join(", "))
        };
        self.screen.ask(&question).map(drop)
    }
    fn typed(&mut self, typed: Typed) -> Result<()> {
        if let Some((peer, name)) = self.check.take() {
            self.checked(peer, &name, &typed.line);
            return Ok(());
        }
        let line = typed.line.as_str();
        let held = self.asking.held();
        match self.asking.answer(line, typed.at, Instant::now()) {
            Answer::Yes(comes) => self.let_in(comes.guest),
            Answer::No(mut comes) => {
                let _ = comes.guest.say(&Say::Refused(Refusal::No));
                self.screen
                    .say(&format!("{} is not let in.", named(&comes.guest)));
            }
            Answer::TooLate => {
                // (an Enter where Enter was asked for, to see the next)
                if !held || !line.is_empty() {
                    self.screen
                        .say("That machine asks no longer: none was let in.");
                }
            }
            // (a question that stands is put again)
            Answer::Other if line.len() < 64 => {
                if line.is_empty() && self.asking.asked().is_none() && !self.codes {
                    if self.free().is_some() {
                        self.make_codes()?;
                    }
                } else if self.asking.asked().is_none() && !line.is_empty() {
                    self.screen
                        .say("That is not a code from the other machine.");
                }
            }
            Answer::Other => self.pasted(line),
        }
        Ok(())
    }
    /// An approval code, pasted: held to this cluster, then its check is asked for.
    fn pasted(&mut self, line: &str) {
        let fits = decode::<ApprovalCode>(line).and_then(|peer| {
            let k = peer.index as usize;
            let name = format!("machine {} ({})", k + 1, peer.host);
            match k.checked_sub(1).and_then(|i| self.places.get(i)) {
                Some(Place::Free) => (),
                Some(_) => {
                    let next = self.free().map_or(String::new(), |k| {
                        format!(": give it the join code of machine {}", k + 1)
                    });
                    return Err(format!(
                        "{name}: another machine has that place by now{next}"
                    ));
                }
                None => {
                    return Err(format!("{name}: no machine of that place is still to come"));
                }
            }
            self.fits(&name, &peer)?;
            self.needs_us(&peer)?;
            Ok((Box::new(peer), name))
        });
        match fits {
            Ok((peer, name)) => {
                self.screen.say(&format!(
                    "{name}: node {}, {} with {} of {} free",
                    peer.node,
                    peer.member.gpu,
                    gib(peer.member.free),
                    gib(peer.member.total)
                ));
                self.check = Some((peer, name));
            }
            Err(why) => self.screen.say(&format!("{why}. It is not let in.")),
        }
    }
    /// Another machine that came by code is approved by its check, typed by hand even with
    /// `--yes`: its operator's screen shows the check of its node and key, and a code swapped on
    /// the way gives another (GLY-366).
    fn checked(&mut self, peer: Box<ApprovalCode>, name: &str, typed: &str) {
        let norm = |c: &str| c.to_ascii_lowercase().replace(['-', ' '], "");
        let k = peer.index as usize;
        let free = matches!(self.places[k - 1], Place::Free);
        let done = if norm(typed) != norm(&check(&format!("{} {}", peer.node, peer.fingerprint))) {
            Err(format!(
                "the check does not match: {name} is not approved. Paste its code again to try \
                 again"
            ))
        } else if !free {
            Err(format!("{name}: another machine has that place by now"))
        } else {
            self.approve(&peer)
        };
        match done {
            Ok(()) => self.taken(k, name, peer),
            Err(why) => self.screen.say(&format!("{why}.")),
        }
    }
    /// Whether what a machine says of itself fits this cluster: the same release and model files,
    /// a GPU with numbers a GPU has, and stages that hand on what these do.
    fn fits(&mut self, name: &str, peer: &ApprovalCode) -> Result<()> {
        same_release(&self.release, &peer.release)?;
        let here = format!("this machine ({})", self.host);
        if peer.manifest != self.o.model_files {
            return Err(different_files(
                (&here, &self.o.files, &self.o.model_files),
                (name, &peer.files, &peer.manifest),
                crate::model_files::which_differ(&self.o.assets, &peer.listing, &here, name),
            ));
        }
        peer.member.validate().map_err(|e| format!("{name}: {e}"))?;
        if !node_name(&peer.node) || !node_name(&peer.fingerprint) {
            return Err(format!("{name}: not a code from the other machine"));
        }
        if peer.takes {
            // (its engine describes its stages once it has them, and it is held to its kind
            // there, before it takes the plan: an NVIDIA machine may take them from a Mac)
            self.screen.say(&format!(
                "{name} has none of the model's files: it takes them from this machine."
            ));
            return Ok(());
        }
        same_boundary(
            self.boundary,
            &peer.boundary,
            on_metal(self.boundary) != on_metal(&peer.boundary),
            (&here, name),
        )?;
        same_kind(&peer.member, &peer.boundary, name)
    }
    /// Whether the model needs a cluster with `peer`'s GPU in it: refused where that one holds it.
    fn needs_us(&mut self, peer: &ApprovalCode) -> Result<()> {
        match holds(&mut self.whole, self.o, self.state, &peer.member) {
            true => Err(cluster_plan::fits_one(&peer.member.gpu)),
            false => Ok(()),
        }
    }
    fn approve(&self, peer: &ApprovalCode) -> Result<()> {
        cli(
            self.coordinator,
            &["cluster", "approve", &peer.node, &peer.fingerprint],
        )
        .map(drop)
    }
    /// The machine of place `k` is here.
    fn taken(&mut self, k: usize, name: &str, peer: Box<ApprovalCode>) {
        // #1316: the path to the port its stage will take this machine's requests on, tried
        // as soon as it is approved, before any stage reads its files: nothing listens
        // there yet, so a machine that answers refuses at once; one that does not answer at
        // all is behind a firewall that drops it (or one that drops every port nothing
        // listens on: it is tried again once that stage has started, and named then).
        let port = SocketAddr::new(peer.host, stage_port(k));
        if probe(port) == Probe::Silent && probe(port) == Probe::Silent {
            self.screen.say(&format!(
                "{name} does not answer on TCP {} (where stage {k} will take this machine's \
                 requests) from this machine: a firewall may drop it. Let it through, or the \
                 start stops once that stage has started.",
                port.port()
            ));
        }
        self.places[k - 1] = Place::Taken(peer);
    }
    /// The operator said yes to `guest`: it is told of the cluster and gets ready, on a thread of
    /// its own, while others are asked about. Its place is its own until it is there or gives up,
    /// or its time is over.
    fn let_in(&mut self, mut guest: Guest) {
        let name = named(&guest);
        let Some(k) = self.free() else {
            // (the last place went to a pasted code while this question was on the screen)
            let _ = guest.say(&Say::Refused(Refusal::Full));
            self.screen.say(&format!(
                "{name} is not let in: every place is taken by now."
            ));
            return;
        };
        let welcome = encode(&Welcome {
            code: self.code(k, serde_json::Value::Null),
            registry: SocketAddr::new(self.host, registry_port()),
        });
        self.screen.say(&format!(
            "{name} is let in as machine {} of {}: it reads its files and asks its engine...",
            k + 1,
            self.o.machines
        ));
        let done = self.ready.0.clone();
        let get_ready = move || {
            let ready = welcome.and_then(|text| hear_ready(&mut guest, text));
            let _ = done.send((k, guest, ready));
        };
        match thread::Builder::new().spawn(get_ready) {
            Ok(_) => self.places[k - 1] = Place::Given(name),
            Err(e) => self.screen.say(&format!("{name}: {e}")),
        }
    }
    /// The machine given place `k` said that it is ready: held to all that a pasted code is, and
    /// to the key its words were shown for; then its key is approved and it gets the invitation.
    fn settle(&mut self, k: usize, mut guest: Guest, ready: Result<String>) {
        let name = named(&guest);
        let mut refusal = Refusal::Ended;
        let done = ready.and_then(|text| {
            let peer: ApprovalCode = decode(&text)?;
            let machine = guest.machine();
            if peer.index as usize != k
                || peer.node != machine.node.to_string()
                || peer.fingerprint != machine.fingerprint
            {
                return Err("it answers for another machine than the one that was let in".into());
            }
            self.fits(&name, &peer)?;
            self.needs_us(&peer)
                .inspect_err(|_| refusal = Refusal::Whole)?;
            self.approve(&peer)?;
            let dir = self.state.join(format!("stage{k}"));
            let invitation = read_json(&invite(self.coordinator, "worker", &dir)?);
            let sent = guest.say(&Say::Invited(encode(&pack(invitation))?));
            sent.map_err(|_| "it is gone")?;
            Ok(Box::new(peer))
        });
        match done {
            Ok(peer) => {
                self.screen.say(&format!(
                    "{name} is machine {} of {}.",
                    k + 1,
                    self.o.machines
                ));
                self.taken(k, &name, peer);
            }
            Err(why) => {
                self.places[k - 1] = Place::Free;
                let _ = guest.say(&Say::Refused(refusal));
                self.screen.say(&format!(
                    "{name} did not join: {why}. Its place is free again."
                ));
            }
        }
    }
}
/// Whether the engine puts the model whole on `member`'s GPU, asked once for each GPU.
fn holds(
    known: &mut BTreeMap<(String, u64), bool>,
    o: &Options,
    state: &Path,
    member: &Member,
) -> bool {
    let gpu = (member.gpu.clone(), member.free >> 20);
    *known
        .entry(gpu)
        .or_insert_with(|| o.fits_one(member, state))
}
/// Sends a machine its welcome and waits for it to be ready: its approval code, or why it is not.
fn hear_ready(guest: &mut Guest, welcome: String) -> Result<String> {
    let gone = |_| "it is gone".to_owned();
    guest.say(&Say::Welcome(welcome)).map_err(gone)?;
    let until = Instant::now() + READY;
    while Instant::now() < until {
        match guest.hear(SILENT).map_err(gone)? {
            Some(Say::Working) => (),
            Some(Say::Ready(text)) => return Ok(text),
            Some(Say::Cannot(why)) => return Err(cluster_plan::shown(&why, 400)),
            Some(_) => return Err("it said what it was not asked for".into()),
            None => return Err(format!("it said nothing for {} s", SILENT.as_secs())),
        }
    }
    Err(format!(
        "it was not ready within {} minutes",
        READY.as_secs() / 60
    ))
}
pub(super) fn code_file(k: usize) -> String {
    format!("join-code-{k}.json")
}

/// How a machine came to a cluster's first one.
pub(super) enum Came {
    /// With the join code its operator carried.
    Code(Box<JoinCode>),
    /// It asked, both screens showed the same words, and both operators said yes.
    Asked(Box<LetIn>),
}
/// A machine the first one let in, up to its invitation.
pub(super) struct LetIn {
    pub code: JoinCode,
    /// The first machine's registry, and the cluster's name.
    pub registry: SocketAddr,
    pub name: String,
    /// What this machine asked as.
    pub node: String,
    pub fingerprint: String,
    working: Working,
}
impl LetIn {
    /// This machine's approval code, and the invitation it gets for it.
    pub(super) fn ready(self, approval: String) -> Result<serde_json::Value> {
        let words = format!("{} is gone: its screen says why", self.name);
        let gone = |_: starlings_security::Error| words.clone();
        let mut asked = self.working.stop().ok_or_else(|| words.clone())?;
        asked.say(&Say::Ready(approval)).map_err(gone)?;
        // (it approves this machine and makes the invitation: a few commands of its daemon)
        let until = Instant::now() + Duration::from_secs(120);
        while Instant::now() < until {
            match asked.hear(Duration::from_secs(1)).map_err(gone)? {
                None => (),
                Some(Say::Invited(text)) => return unpack(decode(&text)?),
                Some(Say::Refused(_)) => {
                    return Err(format!(
                        "{} did not take this machine: its screen says why",
                        self.name
                    ));
                }
                Some(_) => break,
            }
        }
        Err(format!("{} sent no invitation", self.name))
    }
    /// This machine does not join after all: the first one is told why, and has its place free.
    pub(super) fn cannot(self, why: &str) {
        let why = why.chars().take(400).collect();
        if let Some(mut asked) = self.working.stop() {
            let _ = asked.say(&Say::Cannot(why));
        }
    }
}
/// Says to the first machine that this one is at it, while it is.
struct Working {
    stop: mpsc::Sender<()>,
    says: thread::JoinHandle<Asked>,
}
impl Working {
    fn start(mut asked: Asked) -> Result<Self> {
        let (stop, stopped) = mpsc::channel();
        let says = move || {
            while let Err(mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(WORKING) {
                // (a first machine that went is met as this one is ready)
                let _ = asked.say(&Say::Working);
            }
            asked
        };
        let says = thread::Builder::new()
            .name("working".into())
            .spawn(says)
            .map_err(|e| e.to_string())?;
        Ok(Self { stop, says })
    }
    fn stop(self) -> Option<Asked> {
        drop(self.stop);
        self.says.join().ok()
    }
}

/// This machine as it asks: the state directory its key is made in, and its GPU where it is known.
pub(super) struct Asker<'a> {
    pub o: &'a Options,
    pub worker: &'a Path,
    pub gpu: Option<Member>,
}
impl Asker<'_> {
    /// Finds the cluster to join and asks to be let in, or takes a join code.
    pub(super) fn come(&self) -> Result<Came> {
        let at = match self.o.at {
            Some(at) => at,
            None => match self.look()? {
                Sought::Code(code) => return Ok(Came::Code(code)),
                Sought::Cluster(cluster) => cluster.at,
            },
        };
        let until = Instant::now() + ASKING;
        let mut said = false;
        loop {
            match self.ask_at(at)? {
                Ok(let_in) => return Ok(Came::Asked(Box::new(let_in))),
                Err(name) if Instant::now() < until => {
                    if !said {
                        said = true;
                        println!(
                            "Others wait at {name}, or another machine at this one's address: \
                             this one asks again by itself..."
                        );
                    }
                    thread::sleep(Duration::from_secs(5));
                }
                Err(name) => return Err(format!("others wait at {name} still: try again")),
            }
        }
    }
    /// The clusters around this machine, as they come and go, until the operator picks one or
    /// pastes a code. Where the command says yes to all, or names the cluster, the one there is.
    fn look(&self) -> Result<Sought> {
        let here = crate::app::release();
        let wanted = self.o.cluster.as_deref();
        println!(
            "Looking for {} on this machine's networks...",
            wanted.map_or("a cluster that waits for machines".into(), |w| format!(
                "the cluster {w}"
            ))
        );
        let mut screen = Screen::default();
        let mut look = match Look::start(Waits::New) {
            Ok(look) => Some(look),
            Err(e) => {
                println!("{}", nothing_seen(Some(&e)));
                None
            }
        };
        let (began, mut told, mut flooded) = (Instant::now(), look.is_none(), false);
        let nobody = nearby::Seen::default();
        loop {
            for news in look.as_mut().map(Look::news).unwrap_or_default() {
                screen.say(&match news {
                    News::New(n, c) => format!(
                        "  {n}  {}, at {}, Glyd {}{}",
                        c.name,
                        c.at.ip(),
                        c.release,
                        nearby::why_not(&c, here, wanted)
                            .map_or(String::new(), |why| format!(": {why}"))
                    ),
                    News::Gone(n, c) => format!("  {n}  {} waits for machines no longer", c.name),
                });
            }
            if !flooded && look.as_ref().is_some_and(Look::flooded) {
                flooded = true;
                screen.say(
                    "So many clusters are announced here that this machine reads no more of them.",
                );
            }
            let seen = look.as_ref().map_or(&nobody, Look::seen);
            let only = seen.only(here, wanted).cloned();
            // (a moment for another of the same name to be seen beside it)
            if (self.o.yes || wanted.is_some())
                && began.elapsed() >= Duration::from_secs(1)
                && let Some(cluster) = only
            {
                return Ok(Sought::Cluster(cluster));
            }
            if !told && began.elapsed() >= LOOKED && seen.all().next().is_none() {
                told = true;
                screen.say(&nothing_seen(nearby::blocked().as_deref()));
            }
            let can = seen
                .all()
                .filter(|(_, c)| nearby::why_not(c, here, wanted).is_none())
                .count();
            let code = "paste the join code from the first machine (good for five minutes from \
                        when it was made)";
            let question = match (&only, can) {
                (Some(c), _) => format!(
                    "Press Enter to ask {} to let this machine in, or {code}: ",
                    c.name
                ),
                (None, 0) => format!("Still looking; or {code}: "),
                (None, _) => format!("Type the number of the one to join, or {code}: "),
            };
            screen.ask(&question)?;
            let line = match console::next(Duration::from_millis(200)) {
                Heard::Line(typed) => typed.line,
                Heard::Nothing => continue,
                Heard::End => {
                    screen.say("");
                    return Err(
                        "no cluster was picked, and this command's input is at its end".into(),
                    );
                }
            };
            screen.typed();
            if line.is_empty() {
                if let Some(cluster) = only {
                    return Ok(Sought::Cluster(cluster));
                }
            } else if line.len() <= 4 {
                match line.parse().ok().and_then(|n| seen.number(n)) {
                    Some(cluster) => match nearby::why_not(cluster, here, wanted) {
                        None => return Ok(Sought::Cluster(cluster.clone())),
                        Some(why) => screen.say(&format!("{}: {why}", cluster.name)),
                    },
                    None => screen.say("No cluster of that number is here."),
                }
            } else {
                match decode(&line) {
                    Ok(code) => return Ok(Sought::Code(Box::new(code))),
                    Err(why) => screen.say(&format!("{why}.")),
                }
            }
        }
    }
    /// Asks the first machine at `at` to let this one in. Its name where it has no time for this
    /// machine now.
    fn ask_at(&self, at: SocketAddr) -> Result<std::result::Result<LetIn, String>> {
        let mut asked = Asked::reach(at, Duration::from_secs(10)).map_err(|e| no_answer(at, e))?;
        let offer = asked.offer().clone();
        let name = offer.name.clone();
        let cluster = Found {
            name: name.clone(),
            release: offer.release.clone(),
            at,
        };
        let wanted = self.o.cluster.as_deref();
        if let Some(why) = nearby::why_not(&cluster, crate::app::release(), wanted) {
            return Err(format!("{name}, at {}: {why}", at.ip()));
        }
        let (node, fingerprint) = crate::cluster::asks_as(self.worker, offer.cluster)?;
        let own = nearby::own_name();
        let mib = |bytes: u64| u32::try_from(bytes >> 20).unwrap_or(0);
        let machine = pairing::Machine {
            version: Version,
            name: own.clone(),
            release: crate::app::release().into(),
            node,
            fingerprint: fingerprint.clone(),
            gpu: self.gpu.as_ref().map_or(String::new(), |g| g.gpu.clone()),
            total: self.gpu.as_ref().map_or(0, |g| mib(g.total)),
            free: self.gpu.as_ref().map_or(0, |g| mib(g.free)),
        };
        asked.knock(machine).map_err(|e| no_answer(at, e))?;
        println!(
            "Asked {name}, at {}, to let this machine in as {own}. Its operator answers there...",
            at.ip()
        );
        let gone = |_| format!("{name} hears this machine no longer: its screen says why");
        let ended = |why: Refusal| refused(&name, why);
        let until = Instant::now() + guests::ANSWER + Duration::from_secs(60);
        // its turn on that screen
        let number = loop {
            match asked.hear(Duration::from_secs(1)).map_err(gone)? {
                Some(Say::Number(number)) => break number,
                Some(Say::Refused(Refusal::Busy)) => return Ok(Err(name)),
                Some(Say::Refused(why)) => return Err(ended(why)),
                None if Instant::now() < until => (),
                _ => return Err(format!("{name} did not answer")),
            }
        };
        let words = asked.words(&number).map_err(|_| {
            format!(
                "not joined: {name} did not keep to the number it began with, as a first machine \
                 does. Another machine may stand between the two"
            )
        })?;
        let mut screen = Screen::default();
        screen.say(&format!("  check words: {words}"));
        // This operator's yes, asked for even with --yes: a machine that only says it is the
        // cluster could let this one in by itself, and it is these words that tell the two apart.
        let question = format!("Does {name} show the same words? [y/N] ");
        let (mut shown, mut welcome) = (Instant::now(), None);
        let mut said = Instant::now();
        loop {
            if screen.ask(&question)? {
                shown = Instant::now();
            }
            match console::next(Duration::from_millis(200)) {
                Heard::Line(typed) => {
                    screen.typed();
                    if typed.at < shown {
                        continue;
                    }
                    if console::yes(&typed.line) {
                        break;
                    }
                    return Err(format!(
                        "not joined. Where the two screens show other words, another machine \
                         stands between them: it was told this machine's name, GPU and public \
                         key, and nothing else. Carry the codes by hand instead (press Enter on \
                         {name})"
                    ));
                }
                Heard::Nothing => (),
                Heard::End => {
                    screen.say("");
                    return Err("not joined: the words are answered for by hand, and this \
                                command's input is at its end"
                        .into());
                }
            }
            if welcome.is_none() {
                match asked.hear(Duration::ZERO).map_err(|e| {
                    screen.say("");
                    gone(e)
                })? {
                    Some(Say::Welcome(text)) => {
                        welcome = Some(text);
                        screen.say(&format!("{name} lets this machine in."));
                        said = Instant::now();
                    }
                    Some(Say::Refused(why)) => {
                        screen.say("");
                        return Err(ended(why));
                    }
                    None => (),
                    Some(_) => return Err(format!("{name} said what it was not asked for")),
                }
            } else if said.elapsed() >= WORKING {
                said = Instant::now();
                asked.say(&Say::Working).map_err(gone)?;
            }
        }
        if welcome.is_none() {
            println!("Waiting for the yes on {name}...");
        }
        let welcome = loop {
            if let Some(text) = welcome.take() {
                break text;
            }
            match asked.hear(Duration::from_secs(1)).map_err(gone)? {
                Some(Say::Welcome(text)) => welcome = Some(text),
                Some(Say::Refused(why)) => return Err(ended(why)),
                None if Instant::now() < until => (),
                _ => return Err(format!("{name} did not answer")),
            }
        };
        let Welcome { code, registry } =
            decode(&welcome).map_err(|_| format!("{name} sent what this glyd does not read"))?;
        // (the cluster's registry is the machine that was asked: no word of it sends this one
        // elsewhere)
        if registry.ip() != at.ip() || registry.port() == 0 {
            return Err(format!("{name} names another machine as its registry's"));
        }
        Ok(Ok(LetIn {
            code,
            registry,
            name,
            node: node.to_string(),
            fingerprint,
            working: Working::start(asked)?,
        }))
    }
}
enum Sought {
    Cluster(Found),
    Code(Box<JoinCode>),
}

/// Why no cluster may be seen here, and what to do then.
fn nothing_seen(blocked: Option<&str>) -> String {
    let program = crate::app::host().name;
    let seen = match blocked {
        Some(why) => format!("This machine cannot look around: {why}."),
        None => "No cluster is seen yet.".to_owned(),
    };
    format!(
        "{seen} The likely reasons:\n  - this machine or the first one is a Mac that has not let \
         this program onto the local network: System Settings > Privacy & Security > Local \
         Network\n  - a firewall, or the network itself (guest Wi-Fi, a VPN), stops multicast \
         (UDP 5353)\n  - {program} up does not wait for a machine now, or was started with \
         --no-announce\nWhat works without: {program} join --at ADDRESS, the address the first \
         machine shows; or its join code, pasted here."
    )
}
/// Why the first machine at `at` was not spoken to.
fn no_answer(at: SocketAddr, error: starlings_security::Error) -> String {
    match error {
        starlings_security::Error::Transport | starlings_security::Error::Expired => format!(
            "nothing answers at {at}. The first machine hears others only while its up waits for \
             them, and its firewall must let TCP {} through",
            at.port()
        ),
        starlings_security::Error::Invalid if !local(at) => {
            format!("{at} is not an address of a local network")
        }
        _ => format!(
            "what answers at {at} is not the first machine of a cluster of this release of Glyd"
        ),
    }
}
fn local(at: SocketAddr) -> bool {
    starlings_security::network::local_address(at, false)
}
/// Why the first machine `name` did not let this one in.
fn refused(name: &str, why: Refusal) -> String {
    match why {
        Refusal::No => format!("not joined: the operator of {name} said no"),
        Refusal::Wait(seconds) => format!(
            "not joined: the operator of {name} said no a short while ago. It hears this machine \
             again in {seconds} s"
        ),
        Refusal::Many => format!(
            "not joined: more machines asked {name} than it hears in {} minutes. Try again later, \
             or carry the codes by hand (press Enter there)",
            guests::WINDOW.as_secs() / 60
        ),
        Refusal::Unanswered => format!("not joined: nobody answered on {name} in time"),
        Refusal::Full => format!("not joined: all machines of {name} are there"),
        Refusal::Whole => "not joined: this machine's GPU holds the model whole, and needs no \
                           cluster for it: serve it here with `glyd serve`"
            .into(),
        Refusal::Release => format!(
            "not joined: {name} runs another release than this machine's Glyd {}: install the \
             same release on both",
            crate::app::release()
        ),
        Refusal::Busy | Refusal::Ended => {
            format!("not joined: {name} could not go on. Its screen says why")
        }
    }
}

/// The Hub name and revision of a model directory in the Hub's cache.
pub(super) fn hub_name(model: &Path) -> Option<[String; 2]> {
    let revision = model.file_name()?.to_str()?;
    let snapshots = model.parent()?;
    let repo = snapshots.parent()?.file_name()?.to_str()?;
    let name = repo.strip_prefix("models--")?.split_once("--")?;
    let hub = [format!("{}/{}", name.0, name.1), revision.to_owned()];
    (snapshots.file_name()? == "snapshots" && hub_ok(&hub)).then_some(hub)
}
/// Whether another machine's word is a model's name and revision: it becomes a path here.
pub(super) fn hub_ok([name, revision]: &[String; 2]) -> bool {
    let part = |p: &str| {
        (1..=96).contains(&p.len())
            && !p.starts_with(['.', '-'])
            && !p.contains("--")
            && !p.contains("..")
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    name.split_once('/')
        .is_some_and(|(org, name)| part(org) && part(name))
        && revision.len() == 40
        && revision.bytes().all(|b| b.is_ascii_hexdigit())
}
/// This machine's own copy of the model that the first one names, where the Hub's cache has it.
pub(super) fn own_copy(hub: &[String; 2]) -> Option<PathBuf> {
    if !hub_ok(hub) {
        return None;
    }
    let copy = crate::surroundings::hub_cache()?
        .join(format!("models--{}", hub[0].replace('/', "--")))
        .join("snapshots")
        .join(&hub[1]);
    copy.join("config.json")
        .is_file()
        .then(|| copy.canonicalize().ok())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_of_the_hubs_cache_is_named_and_nothing_else_becomes_a_path() {
        let rev = "0123456789abcdef0123456789abcdef01234567";
        let at = |repo: &str, folder: &str, rev: &str| {
            hub_name(&Path::new("/h/hub").join(repo).join(folder).join(rev))
        };
        assert_eq!(
            at("models--glyd--Qwen3.8-27B-linnet", "snapshots", rev),
            Some(["glyd/Qwen3.8-27B-linnet".into(), rev.into()])
        );
        assert_eq!(at("models--glyd--M", "blobs", rev), None);
        assert_eq!(at("datasets--glyd--M", "snapshots", rev), None);
        assert_eq!(at("models--glyd--M", "snapshots", "main"), None);
        assert_eq!(hub_name(Path::new("/models/mine")), None);
        for (name, revision) in [
            ("glyd/../../etc", rev),
            ("../x", rev),
            ("glyd/.hidden", rev),
            ("glyd/a--b", rev),
            ("glyd", rev),
            ("glyd/a/b", rev),
            ("glyd/a b", rev),
            ("glyd/M", "../../../../../../../../../../../etc/pass"),
            ("glyd/M", &rev[..39]),
        ] {
            let hub = [name.to_owned(), revision.to_owned()];
            assert!(!hub_ok(&hub), "{hub:?}");
            assert_eq!(own_copy(&hub), None);
        }
    }
    /// The words a machine is turned away with name the cluster and what to do, and the three
    /// likely reasons stand where nothing is seen.
    #[test]
    fn what_goes_wrong_is_said_in_words() {
        let nothing = nothing_seen(None);
        for words in [
            "Local Network",
            "multicast",
            "does not wait for a machine now",
            "join --at ADDRESS",
            "join code",
        ] {
            assert!(nothing.contains(words), "{nothing}");
        }
        assert!(nothing_seen(Some("No route to host")).contains("No route to host"));
        assert!(refused("den", Refusal::Wait(31)).contains("again in 31 s"));
        assert!(refused("den", Refusal::Release).contains("another release"));
        assert!(refused("den", Refusal::Whole).contains("glyd serve"));
        let at = "192.168.1.10:9743".parse().unwrap();
        assert!(no_answer(at, starlings_security::Error::Transport).contains("TCP 9743"));
        let public = "8.8.8.8:9743".parse().unwrap();
        assert!(
            no_answer(public, starlings_security::Error::Invalid).contains("not an address of a")
        );
    }
    /// `status` says open for as long as the lock is held, and closed after it, whatever is
    /// written there.
    #[test]
    fn whether_machines_may_ask_follows_the_lock() {
        let dir = crate::private_tempdir().unwrap();
        let coordinator = dir.path().join("coordinator");
        PrivateDir::ensure(&coordinator).unwrap();
        assert!(joining(&coordinator).is_none());
        let cluster = Found {
            name: "den".into(),
            release: "0.44.0".into(),
            at: "127.0.0.1:0".parse().unwrap(),
        };
        let id = uuid::Uuid::new_v4().to_string().parse().unwrap();
        let waiting = Waiting::open(&coordinator, &cluster, id, false).unwrap();
        let said = joining(&coordinator).unwrap();
        assert!(said.open && said.words.starts_with("JOINING: open"));
        drop(waiting);
        let said = joining(&coordinator).unwrap();
        assert!(!said.open && said.words.starts_with("JOINING: closed"));
    }
}
