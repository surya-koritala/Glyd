//! Room for a model on Windows before it loads. Under WDDM (the display driver model) what a program takes of a GPU counts in Windows' commit charge as well:
//! the memory promised to all programs, which the computer's RAM and its page file together bound. Windows makes the page file larger as the charge nears that
//! bound, where its settings let it, and an allocation asked for while it grows can be refused. So a load on such a GPU has the room made first: where less is
//! free than its plan takes, that much is committed a step at a time, with a short wait where a step is refused, and all of it is given back just before the load
//! takes it. Where the room does not come the load is refused in words, with what is missing.
//!
//! It is a best effort: another program can take the room between the two. Nothing here is done where no GPU of the plan is under WDDM (Linux, macOS, a card in
//! the TCC mode), and nothing waits where the room is there already.
//!
//! What is decided is in functions of figures (`needs`, `make`, `page_file`, `reach`), which the tests run on every system; Windows' own calls are in src/os.rs.

use crate::plan::{host_own, LoadPlan, HOST_OWN_BASE};
use crate::ui::{gb, Done, Refusal};

/// What is committed at a time.
pub const STEP: u64 = 64 << 20;

/// The steps given back while Windows is waited for: the room this program and the others go on in meanwhile.
const CUSHION: usize = 4;

/// The wait after a refused step, how many of them in a row may bring nothing more, and how many there are at most: 5 s and a minute.
#[cfg(windows)]
const PAUSE: std::time::Duration = std::time::Duration::from_millis(100);
const STALLED: usize = 50;
const PAUSES: usize = 600;

/// What gives a load its room in Windows' settings.
pub const PAGE_FILE_FIX: &str = "Let Windows set the page file's size (System Properties, Advanced, Performance, Settings, Advanced, Virtual memory, Change: 'Automatically manage paging file size \
                                 for all drives'), or give it a larger one, and restart Windows";

/// What the load of `plan` commits on Windows, its GPUs in the plan's order each under WDDM or not (`wddm`): what the plan puts on the GPUs under WDDM, and what
/// the computer's memory holds of it (the experts and the dense layers there, and the server's own: `host_own`, no less than its base). The tables read by rows
/// are the model's files mapped, which commit nothing. 0 where no GPU is under WDDM: nothing is asked of such a load.
pub fn needs(plan: &LoadPlan, wddm: &[bool]) -> u64 {
    let on = wddm.iter().filter(|&&w| w).count() as u64;
    if on == 0 {
        return 0;
    }
    let (all, n) = (plan.gpu_total() - plan.reserve, wddm.len() as u64);
    let stages = plan.spread.as_ref().map(|s| &s.stage_bytes).filter(|b| b.len() == wddm.len());
    let cards = match stages {
        _ if on == n => all,
        // (each stage's own bytes, and of what the plan counts for all the GPUs together an equal share)
        Some(b) => {
            let theirs: u64 = b.iter().zip(wddm).filter(|(_, &w)| w).map(|(b, _)| b).sum();
            theirs + all.saturating_sub(b.iter().sum()) / n * on
        }
        None => all / n * on,
    };
    let held = plan.host_tier() - plan.tables;
    cards + held + host_own(held).max(HOST_OWN_BASE)
}

/// The system as `make` asks it: Windows, or a test's.
pub trait System {
    /// What programs may still commit; None where the system does not say.
    fn left(&self) -> Option<u64>;
    /// `bytes` more committed and held: whether they were given.
    fn take(&mut self, bytes: u64) -> bool;
    /// The last bytes taken given back: how many; 0 where none are held.
    fn give(&mut self) -> u64;
    /// A short wait.
    fn pause(&mut self);
}

/// Room for `need` bytes made in `sys`, which holds what it took until it is dropped. Ok: whether anything had to be made (false: the room was there, or the
/// system does not say). Err: the most that could be held.
pub fn make(need: u64, sys: &mut impl System) -> Result<bool, u64> {
    if sys.left().is_none_or(|left| left >= need) {
        return Ok(false);
    }
    let (mut held, mut most, mut stalled, mut pauses) = (0u64, 0u64, 0, 0);
    while held < need {
        let step = STEP.min(need - held);
        if sys.take(step) {
            held += step;
            if held > most {
                (most, stalled) = (held, 0);
            }
            continue;
        }
        for _ in 0..CUSHION {
            held -= sys.give();
        }
        if stalled == STALLED || pauses == PAUSES {
            return Err(most);
        }
        (stalled, pauses) = (stalled + 1, pauses + 1);
        sys.pause();
    }
    Ok(true)
}

/// The refusal of a load at `level` that takes `need` bytes, `missing` of which Windows does not give.
pub fn refusal(level: &str, need: u64, missing: u64) -> Refusal {
    Refusal::unsupported(
        format!(
            "the model does not fit at the {level} level: it takes about {} of Windows' memory for programs (RAM and page file together; what it puts on the graphics card counts there too), and {} \
             of that are missing",
            gb(need),
            gb(missing.max(STEP))
        ),
        format!("{PAGE_FILE_FIX}; or close other programs, or run a smaller model, a lower level or less context (--context 4096)"),
    )
}

/// The room of `plan`'s load on the GPUs `devices` made before it, on Windows under WDDM; `say` is given a line where that may take a moment.
/// Err: it cannot be had.
pub fn before_a_load(plan: &LoadPlan, devices: &[i32], say: &dyn Fn(&str)) -> Done<()> {
    #[cfg(windows)]
    {
        // (a spread plan's own GPUs, in the order of its stages)
        let devices = plan.spread.as_ref().map_or(devices, |s| &s.devices);
        let wddm: Vec<bool> = devices.iter().map(|&d| crate::dev::Dev::wddm(d)).collect();
        let need = needs(plan, &wddm);
        if crate::os::commit().is_some_and(|(_, left)| left < need) {
            say("Waiting for Windows to make room for the model");
        }
        let mut here = Here(crate::os::win::Committed::with_room_for((need / STEP) as usize + 1));
        make(need, &mut here).map_err(|most| refusal(plan.level, need, need - most))?;
    }
    #[cfg(not(windows))]
    let _ = (plan, devices, say);
    Ok(())
}

#[cfg(windows)]
struct Here(crate::os::win::Committed);

#[cfg(windows)]
impl System for Here {
    fn left(&self) -> Option<u64> {
        crate::os::commit().map(|(_, left)| left)
    }
    fn take(&mut self, bytes: u64) -> bool {
        self.0.take(bytes as usize)
    }
    fn give(&mut self) -> u64 {
        self.0.give() as u64
    }
    fn pause(&mut self) {
        std::thread::sleep(PAUSE);
    }
}

/// How Windows' page file is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageFile {
    /// Windows sets a page file's size. The most it lets it reach is its own choice, made when it starts, and is not said.
    Managed,
    /// Sizes given by hand: the most the page files reach together, in bytes.
    Fixed(u64),
    /// There is none.
    None,
}

/// The setting from the registry's lines (`os::page_files`): `C:\pagefile.sys 4096 8192`, a file with its least and most in MB; `0 0`, or no sizes, where Windows
/// sets them.
pub fn page_file(lines: &[String]) -> PageFile {
    let mut most = None;
    for line in lines.iter().filter(|l| !l.trim().is_empty()) {
        let mut words = line.split_whitespace().rev().map(|w| w.parse::<u64>().ok());
        match (words.next().flatten(), words.next().flatten()) {
            (Some(max), Some(min)) if max.max(min) > 0 => most = Some(most.unwrap_or(0u64).saturating_add(max.max(min).saturating_mul(1 << 20))),
            _ => return PageFile::Managed,
        }
    }
    most.map_or(PageFile::None, PageFile::Fixed)
}

/// The most programs can commit in all on a computer of `ram` bytes, whose bound is `limit` now; None where Windows sets the page file's size, for the most it
/// lets it reach is not said.
pub fn reach(ram: u64, limit: u64, file: PageFile) -> Option<u64> {
    match file {
        PageFile::Managed => None,
        PageFile::Fixed(most) => Some(limit.max(ram.saturating_add(most))),
        PageFile::None => Some(limit),
    }
}

/// `glyd doctor`'s words on Windows: the bound, what is free of it and how the page file is set (`file`; None: not read); and whether the page file is too
/// small for a model that fills the graphics card of `card` bytes (0: none is under WDDM).
pub fn words(ram: u64, (limit, left): (u64, u64), file: Option<PageFile>, card: u64) -> (String, bool) {
    let set = match file {
        Some(PageFile::Managed) => "; Windows sets the page file's size and makes it larger as programs need it".to_string(),
        Some(PageFile::Fixed(most)) => format!("; the page file is set by hand to {} at the most", gb(most)),
        Some(PageFile::None) => "; there is no page file".to_string(),
        None => String::new(),
    };
    let counts = if card > 0 { "; what a model takes of the graphics card counts here too" } else { "" };
    let taken = limit.saturating_sub(left);
    let small = card > 0 && file.and_then(|f| reach(ram, limit, f)).is_some_and(|most| most < taken.saturating_add(card).saturating_add(HOST_OWN_BASE));
    let short = if small { ": too little for a model that fills the card" } else { "" };
    (format!("{} free of {} for programs, RAM and page file together{counts}{set}{short}", gb(left), gb(limit)), small)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{Head, Kind, Spread};

    const GIB: u64 = 1 << 30;

    /// A computer whose bound grows by `grows` at each wait, up to `most`.
    struct Made {
        limit: u64,
        most: u64,
        grows: u64,
        used: u64,
        held: Vec<u64>,
        pauses: usize,
        /// The least that was free at a wait.
        least: u64,
        takes: usize,
    }

    impl Made {
        fn new(limit: u64, most: u64, grows: u64, used: u64) -> Made {
            Made { limit, most, grows, used, held: Vec::new(), pauses: 0, least: u64::MAX, takes: 0 }
        }
        fn free(&self) -> u64 {
            self.limit - self.used - self.held.iter().sum::<u64>()
        }
    }

    impl System for Made {
        fn left(&self) -> Option<u64> {
            Some(self.free())
        }
        fn take(&mut self, bytes: u64) -> bool {
            self.takes += 1;
            let given = self.free() >= bytes;
            if given {
                self.held.push(bytes);
            }
            given
        }
        fn give(&mut self) -> u64 {
            self.held.pop().unwrap_or(0)
        }
        fn pause(&mut self) {
            self.least = self.least.min(self.free());
            self.pauses += 1;
            self.limit = (self.limit + self.grows).min(self.most);
        }
    }

    /// Room that is there is not touched and nothing waits; a system that does not say is left alone.
    #[test]
    fn room_that_is_there_is_not_made() {
        let mut s = Made::new(40 * GIB, 40 * GIB, 0, 10 * GIB);
        assert_eq!((make(30 * GIB, &mut s), s.takes, s.pauses), (Ok(false), 0, 0));
        assert_eq!((make(0, &mut s), s.takes), (Ok(false), 0));
        struct Silent;
        impl System for Silent {
            fn left(&self) -> Option<u64> {
                None
            }
            fn take(&mut self, _: u64) -> bool {
                unreachable!()
            }
            fn give(&mut self) -> u64 {
                unreachable!()
            }
            fn pause(&mut self) {
                unreachable!()
            }
        }
        assert_eq!(make(30 * GIB, &mut Silent), Ok(false));
    }

    /// A page file that grows gives the room, all of it to the byte, after some waits, in each of which other programs have a cushion.
    #[test]
    fn room_is_made_as_the_page_file_grows() {
        let need = 20 * GIB + 12345;
        let mut s = Made::new(18 * GIB, 64 * GIB, GIB, 3 * GIB);
        assert_eq!(make(need, &mut s), Ok(true));
        assert_eq!(s.held.iter().sum::<u64>(), need);
        assert!((1..=PAUSES).contains(&s.pauses) && s.least >= CUSHION as u64 * STEP, "{} {}", s.pauses, s.least);
    }

    /// A page file at its most: the wait ends after `STALLED` that bring nothing, one that creeps after `PAUSES`, each with the most that was held.
    #[test]
    fn room_that_does_not_come_is_given_up_in_time() {
        let mut s = Made::new(18 * GIB, 18 * GIB, 0, 3 * GIB);
        assert_eq!((make(20 * GIB, &mut s), s.pauses), (Err(15 * GIB), STALLED));
        let mut s = Made::new(18 * GIB, u64::MAX, STEP / 16, 3 * GIB);
        let most = make(200 * GIB, &mut s).unwrap_err();
        assert!(s.pauses == PAUSES && most > 15 * GIB && most < 20 * GIB, "{} {most}", s.pauses);
        // (nothing free at all)
        let mut s = Made::new(18 * GIB, 18 * GIB, 0, 18 * GIB);
        assert_eq!(make(GIB, &mut s), Err(0));
    }

    fn plan() -> LoadPlan {
        LoadPlan {
            kind: Kind::Qwen3,
            family: "Qwen3",
            level: "kestrel",
            layout: crate::weights::Layout::Tiered,
            context: 8192,
            users: 1,
            chunk: 512,
            pass: 0,
            weights: 16 * GIB,
            bf16: 32 * GIB,
            kv: 2 * GIB,
            kv12: false,
            notes: 0,
            work: GIB,
            draft: 0,
            head: Head::None,
            guesses: 0,
            reserve: 2 * GIB,
            free: 23 * GIB,
            gpu: "a card".into(),
            experts: None,
            spread: None,
            tables: 0,
            embed: 0,
            copies: 0,
        }
    }

    /// What a load commits: the plan's bytes on the card without what it keeps free, and the program's own; nothing on a card that is not under WDDM.
    #[test]
    fn a_load_needs_what_its_plan_takes() {
        let p = plan();
        assert_eq!(needs(&p, &[true]), 19 * GIB + HOST_OWN_BASE);
        assert_eq!((needs(&p, &[false]), needs(&p, &[])), (0, 0));
        // (tables read from the files mapped commit nothing)
        assert_eq!(needs(&p.clone().with_tables(5 * GIB), &[true]), 19 * GIB + HOST_OWN_BASE);
        // two stages, with experts in the computer's memory: both cards, or the one under WDDM with its share of the rest
        let spread = Spread {
            cuts: vec![4],
            devices: vec![0, 1],
            across: false,
            nccl: false,
            coded: false,
            twelve: false,
            places: vec![8, 8],
            experts_per_layer: 64,
            host_bytes: 40 * GIB,
            host_per_stage: vec![20 * GIB, 20 * GIB],
            gpu_bytes: 16 * GIB,
            dense: 0,
            dense_bytes: 0,
            stage_bytes: vec![10 * GIB, 7 * GIB],
        };
        let two = LoadPlan { spread: Some(spread), ..p };
        let host = 40 * GIB + host_own(40 * GIB);
        assert_eq!(needs(&two, &[true, true]), 19 * GIB + host);
        assert_eq!(needs(&two, &[false, true]), 7 * GIB + GIB + host);
        assert_eq!(needs(&two, &[false, false]), 0);
    }

    /// The refusal: what is missing in GB and the fix, with the status of a model that does not fit.
    #[test]
    fn the_refusal_says_what_is_missing_and_the_fix() {
        let r = refusal("kestrel", 20_000_000_000, 3_100_000_000);
        assert!(r.what.contains("kestrel") && r.what.contains("20.0 GB") && r.what.contains("3.1 GB of that are missing"), "{}", r.what);
        assert!(r.fix.contains("Automatically manage paging file size") && r.fix.contains("smaller model") && r.fix.contains("lower level"), "{}", r.fix);
        assert_eq!(r.code, crate::ui::CANNOT);
        assert!(!r.what.contains("  ") && !r.fix.contains("  "), "{r}");
    }

    #[test]
    fn the_page_file_as_the_registry_says_it() {
        let of = |l: &[&str]| page_file(&l.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        assert_eq!(of(&[r"?:\pagefile.sys"]), PageFile::Managed);
        assert_eq!(of(&[r"C:\pagefile.sys 0 0"]), PageFile::Managed);
        assert_eq!(of(&[r"C:\pagefile.sys 1024 4096"]), PageFile::Fixed(4 * GIB));
        assert_eq!(of(&[r"C:\pagefile.sys 1024 4096", r"D:\pagefile.sys 2048 2048"]), PageFile::Fixed(6 * GIB));
        assert_eq!(of(&[r"C:\pagefile.sys 1024 4096", r"D:\pagefile.sys 0 0"]), PageFile::Managed);
        assert_eq!((of(&[]), of(&[""])), (PageFile::None, PageFile::None));
        assert_eq!(reach(16 * GIB, 18 * GIB, PageFile::Fixed(4 * GIB)), Some(20 * GIB));
        assert_eq!(reach(16 * GIB, 18 * GIB, PageFile::Managed), None);
    }

    /// The doctor's words: too small only where the most is known and a model that fills the card is past it.
    #[test]
    fn the_doctor_says_where_the_page_file_is_too_small() {
        let now = (18 * GIB, 14 * GIB);
        let (said, small) = words(16 * GIB, now, Some(PageFile::Fixed(4 * GIB)), 24 * GIB);
        assert!(small && said.contains("15.0 GB free of 19.3 GB") && said.contains("4.3 GB at the most") && said.contains("too little"), "{said}");
        assert!(words(16 * GIB, now, Some(PageFile::None), 24 * GIB).1);
        for (file, card) in [
            (Some(PageFile::Managed), 24 * GIB),
            (None, 24 * GIB),
            (Some(PageFile::Fixed(4 * GIB)), 0),
            (Some(PageFile::Fixed(40 * GIB)), 24 * GIB),
            (Some(PageFile::Fixed(4 * GIB)), 8 * GIB),
        ] {
            let (said, small) = words(16 * GIB, now, file, card);
            assert!(!small && !said.contains("too little"), "{file:?} {card}: {said}");
        }
    }
}
