//! The machine's links, as the planner of several GPUs and machines needs them (#194): each GPU's PCIe link (its generation and width now, and the
//! most the slot and the card allow), the memory node it hangs off, and the network cards with their rates and whether each carries RDMA. Read from
//! Linux's sysfs, with no library and no driver call, so it is the same reading on a machine whose GPUs this build does not drive; elsewhere there is
//! none. `glyd doctor` shows it, and notes a GPU whose link runs below what it could.
//!
//! How the GPUs of one machine meet (`Pair`) is the driver's word (whether each reaches the other's memory, and whether by a link of their own) with the
//! path the system's PCI tree gives, and the rate of a copy between them: measured once, the first time a plan looks at the machine, and kept in the cache
//! beside each GPU's own rates (`pairs_in`).

use std::path::Path;

/// One GPU's PCIe link.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuLink {
    /// Its PCI address (`0000:01:00.0`).
    pub address: String,
    pub vendor: &'static str,
    /// The link now, and the most it could be: (generation, lanes). None where the system does not say (a virtual machine's passed-through card).
    pub now: Option<(u8, u8)>,
    pub most: Option<(u8, u8)>,
    /// The memory node it is attached to; None on a machine of one node.
    pub numa: Option<u32>,
}

/// One network card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Nic {
    pub name: String,
    /// Its rate in megabits a second; None where its link is down or the driver does not say.
    pub mbps: Option<u64>,
    /// It carries RDMA (InfiniBand, RoCE, or a cloud's own: the kernel lists an RDMA device over it).
    pub rdma: bool,
}

/// What lies between two GPUs of the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// A link of their own (NVLink, xGMI).
    Link,
    /// A PCIe switch.
    Switch,
    /// The computer's PCIe root, on one memory node.
    Root,
    /// Two memory nodes, and the link between the processors.
    Nodes,
    /// The system does not say (a virtual machine, or no PCI tree).
    Unknown,
}

impl Way {
    const ALL: [(Way, &'static str, &'static str); 5] = [
        (Way::Link, "link", "by a link of their own"),
        (Way::Switch, "switch", "over a PCIe switch"),
        (Way::Root, "root", "over the computer's PCIe root"),
        (Way::Nodes, "nodes", "across the memory nodes"),
        (Way::Unknown, "unknown", "over a path the system does not say"),
    ];

    /// Its word in JSON.
    pub fn word(self) -> &'static str {
        Way::ALL.iter().find(|w| w.0 == self).map_or("unknown", |w| w.1)
    }

    fn words(self) -> &'static str {
        Way::ALL.iter().find(|w| w.0 == self).map_or("", |w| w.2)
    }
}

/// Two GPUs of the machine (the driver's ordinals), and how they meet.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pair {
    pub gpus: (i32, i32),
    pub way: Way,
    /// Each reads and writes the other's memory directly (peer access); else what goes between them goes through the computer's memory.
    pub direct: bool,
    /// The rate of a copy between them, GB/s: a direct one, else through the computer's memory. None where it was not measured.
    pub gbs: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Topology {
    pub gpus: Vec<GpuLink>,
    /// How each two of the GPUs the driver shows meet (`pairs_in`; empty until the driver is asked, and on a machine of one).
    pub pairs: Vec<Pair>,
    pub nics: Vec<Nic>,
    /// The memory nodes of the machine (1 where the system lists none).
    pub numa_nodes: usize,
}

/// The PCIe generation of a link's rate as sysfs writes it (`16.0 GT/s PCIe`, `8 GT/s`).
pub fn generation(rate: &str) -> Option<u8> {
    let gts: f64 = rate.split_whitespace().next()?.parse().ok()?;
    [(2.5, 1), (5.0, 2), (8.0, 3), (16.0, 4), (32.0, 5), (64.0, 6)].iter().find(|(r, _)| (gts - r).abs() < 0.01).map(|&(_, g)| g)
}

/// The bytes a second a link of `lanes` lanes of PCIe `generation` carries, its coding taken off.
pub fn link_rate((generation, lanes): (u8, u8)) -> f64 {
    let lane = match generation {
        0 | 1 => 0.25e9,
        2 => 0.5e9,
        3 => 0.985e9,
        4 => 1.969e9,
        5 => 3.938e9,
        _ => 7.563e9,
    };
    lane * lanes as f64
}

/// The bytes a second the link of the GPU at the PCI address `gpu` carries at the most (`link_rate`); None where the system does not say.
pub fn bus_rate(gpu: &str) -> Option<f64> {
    probe().gpus.iter().find(|g| g.address == gpu)?.most.map(link_rate)
}

fn text(p: &Path) -> Option<String> {
    std::fs::read_to_string(p).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

fn hex(p: &Path) -> Option<u32> {
    u32::from_str_radix(text(p)?.trim_start_matches("0x"), 16).ok()
}

/// A PCI address as sysfs writes it, of the driver's letters for it (an eight-figure domain, capitals).
pub fn address(driver: &str) -> Option<String> {
    let t = driver.trim().to_ascii_lowercase();
    let (domain, rest) = t.split_once(':')?;
    let domain = u32::from_str_radix(domain, 16).ok()?;
    let plain = |p: &str, n: usize| p.len() == n && p.bytes().all(|b| b.is_ascii_hexdigit());
    let (bus, slot) = rest.split_once(':')?;
    let (slot, function) = slot.split_once('.')?;
    (plain(bus, 2) && plain(slot, 2) && plain(function, 1)).then(|| format!("{domain:04x}:{rest}"))
}

/// What lies between the GPUs at the PCI addresses `a` and `b` by the PCI tree of `sys`: the deepest device both hang off is a switch's port (a PCI device), or
/// the root of the machine's PCIe, or there is none, and the two are on roots of their own.
fn way_in(sys: &Path, a: &str, b: &str) -> Way {
    let devices = sys.join("bus/pci/devices");
    let place = |x: &str| {
        // (a device's folder, by its own link: .../devices/pci0000:00/0000:00:01.0/0000:01:00.0)
        let real = std::fs::canonicalize(devices.join(x)).ok()?;
        let parts: Vec<String> = real.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
        let root = parts.iter().position(|p| p.starts_with("pci"))?;
        let node = text(&real.join("numa_node")).and_then(|n| n.parse::<i64>().ok()).filter(|n| *n >= 0);
        Some((parts[root..].to_vec(), node))
    };
    let (Some((pa, na)), Some((pb, nb))) = (place(a), place(b)) else { return Way::Unknown };
    match pa.iter().zip(&pb).take_while(|(x, y)| x == y).count() {
        // (the root alone, or not that either: two roots of one processor are one memory node's)
        0 | 1 if na.is_some() && nb.is_some() && na != nb => Way::Nodes,
        0 | 1 => Way::Root,
        _ => Way::Switch,
    }
}

const PAIRS_SCHEMA: &str = "glyd-pairs/1";

/// What the driver is asked of two GPUs, and how a copy between them is measured (a test's made-up ones).
pub struct Asks<'a> {
    /// (each reaches the other directly, by a link of their own)
    pub kind: &'a dyn Fn(i32, i32) -> (bool, bool),
    /// The rate of a copy, bytes a second; `true`: a direct one.
    pub rate: Option<&'a dyn Fn(i32, i32, bool) -> Option<f64>>,
}

/// How each two of `gpus` (the driver's ordinal, the GPU's name and its PCI address) meet: what `root` keeps (`rates/pairs.json`) where it was measured on
/// these GPUs with the same word of the driver, else asked and measured now (`Asks::rate`) and kept. Empty with fewer than two.
pub fn pairs_in(root: &Path, sys: &Path, gpus: &[(i32, String, Option<String>)], asks: &Asks) -> Vec<Pair> {
    let file = root.join("rates").join("pairs.json");
    let of: Vec<String> = gpus.iter().map(|(o, name, at)| format!("{o} {name} {}", at.as_deref().unwrap_or("?"))).collect();
    let kept = std::fs::read_to_string(&file)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .filter(|v| v["schema"] == PAIRS_SCHEMA && v["gpus"].as_array().is_some_and(|g| g.iter().map(|x| x.as_str()).eq(of.iter().map(|x| Some(x.as_str())))));
    let rate_kept = |a: i32, b: i32, direct: bool| {
        let all = kept.as_ref()?["pairs"].as_array()?;
        let p = all.iter().find(|p| p["gpus"][0].as_i64() == Some(a.into()) && p["gpus"][1].as_i64() == Some(b.into()))?;
        p["gbs"].as_f64().filter(|r| p["direct"].as_bool() == Some(direct) && *r > 0.0)
    };
    let (mut pairs, mut measured) = (Vec::new(), false);
    for (i, (a, _, at)) in gpus.iter().enumerate() {
        for (b, _, bt) in &gpus[i + 1..] {
            let (direct, link) = (asks.kind)(*a, *b);
            let way = match (link, at, bt) {
                (true, ..) => Way::Link,
                (_, Some(x), Some(y)) => way_in(sys, x, y),
                _ => Way::Unknown,
            };
            let gbs = rate_kept(*a, *b, direct).or_else(|| {
                let r = (asks.rate?)(*a, *b, direct).filter(|r| r.is_finite() && *r > 0.0)? / 1e9;
                measured = true;
                Some((r * 10.0).round() / 10.0)
            });
            pairs.push(Pair { gpus: (*a, *b), way, direct, gbs });
        }
    }
    if measured {
        let v = serde_json::json!({"schema": PAIRS_SCHEMA, "gpus": of, "pairs": pairs.iter().map(Pair::json).collect::<Vec<_>>()});
        let _ = std::fs::create_dir_all(root.join("rates"));
        let _ = std::fs::write(file, v.to_string());
    }
    pairs
}

/// `pairs_in` of the GPUs `gpus` (ordinal and name) of this computer, by its driver. `measure`: a rate that is not kept is measured now.
pub fn pairs_of(gpus: &[(i32, String)], measure: bool) -> Vec<Pair> {
    if gpus.len() < 2 {
        return Vec::new();
    }
    let gpus: Vec<_> = gpus.iter().map(|(o, name)| (*o, name.clone(), crate::dev::pci_address(*o))).collect();
    let rate = |a: i32, b: i32, direct: bool| crate::dev::pair_rate(a, b, direct).ok();
    let asks = Asks { kind: &crate::dev::pair_kind, rate: measure.then_some(&rate) };
    pairs_in(&crate::store::cache_root(), Path::new("/sys"), &gpus, &asks)
}

/// How the GPUs meet, in words, the pairs that meet the same way together with the rates between them (`GPUs 0-1, 2-3 directly over NVLink, 45 GB/s`).
pub fn pairs_words(pairs: &[Pair]) -> String {
    let mut said: Vec<((Way, bool), Vec<&Pair>)> = Vec::new();
    for p in pairs {
        match said.iter_mut().find(|(k, _)| *k == (p.way, p.direct)) {
            Some((_, of)) => of.push(p),
            None => said.push(((p.way, p.direct), vec![p])),
        }
    }
    let all = said.len() == 1 && pairs.len() > 1;
    let one = |((way, direct), of): &((Way, bool), Vec<&Pair>)| {
        let who = match all {
            true => "every two GPUs".to_string(),
            false => format!("GPUs {}", of.iter().map(|p| format!("{}-{}", p.gpus.0, p.gpus.1)).collect::<Vec<_>>().join(", ")),
        };
        let rates: Vec<f64> = of.iter().filter_map(|p| p.gbs).collect();
        let (least, most) = rates.iter().fold((f64::MAX, 0.0f64), |(l, m), r| (l.min(*r), m.max(*r)));
        let rate = match rates.is_empty() {
            true => String::new(),
            false if most - least < 0.5 => format!(", {most:.1} GB/s"),
            false => format!(", {least:.1} to {most:.1} GB/s"),
        };
        // (a pair that does not reach each other: where it would go, and that it goes through the computer's memory)
        let how = if *direct { "directly" } else { "through the computer's memory" };
        format!("{who} {how} {}{rate}", way.words())
    };
    said.iter().map(one).collect::<Vec<_>>().join("; ")
}

/// The topology of this machine (Linux; empty elsewhere).
pub fn probe() -> Topology {
    probe_in(Path::new("/sys"))
}

/// `probe` of a sysfs tree at `sys` (a test's made-up one).
pub fn probe_in(sys: &Path) -> Topology {
    let mut t = Topology { numa_nodes: 1, ..Topology::default() };
    if let Ok(rd) = std::fs::read_dir(sys.join("bus/pci/devices")) {
        for e in rd.flatten() {
            let d = e.path();
            // (a display controller: VGA 0x0300, 3D 0x0302; a card of NVIDIA, AMD or Intel)
            let class = hex(&d.join("class")).unwrap_or(0) >> 8;
            let vendor = match hex(&d.join("vendor")) {
                Some(0x10de) => "NVIDIA",
                Some(0x1002) => "AMD",
                Some(0x8086) => "Intel",
                _ => continue,
            };
            if class != 0x0300 && class != 0x0302 {
                continue;
            }
            let link = |rate: &str, width: &str| Some((generation(&text(&d.join(rate))?)?, text(&d.join(width))?.parse::<u8>().ok().filter(|w| *w > 0)?));
            t.gpus.push(GpuLink {
                address: e.file_name().to_string_lossy().into_owned(),
                vendor,
                now: link("current_link_speed", "current_link_width"),
                most: link("max_link_speed", "max_link_width"),
                numa: text(&d.join("numa_node")).and_then(|n| n.parse::<i64>().ok()).and_then(|n| u32::try_from(n).ok()),
            });
        }
    }
    t.gpus.sort_by(|a, b| a.address.cmp(&b.address));
    if let Ok(rd) = std::fs::read_dir(sys.join("class/net")) {
        for e in rd.flatten() {
            let d = e.path();
            // (a card of the machine has a device under it; a loopback, a bridge or a container's pair has none)
            if !d.join("device").exists() {
                continue;
            }
            let mbps = text(&d.join("speed")).and_then(|s| s.parse::<i64>().ok()).and_then(|s| u64::try_from(s).ok()).filter(|s| *s > 0);
            let rdma = std::fs::read_dir(d.join("device/infiniband")).is_ok_and(|mut r| r.next().is_some());
            t.nics.push(Nic { name: e.file_name().to_string_lossy().into_owned(), mbps, rdma });
        }
    }
    t.nics.sort_by(|a, b| a.name.cmp(&b.name));
    if let Ok(rd) = std::fs::read_dir(sys.join("devices/system/node")) {
        let n = rd.flatten().filter(|e| e.file_name().to_string_lossy().strip_prefix("node").is_some_and(|k| k.parse::<u32>().is_ok())).count();
        t.numa_nodes = n.max(1);
    }
    t
}

fn link_words(l: (u8, u8)) -> String {
    format!("PCIe {} x{}", l.0, l.1)
}

fn rate_words(mbps: u64) -> String {
    if mbps >= 1000 && mbps % 1000 == 0 {
        format!("{} Gb/s", mbps / 1000)
    } else {
        format!("{mbps} Mb/s")
    }
}

impl Pair {
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"gpus": [self.gpus.0, self.gpus.1], "way": self.way.word(), "direct": self.direct, "gbs": self.gbs})
    }
}

impl Topology {
    /// Whether the system said anything.
    pub fn is_empty(&self) -> bool {
        self.gpus.is_empty() && self.nics.is_empty() && self.pairs.is_empty()
    }

    /// The GPUs whose link runs below what the slot and the card allow, each with both.
    pub fn slow_links(&self) -> Vec<String> {
        self.gpus
            .iter()
            .filter_map(|g| match (g.now, g.most) {
                (Some(now), Some(most)) if now.0 < most.0 || now.1 < most.1 => Some(format!("{} at {} of {}", g.address, link_words(now), link_words(most))),
                _ => None,
            })
            .collect()
    }

    /// One line for `glyd doctor`: the GPUs' links, the memory nodes, the network cards.
    pub fn words(&self) -> String {
        let mut parts = Vec::new();
        for g in &self.gpus {
            let link = g.now.map_or("link not said".to_string(), link_words);
            let node = g.numa.filter(|_| self.numa_nodes > 1).map_or(String::new(), |n| format!(", memory node {n}"));
            parts.push(format!("{} {} {link}{node}", g.vendor, g.address));
        }
        if !self.pairs.is_empty() {
            parts.push(pairs_words(&self.pairs));
        }
        if self.numa_nodes > 1 {
            parts.push(format!("{} memory nodes", self.numa_nodes));
        }
        for n in &self.nics {
            let rate = n.mbps.map_or("link down or rate not said".to_string(), rate_words);
            parts.push(format!("{} {rate}{}", n.name, if n.rdma { ", RDMA" } else { "" }));
        }
        if parts.is_empty() {
            "the system lists no GPU link and no network card".to_string()
        } else {
            parts.join("; ")
        }
    }

    /// The same as JSON, for `glyd doctor --json` and a machine's description.
    pub fn json(&self) -> serde_json::Value {
        let link = |l: Option<(u8, u8)>| l.map(|(g, w)| serde_json::json!({"generation": g, "width": w}));
        serde_json::json!({
            "gpus": self.gpus.iter().map(|g| serde_json::json!({
                "address": g.address, "vendor": g.vendor, "link": link(g.now), "link_most": link(g.most), "numa_node": g.numa,
            })).collect::<Vec<_>>(),
            "pairs": self.pairs.iter().map(Pair::json).collect::<Vec<_>>(),
            "numa_nodes": self.numa_nodes,
            "nics": self.nics.iter().map(|n| serde_json::json!({"name": n.name, "mbps": n.mbps, "rdma": n.rdma})).collect::<Vec<_>>(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A link's rate by its generation and lanes, as PCI-SIG gives them after the coding.
    #[test]
    fn a_links_rate_is_its_lanes_times_its_generations() {
        for ((link, gb), tol) in [((3, 8), 7.88), ((4, 16), 31.5), ((5, 16), 63.0), ((1, 16), 4.0)].into_iter().zip([0.01; 4]) {
            assert!((link_rate(link) / 1e9 / gb - 1.0).abs() < tol, "{link:?}: {}", link_rate(link));
        }
    }

    #[cfg(unix)]
    fn put(root: &Path, file: &str, text: &str) {
        let p = root.join(file);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    /// A made-up sysfs of two NVIDIA cards (one on a link below what it could be), an audio function and a bridge that are no GPU, two memory nodes, a
    /// 25 Gb/s card with RDMA, a card whose link is down, and a loopback: what is read, the line for `doctor`, the slow link named, and the JSON.
    // (a sysfs is Linux's; its names, a PCI address with colons, are not file names on Windows)
    #[cfg(unix)]
    #[test]
    fn the_links_of_a_machine_are_read_from_sysfs() {
        let sys = std::env::temp_dir().join(format!("glyd-topology-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&sys);
        let pci = "bus/pci/devices";
        for (addr, vendor, class, now, most, node) in [
            ("0000:01:00.0", "0x10de", "0x030000", ("16.0 GT/s PCIe", "16"), ("16.0 GT/s PCIe", "16"), "0"),
            ("0000:81:00.0", "0x10de", "0x030200", ("8.0 GT/s PCIe", "8"), ("16.0 GT/s PCIe", "16"), "1"),
            ("0000:01:00.1", "0x10de", "0x040300", ("16.0 GT/s PCIe", "16"), ("16.0 GT/s PCIe", "16"), "0"),
            ("0000:00:01.0", "0x1022", "0x060400", ("16.0 GT/s PCIe", "16"), ("16.0 GT/s PCIe", "16"), "-1"),
        ] {
            for (f, v) in [
                ("vendor", vendor),
                ("class", class),
                ("current_link_speed", now.0),
                ("current_link_width", now.1),
                ("max_link_speed", most.0),
                ("max_link_width", most.1),
                ("numa_node", node),
            ] {
                put(&sys, &format!("{pci}/{addr}/{f}"), &format!("{v}\n"));
            }
        }
        put(&sys, "devices/system/node/node0/x", "");
        put(&sys, "devices/system/node/node1/x", "");
        put(&sys, "devices/system/node/possible", "0-1");
        put(&sys, "class/net/eth0/speed", "25000\n");
        put(&sys, "class/net/eth0/device/infiniband/mlx5_0/x", "");
        put(&sys, "class/net/eth1/speed", "-1\n");
        put(&sys, "class/net/eth1/device/x", "");
        put(&sys, "class/net/lo/speed", "");
        let t = probe_in(&sys);
        assert_eq!(t.gpus.len(), 2);
        assert_eq!((t.gpus[0].now, t.gpus[0].most, t.gpus[0].numa), (Some((4, 16)), Some((4, 16)), Some(0)));
        assert_eq!((t.gpus[1].address.as_str(), t.gpus[1].now, t.gpus[1].most, t.gpus[1].numa), ("0000:81:00.0", Some((3, 8)), Some((4, 16)), Some(1)));
        assert_eq!(t.numa_nodes, 2);
        assert_eq!(t.nics, [Nic { name: "eth0".into(), mbps: Some(25000), rdma: true }, Nic { name: "eth1".into(), mbps: None, rdma: false }]);
        assert_eq!(t.slow_links(), ["0000:81:00.0 at PCIe 3 x8 of PCIe 4 x16"]);
        assert_eq!(
            t.words(),
            "NVIDIA 0000:01:00.0 PCIe 4 x16, memory node 0; NVIDIA 0000:81:00.0 PCIe 3 x8, memory node 1; 2 memory nodes; eth0 25 Gb/s, RDMA; eth1 link down or rate not said"
        );
        let j = t.json();
        assert_eq!(
            (j["gpus"][1]["link"]["generation"].as_u64(), j["gpus"][1]["link_most"]["width"].as_u64(), j["nics"][0]["rdma"].as_bool()),
            (Some(3), Some(16), Some(true))
        );
        // (nothing there: nothing said, and no panic)
        let none = probe_in(&sys.join("nothing"));
        assert!(none.is_empty() && none.numa_nodes == 1 && none.words().contains("no GPU link"));
        assert_eq!((generation("32.0 GT/s PCIe"), generation("2.5 GT/s"), generation("Unknown")), (Some(5), Some(1), None));
        let _ = std::fs::remove_dir_all(&sys);
    }

    /// Four GPUs of a made-up PCI tree: 0 and 1 under one switch, 2 on the same root, 3 on the other processor's; and what the driver says of them. The rates
    /// are measured once: the next look reads what was kept, a driver that now says otherwise measures that pair again, and other GPUs measure all of theirs.
    #[cfg(unix)]
    #[test]
    fn how_the_gpus_meet_is_read_once_and_kept() {
        use std::cell::RefCell;
        let root = std::env::temp_dir().join(format!("glyd-pairs-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&root);
        let sys = root.join("sys");
        for (addr, at, node) in [
            ("0000:03:00.0", "pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:00.0/0000:03:00.0", "0"),
            ("0000:04:00.0", "pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:04:00.0", "0"),
            ("0000:05:00.0", "pci0000:00/0000:00:02.0/0000:05:00.0", "0"),
            ("0000:81:00.0", "pci0000:80/0000:80:01.0/0000:81:00.0", "1"),
        ] {
            put(&sys, &format!("devices/{at}/numa_node"), node);
            std::fs::create_dir_all(sys.join("bus/pci/devices")).unwrap();
            std::os::unix::fs::symlink(sys.join("devices").join(at), sys.join("bus/pci/devices").join(addr)).unwrap();
        }
        let gpu = |o: i32, bus: &str| (o, "A card".to_string(), address(&format!("00000000:{bus}:00.0")));
        let gpus = [gpu(0, "03"), gpu(1, "04"), gpu(2, "05"), gpu(3, "81")];
        let asked = RefCell::new(Vec::new());
        let look = |gpus: &[(i32, String, Option<String>)], linked: (i32, i32), measure: bool| {
            let kind = |a: i32, b: i32| (a < 2 && b < 3, (a, b) == linked);
            let rate = |a: i32, b: i32, direct: bool| {
                asked.borrow_mut().push((a, b));
                Some(if direct { 24.96e9 } else { 11e9 })
            };
            let pairs = pairs_in(&root, &sys, gpus, &Asks { kind: &kind, rate: measure.then_some(&rate) });
            (pairs, std::mem::take(&mut *asked.borrow_mut()))
        };
        // (nothing measured where it is not asked for, and nothing kept)
        let (none, n) = look(&gpus, (9, 9), false);
        assert!(none.iter().all(|p| p.gbs.is_none()) && n.is_empty() && !root.join("rates").exists());
        let (pairs, n) = look(&gpus, (9, 9), true);
        assert_eq!(n, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]);
        let of = |a, b| *pairs.iter().find(|p| p.gpus == (a, b)).unwrap();
        assert_eq!(of(0, 1), Pair { gpus: (0, 1), way: Way::Switch, direct: true, gbs: Some(25.0) });
        assert_eq!(of(0, 2), Pair { gpus: (0, 2), way: Way::Root, direct: true, gbs: Some(25.0) });
        assert_eq!(of(2, 3), Pair { gpus: (2, 3), way: Way::Nodes, direct: false, gbs: Some(11.0) });
        assert_eq!(look(&gpus, (9, 9), true), (pairs.clone(), Vec::new()));
        assert_eq!(look(&gpus, (9, 9), false).0, pairs);
        assert_eq!(
            pairs_words(&pairs),
            "GPUs 0-1 directly over a PCIe switch, 25.0 GB/s; GPUs 0-2, 1-2 directly over the computer's PCIe root, 25.0 GB/s; GPUs 0-3, 1-3, 2-3 through the computer's memory across the memory nodes, 11.0 GB/s"
        );
        // (a link of their own is the driver's word, and a kept rate is still this pair's)
        assert_eq!(look(&gpus, (0, 1), true).0[0].way, Way::Link);
        // (another card in a slot: all measured again)
        let mut other = gpus.clone();
        other[3].1 = "Another card".into();
        assert_eq!(look(&other, (9, 9), true).1.len(), 6);
        // (one GPU has no pair, and a tree that says nothing gives no path)
        assert!(look(&gpus[..1], (9, 9), true).0.is_empty());
        assert_eq!(way_in(&root.join("nothing"), "0000:03:00.0", "0000:04:00.0"), Way::Unknown);
        let mut t = Topology { pairs, numa_nodes: 1, ..Topology::default() };
        assert_eq!((t.json()["pairs"][5]["way"].as_str(), t.json()["pairs"][5]["gbs"].as_f64()), (Some("nodes"), Some(11.0)));
        t.pairs.truncate(1);
        assert_eq!(t.words(), "GPUs 0-1 directly over a PCIe switch, 25.0 GB/s");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_drivers_pci_address_is_written_as_the_system_writes_it() {
        assert_eq!(address("00000000:0A:00.0").as_deref(), Some("0000:0a:00.0"));
        assert_eq!(address("0001:81:00.0").as_deref(), Some("0001:81:00.0"));
        for bad in ["", "0000", "0000:01", "0000:01:00", "0000:../:00.0", "xyz:01:00.0", "0000:01:00.0/.."] {
            assert_eq!(address(bad), None, "{bad}");
        }
    }
}
