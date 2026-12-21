//! The machine's links, as the planner of several GPUs and machines needs them (#194): each GPU's PCIe link (its generation and width now, and the
//! most the slot and the card allow), the memory node it hangs off, and the network cards with their rates and whether each carries RDMA. Read from
//! Linux's sysfs, with no library and no driver call, so it is the same reading on a machine whose GPUs this build does not drive; elsewhere there is
//! none. `glyd doctor` shows it, and notes a GPU whose link runs below what it could.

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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Topology {
    pub gpus: Vec<GpuLink>,
    pub nics: Vec<Nic>,
    /// The memory nodes of the machine (1 where the system lists none).
    pub numa_nodes: usize,
}

/// The PCIe generation of a link's rate as sysfs writes it (`16.0 GT/s PCIe`, `8 GT/s`).
pub fn generation(rate: &str) -> Option<u8> {
    let gts: f64 = rate.split_whitespace().next()?.parse().ok()?;
    [(2.5, 1), (5.0, 2), (8.0, 3), (16.0, 4), (32.0, 5), (64.0, 6)].iter().find(|(r, _)| (gts - r).abs() < 0.01).map(|&(_, g)| g)
}

fn text(p: &Path) -> Option<String> {
    std::fs::read_to_string(p).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

fn hex(p: &Path) -> Option<u32> {
    u32::from_str_radix(text(p)?.trim_start_matches("0x"), 16).ok()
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

impl Topology {
    /// Whether the system said anything.
    pub fn is_empty(&self) -> bool {
        self.gpus.is_empty() && self.nics.is_empty()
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
            "numa_nodes": self.numa_nodes,
            "nics": self.nics.iter().map(|n| serde_json::json!({"name": n.name, "mbps": n.mbps, "rdma": n.rdma})).collect::<Vec<_>>(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
