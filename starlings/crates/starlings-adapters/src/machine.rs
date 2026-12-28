//! What a machine says of itself for the people who run its cluster (`MachineFacts`), gathered
//! from the system, the GPU's driver and the network's names. Each part is asked for at its own
//! pace and within its own time: one that hangs or fails is left out and nothing waits for it.
use crate::resources::HostSnapshot;
use starlings_protocol::{GpuFacts, MachineFacts, NetworkFacts, NetworkKind, Room};
use std::{
    collections::BTreeMap,
    io::Read,
    net::IpAddr,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};
use sysinfo::{Components, DiskRefreshKind, Disks, System};

/// What the system's programs may take, and the most of their output that is read.
const PROGRAM_TIME: Duration = Duration::from_secs(5);
const MOST_OUTPUT: u64 = 64 * 1024;

/// A part of the facts and when to ask for it again.
struct Part<T> {
    known: T,
    due: Option<Instant>,
}
impl<T: Default + PartialEq + Clone> Part<T> {
    fn new() -> Self {
        Self {
            known: T::default(),
            due: None,
        }
    }
    /// Asked for again after `pace`, or after a minute where there was nothing to know: a machine
    /// without the driver is not asked for its GPUs all day.
    fn get(&mut self, now: Instant, pace: Duration, ask: impl FnOnce() -> T) -> T {
        if self.due.is_none_or(|due| now >= due) {
            self.known = ask();
            let empty = self.known == T::default();
            self.due = Some(now + if empty { pace.max(MINUTE) } else { pace });
        }
        self.known.clone()
    }
}
const MINUTE: Duration = Duration::from_secs(60);

#[derive(Clone, Default, PartialEq)]
struct Names {
    machine: String,
    system: String,
    processor: String,
}
/// Asks this machine about itself, and keeps what does not change from one asking to the next.
pub struct Machine {
    release: String,
    /// Where the models are: its disk's room is told, not the path.
    models: PathBuf,
    system: Option<System>,
    names: Part<Names>,
    gpus: Part<Vec<GpuFacts>>,
    disk: Part<Option<Room>>,
    heat: Part<Option<i16>>,
    cables: Part<BTreeMap<String, Cable>>,
}
impl Machine {
    pub fn new(release: &str, models: &Path) -> Self {
        Self {
            release: release.into(),
            models: models.into(),
            system: System::new().ok(),
            names: Part::new(),
            gpus: Part::new(),
            disk: Part::new(),
            heat: Part::new(),
            cables: Part::new(),
        }
    }
    /// The facts now. `addresses`: each network interface with one of its addresses.
    pub fn facts(&mut self, addresses: &[(String, IpAddr)]) -> MachineFacts {
        let now = Instant::now();
        let first = self.names.due.is_none();
        let system = &mut self.system;
        let names = self.names.get(now, MINUTE, || names(system.as_mut()));
        let (mut load, mut swap) = (None, None);
        if let Some(system) = &mut self.system {
            system.refresh_cpu_usage();
            system.refresh_memory();
            // (the first asking has nothing to compare with)
            load = Some(system.global_cpu_usage())
                .filter(|l| !first && l.is_finite() && !system.cpus().is_empty())
                .map(|l| l.round().clamp(0.0, 100.0) as u8);
            swap = Some(Room {
                total: system.total_swap(),
                free: system.free_swap(),
            });
        }
        let gpus = self.gpus.get(now, Duration::from_secs(4), gpus);
        // (a Mac's GPU has no name of its own)
        let gpus = gpus
            .into_iter()
            .map(|gpu| GpuFacts {
                name: if gpu.name.is_empty() {
                    names.processor.clone()
                } else {
                    gpu.name
                },
                ..gpu
            })
            .collect();
        let models = &self.models;
        let cables = self
            .cables
            .get(now, Duration::from_secs(10), || cables(addresses));
        MachineFacts {
            name: names.machine,
            release: self.release.clone(),
            system: names.system,
            processor: names.processor,
            memory: HostSnapshot::collect_memory()
                .report()
                .memory_pools
                .first()
                .map(|pool| Room {
                    total: pool.total_bytes.0,
                    free: pool.available_bytes.0,
                }),
            swap,
            disk: self.disk.get(now, Duration::from_secs(30), || disk(models)),
            load,
            heat: self.heat.get(now, Duration::from_secs(10), heat),
            gpus,
            networks: networks(addresses, &cables),
        }
        .bounded()
    }
}

/// What a program of the system prints, where it ends well within its time.
fn output(program: &str, args: &[&str]) -> Option<String> {
    output_within(program, args, PROGRAM_TIME)
}
fn output_within(program: &str, args: &[&str], time: Duration) -> Option<String> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let (tell, told) = std::sync::mpsc::sync_channel(1);
    let pipe = child.stdout.take()?;
    // (read beside the wait: a program that prints more than its pipe holds would never end)
    let reader = std::thread::Builder::new()
        .name("program-output".into())
        .spawn(move || {
            let mut text = Vec::new();
            let read = pipe.take(MOST_OUTPUT).read_to_end(&mut text);
            let _ = tell.send(read.is_ok().then_some(text));
        });
    let until = Instant::now() + time;
    let text = reader.ok().and_then(|_| told.recv_timeout(time).ok()?);
    let ended = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(5)),
            _ => break false,
        }
    };
    if !ended {
        let _ = child.kill();
        let _ = child.wait();
    }
    String::from_utf8(text?).ok().filter(|_| ended)
}

fn names(system: Option<&mut System>) -> Names {
    // (what its owner called a Mac, not the network's version of it)
    let mac = cfg!(target_os = "macos")
        .then(|| output("/usr/sbin/scutil", &["--get", "ComputerName"]))
        .flatten();
    let processor = system.and_then(|system| {
        system.refresh_cpu_usage();
        Some(system.cpus().first()?.brand().trim().to_owned())
    });
    Names {
        machine: mac
            .map(|name| name.trim().to_owned())
            .filter(|name| !name.is_empty())
            .or_else(|| System::host_name().ok())
            .unwrap_or_default(),
        system: System::long_os_version().unwrap_or_default(),
        processor: processor
            .filter(|p| !p.is_empty())
            .unwrap_or_else(System::cpu_arch),
    }
}
/// The whole disk that holds `models`, or that will: its nearest folder that is there.
fn disk(models: &Path) -> Option<Room> {
    let there = models.ancestors().find_map(|p| p.canonicalize().ok())?;
    let disks =
        Disks::new_with_refreshed_list_specifics(DiskRefreshKind::nothing().with_storage()).ok()?;
    disks
        .iter()
        .filter(|disk| there.starts_with(disk.mount_point()))
        .max_by_key(|disk| disk.mount_point().components().count())
        .map(|disk| Room {
            total: disk.total_space(),
            free: disk.available_space(),
        })
}
/// The hottest of its sensors.
fn heat() -> Option<i16> {
    let sensors = Components::new_with_refreshed_list().ok()?;
    sensors
        .iter()
        .filter_map(|sensor| sensor.temperature())
        .filter(|heat| heat.is_finite() && (-50.0..=150.0).contains(heat))
        .reduce(f32::max)
        .map(|heat| heat.round() as i16)
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
const GPU_FIELDS: &str =
    "--query-gpu=name,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw";
fn gpus() -> Vec<GpuFacts> {
    #[cfg(target_os = "macos")]
    {
        let Ok(gpus) = sysinfo::Gpus::new_with_refreshed_list() else {
            return Vec::new();
        };
        gpus.iter()
            .map(|gpu| GpuFacts {
                name: gpu.model().unwrap_or_default().into(),
                load: gpu
                    .usage()
                    .filter(|l| l.is_finite())
                    .map(|l| l.round().clamp(0.0, 100.0) as u8),
                ..GpuFacts::default()
            })
            .collect()
    }
    #[cfg(not(target_os = "macos"))]
    output("nvidia-smi", &[GPU_FIELDS, "--format=csv,noheader,nounits"])
        .map_or_else(Vec::new, |lines| nvidia(&lines))
}
/// Each GPU of `nvidia-smi`'s answer to `GPU_FIELDS`. What a driver does not know of a card it
/// says in words (`[N/A]`): that number is left out. A line that is not of this kind is skipped.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn nvidia(lines: &str) -> Vec<GpuFacts> {
    let mut found = Vec::new();
    for line in lines.lines() {
        // (the name may hold commas: the numbers are the last fields)
        let fields: Vec<&str> = line.rsplitn(6, ',').map(str::trim).collect();
        let [watts, heat, load, free, total, name] = fields[..] else {
            continue;
        };
        let mib = |v: &str| v.parse::<u64>().ok()?.checked_mul(1 << 20);
        found.push(GpuFacts {
            name: name.into(),
            memory: mib(total)
                .zip(mib(free))
                .map(|(total, free)| Room { total, free }),
            load: load.parse().ok(),
            heat: heat.parse().ok(),
            watts: watts
                .parse::<f64>()
                .ok()
                .filter(|w| (0.0..=20_000.0).contains(w))
                .map(|w| w.round() as u32),
        });
    }
    found
}

/// What an interface is and how fast.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Cable {
    kind: NetworkKind,
    mbps: Option<u32>,
    /// The system has hardware behind it: not a bridge, a tunnel or a container's end.
    real: bool,
}
#[cfg(not(target_os = "macos"))]
fn cables(addresses: &[(String, IpAddr)]) -> BTreeMap<String, Cable> {
    linux_cables(Path::new("/sys/class/net"), addresses)
}
#[cfg(target_os = "macos")]
fn cables(_: &[(String, IpAddr)]) -> BTreeMap<String, Cable> {
    let ports = output("/usr/sbin/networksetup", &["-listallhardwareports"]);
    let mut cables = mac_cables(&ports.unwrap_or_default());
    if let Ok(networks) = sysinfo::Networks::new_with_refreshed_list() {
        for (name, network) in &networks {
            if let Some(cable) = name.to_str().and_then(|name| cables.get_mut(name)) {
                cable.mbps = network
                    .transmit_link_speed()
                    .and_then(|mbps| mbps.try_into().ok())
                    .filter(|mbps| *mbps > 0);
            }
        }
    }
    cables
}
/// The kernel's word of each interface, below `root`.
#[cfg_attr(target_os = "macos", allow(dead_code))]
fn linux_cables(root: &Path, addresses: &[(String, IpAddr)]) -> BTreeMap<String, Cable> {
    let mut cables = BTreeMap::new();
    for (name, _) in addresses {
        // (a name of the kernel's, which has no slash; anything else is no folder of it)
        if name.contains('/') || name.starts_with('.') {
            continue;
        }
        let at = root.join(name);
        let driver = std::fs::read_link(at.join("device/driver")).unwrap_or_default();
        let real = at.join("device").exists();
        let wifi = at.join("wireless").exists() || at.join("phy80211").exists();
        let ethernet =
            real && std::fs::read_to_string(at.join("type")).is_ok_and(|t| t.trim() == "1");
        let kind = if driver
            .file_name()
            .is_some_and(|d| d.to_string_lossy().starts_with("thunderbolt"))
        {
            NetworkKind::Thunderbolt
        } else if wifi {
            NetworkKind::Wifi
        } else if ethernet {
            NetworkKind::Ethernet
        } else {
            NetworkKind::Other
        };
        // (-1, or no answer: no cable in it, or a radio)
        let mbps = std::fs::read_to_string(at.join("speed"))
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .filter(|mbps| *mbps > 0);
        cables.insert(name.clone(), Cable { kind, mbps, real });
    }
    cables
}
/// Each device of a Mac's list of hardware ports.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn mac_cables(ports: &str) -> BTreeMap<String, Cable> {
    let mut cables = BTreeMap::new();
    let mut port = "";
    for line in ports.lines() {
        if let Some(name) = line.strip_prefix("Hardware Port:") {
            port = name.trim();
        } else if let Some(device) = line.strip_prefix("Device:") {
            let kind = if port.contains("Wi-Fi") || port.contains("AirPort") {
                NetworkKind::Wifi
            } else if port.starts_with("Thunderbolt") {
                NetworkKind::Thunderbolt
            } else if port.contains("Ethernet") || port.contains("LAN") {
                NetworkKind::Ethernet
            } else {
                NetworkKind::Other
            };
            let cable = Cable {
                kind,
                mbps: None,
                real: true,
            };
            cables.insert(device.trim().to_owned(), cable);
        }
    }
    cables
}
/// One line for each network this machine can be reached on: hardware first, no loopback, no end
/// of a container's network, and of an interface's addresses the one a person would type.
fn networks(addresses: &[(String, IpAddr)], cables: &BTreeMap<String, Cable>) -> Vec<NetworkFacts> {
    let inside = |name: &str| {
        ["docker", "veth", "br-", "virbr", "cni", "flannel", "cali"]
            .iter()
            .any(|start| name.starts_with(start))
    };
    let rank = |address: &IpAddr| match address {
        IpAddr::V4(a) if !a.is_link_local() => 0,
        IpAddr::V6(a) if !a.is_unicast_link_local() => 1,
        IpAddr::V4(_) => 2,
        IpAddr::V6(_) => 3,
    };
    let mut best: BTreeMap<&str, &IpAddr> = BTreeMap::new();
    for (name, address) in addresses {
        if address.is_loopback() || address.is_unspecified() || inside(name) {
            continue;
        }
        let kept = best.entry(name).or_insert(address);
        if rank(address) < rank(kept) {
            *kept = address;
        }
    }
    let mut lines: Vec<_> = best
        .into_iter()
        .map(|(name, address)| {
            let cable = cables.get(name).copied().unwrap_or_default();
            let line = NetworkFacts {
                name: name.into(),
                address: address.to_string(),
                kind: cable.kind,
                mbps: cable.mbps,
            };
            (!cable.real, rank(address), line)
        })
        .collect();
    lines.sort_by(|a, b| (a.0, a.1, &a.2.name).cmp(&(b.0, b.1, &b.2.name)));
    lines.into_iter().map(|(_, _, line)| line).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drivers_words_become_numbers_or_nothing() {
        let gpus = nvidia(
            "NVIDIA A, B, 16376, 15000, 97, 71, 214.53\n\
             NVIDIA GB10, [N/A], [N/A], 3, 40, [Not Supported]\n\
             \n\
             NVIDIA-SMI has failed\n\
             odd, 99999999999999999999, 1, 300, x, -4\n",
        );
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[0].name, "NVIDIA A, B");
        let memory = gpus[0].memory.unwrap();
        assert_eq!((memory.total, memory.free), (16376 << 20, 15000 << 20));
        assert_eq!(
            (gpus[0].load, gpus[0].heat, gpus[0].watts),
            (Some(97), Some(71), Some(215))
        );
        assert_eq!((gpus[1].memory, gpus[1].load), (None, Some(3)));
        assert_eq!((gpus[1].heat, gpus[1].watts), (Some(40), None));
        let odd = GpuFacts {
            name: "odd".into(),
            ..GpuFacts::default()
        };
        assert_eq!(gpus[2], odd);
    }
    #[test]
    fn a_macs_ports_have_kinds() {
        let cables = mac_cables(
            "\nHardware Port: Ethernet\nDevice: en0\nEthernet Address: 00:00:5e:00:53:01\n\n\
             Hardware Port: Wi-Fi\nDevice: en1\n\nHardware Port: USB 10/100/1000 LAN\nDevice: en7\n\n\
             Hardware Port: Thunderbolt 1\nDevice: en2\n\nHardware Port: Thunderbolt Bridge\n\
             Device: bridge0\n\nVLAN Configurations\n===================\n",
        );
        let kinds: Vec<_> = cables.iter().map(|(n, c)| (n.as_str(), c.kind)).collect();
        assert_eq!(
            kinds,
            [
                ("bridge0", NetworkKind::Thunderbolt),
                ("en0", NetworkKind::Ethernet),
                ("en1", NetworkKind::Wifi),
                ("en2", NetworkKind::Thunderbolt),
                ("en7", NetworkKind::Ethernet),
            ]
        );
    }
    #[cfg(unix)]
    #[test]
    fn the_kernels_folder_says_what_an_interface_is() {
        let root = std::env::temp_dir().join(format!("machine-{}", uuid::Uuid::new_v4()));
        let make = |name: &str, driver: Option<&str>, wifi: bool, speed: &str| {
            let at = root.join(name);
            std::fs::create_dir_all(&at).unwrap();
            std::fs::write(at.join("type"), "1\n").unwrap();
            std::fs::write(at.join("speed"), speed).unwrap();
            if let Some(driver) = driver {
                std::fs::create_dir_all(at.join("device")).unwrap();
                let to = Path::new("/sys/bus/x/drivers").join(driver);
                std::os::unix::fs::symlink(to, at.join("device/driver")).unwrap();
            }
            if wifi {
                std::fs::create_dir_all(at.join("wireless")).unwrap();
            }
        };
        make("eno1", Some("igc"), false, "2500\n");
        make("wlan0", Some("iwlwifi"), true, "");
        make("tb0", Some("thunderbolt-net"), false, "-1\n");
        make("wg0", None, false, "nonsense");
        let address = |name: &str, a: &str| (name.to_owned(), a.parse::<IpAddr>().unwrap());
        let addresses = [
            address("lo", "127.0.0.1"),
            address("wg0", "10.9.0.2"),
            address("eno1", "fe80::1"),
            address("eno1", "192.168.1.5"),
            address("eno1", "2001:db8::5"),
            address("tb0", "169.254.7.1"),
            address("docker0", "172.17.0.1"),
            address("wlan0", "192.168.1.9"),
            address("../../etc", "192.168.1.10"),
        ];
        let cables = linux_cables(&root, &addresses);
        let lines = networks(&addresses, &cables);
        let _ = std::fs::remove_dir_all(&root);
        let said: Vec<_> = lines
            .iter()
            .map(|l| (l.name.as_str(), l.address.as_str(), l.kind, l.mbps))
            .collect();
        assert_eq!(
            said,
            [
                ("eno1", "192.168.1.5", NetworkKind::Ethernet, Some(2500)),
                ("wlan0", "192.168.1.9", NetworkKind::Wifi, None),
                ("tb0", "169.254.7.1", NetworkKind::Thunderbolt, None),
                ("../../etc", "192.168.1.10", NetworkKind::Other, None),
                ("wg0", "10.9.0.2", NetworkKind::Other, None),
            ]
        );
    }
    /// A program that hangs, one that floods and one that is not there cost their time and no
    /// more.
    #[cfg(unix)]
    #[test]
    fn a_program_that_hangs_is_ended() {
        let began = Instant::now();
        let short = Duration::from_millis(200);
        assert_eq!(output_within("/bin/sleep", &["60"], short), None);
        assert_eq!(
            output_within("/bin/sh", &["-c", "while :; do echo aaaa; done"], short),
            None
        );
        assert!(began.elapsed() < Duration::from_secs(5));
        assert_eq!(output("/nowhere/program", &[]), None);
        assert_eq!(output("/bin/sh", &["-c", "echo said; exit 3"]), None);
        assert_eq!(output("/bin/echo", &["said"]).as_deref(), Some("said\n"));
    }
    #[test]
    fn this_machine_says_something() {
        let mut machine = Machine::new("1.2.3", Path::new("/nowhere/models"));
        let facts = machine.facts(&[("en0".into(), "192.168.1.5".parse().unwrap())]);
        assert_eq!(facts.release, "1.2.3");
        assert!(!facts.system.is_empty() && !facts.processor.is_empty());
        assert!(facts.memory.is_some_and(|m| m.total > 0));
        assert_eq!(facts.networks.len(), 1);
        assert_eq!(facts.clone().bounded(), facts);
        let bytes = serde_json::to_vec(&facts).unwrap().len();
        assert!(bytes < MachineFacts::MOST, "{bytes}");
    }
    #[test]
    fn a_part_is_asked_for_at_its_pace_and_rarely_where_there_is_nothing() {
        let (mut part, now) = (Part::<Option<u8>>::new(), Instant::now());
        let pace = Duration::from_secs(4);
        assert_eq!(part.get(now, pace, || Some(1)), Some(1));
        assert_eq!(part.get(now + pace / 2, pace, || Some(2)), Some(1));
        assert_eq!(part.get(now + pace, pace, || None), None);
        assert_eq!(part.get(now + pace * 3, pace, || Some(3)), None);
        assert_eq!(part.get(now + pace + MINUTE, pace, || Some(3)), Some(3));
    }
}
