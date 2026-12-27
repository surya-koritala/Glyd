//! What a machine of a cluster says of itself for the people who run it: its name, its load, its
//! heat, its room. It is shown and never decided on, so a part that is missing or damaged is left
//! out and nothing else is refused for it.
use serde::{Deserialize, Serialize};

/// Bytes in all and free, as plain numbers: what a page reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Room {
    pub total: u64,
    pub free: u64,
}
/// A GPU as its driver tells it now.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GpuFacts {
    pub name: String,
    /// None: the machine's own memory is the GPU's too, or the driver does not say.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<Room>,
    /// Percent of the last moment it worked in.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load: Option<u8>,
    /// Degrees Celsius.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heat: Option<i16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub watts: Option<u32>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkKind {
    Ethernet,
    Wifi,
    Thunderbolt,
    #[default]
    Other,
}
/// A network the machine is on.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct NetworkFacts {
    pub name: String,
    pub address: String,
    pub kind: NetworkKind,
    /// Megabits a second the two ends of the cable or the radio agreed on.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mbps: Option<u32>,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct MachineFacts {
    /// As its owner calls it.
    pub name: String,
    pub release: String,
    pub system: String,
    pub processor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory: Option<Room>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub swap: Option<Room>,
    /// The disk that holds the models; not where on it, which would say who the user is.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk: Option<Room>,
    /// Percent of all its processors.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub load: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heat: Option<i16>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<GpuFacts>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub networks: Vec<NetworkFacts>,
}

const MOST_TEXT: usize = 64;
const MOST_GPUS: usize = 8;
const MOST_NETWORKS: usize = 8;
/// What a page's numbers hold exactly.
const MOST_BYTES: u64 = 1 << 53;

/// Another machine's word, as this one may show it: no longer than a line, and nothing in it
/// that a terminal or a page would act on.
fn shown(text: &str) -> String {
    let plain = |c: &char| {
        !c.is_control()
            && !matches!(*c, '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}')
    };
    let text: String = text.trim().chars().filter(plain).take(MOST_TEXT).collect();
    // (64 characters may be 256 bytes)
    let end = (0..=MOST_TEXT.min(text.len())).rev();
    let end = end.into_iter().find(|&n| text.is_char_boundary(n));
    text[..end.unwrap_or(0)].trim_end().into()
}
fn room(room: Option<Room>) -> Option<Room> {
    room.filter(|r| r.total > 0 && r.free <= r.total && r.total <= MOST_BYTES)
}
fn percent(load: Option<u8>) -> Option<u8> {
    load.filter(|l| *l <= 100)
}
fn degrees(heat: Option<i16>) -> Option<i16> {
    heat.filter(|h| (-50..=150).contains(h))
}
fn watts(watts: Option<u32>) -> Option<u32> {
    watts.filter(|w| *w <= 20_000)
}

impl MachineFacts {
    /// The most bytes of these facts in a record (`bounded` keeps them below it).
    pub const MOST: usize = 4 * 1024;

    /// What of another machine's word can be shown here: None where it is none at all.
    pub fn read(said: serde_json::Value) -> Option<Self> {
        Some(serde_json::from_value::<Self>(said).ok()?.bounded())
    }
    /// The same facts with every text cut to a line, every list to its length, and each number
    /// that cannot be left out.
    pub fn bounded(mut self) -> Self {
        for text in [
            &mut self.name,
            &mut self.release,
            &mut self.system,
            &mut self.processor,
        ] {
            *text = shown(text);
        }
        self.memory = room(self.memory);
        self.swap = room(self.swap);
        self.disk = room(self.disk);
        self.load = percent(self.load);
        self.heat = degrees(self.heat);
        self.gpus.truncate(MOST_GPUS);
        for gpu in &mut self.gpus {
            gpu.name = shown(&gpu.name);
            gpu.memory = room(gpu.memory);
            gpu.load = percent(gpu.load);
            gpu.heat = degrees(gpu.heat);
            gpu.watts = watts(gpu.watts);
        }
        self.networks.truncate(MOST_NETWORKS);
        for network in &mut self.networks {
            network.name = shown(&network.name);
            network.address = shown(&network.address);
        }
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn room_of(total: u64, free: u64) -> Option<Room> {
        Some(Room { total, free })
    }
    /// The largest facts there can be: every list full, every text of 64 bytes, every number at
    /// its widest.
    fn largest() -> MachineFacts {
        let text = || "\"".repeat(200);
        let room = room_of(MOST_BYTES, MOST_BYTES);
        MachineFacts {
            name: text(),
            release: text(),
            system: text(),
            processor: text(),
            memory: room,
            swap: room,
            disk: room,
            load: Some(100),
            heat: Some(-50),
            gpus: vec![
                GpuFacts {
                    name: text(),
                    memory: room,
                    load: Some(100),
                    heat: Some(-50),
                    watts: Some(20_000),
                };
                40
            ],
            networks: vec![
                NetworkFacts {
                    name: text(),
                    address: text(),
                    kind: NetworkKind::Thunderbolt,
                    mbps: Some(u32::MAX),
                };
                40
            ],
        }
    }

    /// A machine cannot say more than its share of a record, whatever its names are made of.
    #[test]
    fn the_largest_facts_are_bounded() {
        let facts = largest().bounded();
        assert_eq!((facts.gpus.len(), facts.networks.len()), (8, 8));
        let bytes = serde_json::to_vec(&facts).unwrap();
        assert!(bytes.len() <= 2 * MachineFacts::MOST, "{}", bytes.len());
        // (a name of quotes alone is written at twice its length; one of letters is within the
        // most, and the sender leaves out what is not: `Heartbeat`)
        let plain = String::from_utf8(bytes).unwrap().replace("\\\"", "a");
        assert!(plain.len() <= MachineFacts::MOST, "{}", plain.len());
        assert_eq!(facts.clone().bounded(), facts);
    }
    #[test]
    fn another_machines_word_cannot_act_on_a_screen() {
        let said = serde_json::json!({
            "name": " den\u{1b}[2J\n\u{202e}atlas\u{200b} ", "load": 101, "heat": 900,
            "memory": {"total": 5, "free": 6}, "disk": {"total": 0, "free": 0},
            "swap": {"total": u64::MAX, "free": 0},
            "gpus": [{"name": "é".repeat(80), "load": 7, "watts": 40000}],
        });
        let facts = MachineFacts::read(said).unwrap();
        assert_eq!(facts.name, "den[2Jatlas");
        assert_eq!(
            (facts.load, facts.heat, facts.memory, facts.disk, facts.swap),
            (None, None, None, None, None)
        );
        assert_eq!(facts.gpus[0].name, "é".repeat(32));
        assert_eq!((facts.gpus[0].load, facts.gpus[0].watts), (Some(7), None));
        for not in [
            serde_json::json!("den"),
            serde_json::json!({"name": 5}),
            serde_json::json!({"password": "x"}),
            serde_json::json!({"gpus": [{"name": "a", "load": 300}]}),
        ] {
            assert_eq!(MachineFacts::read(not.clone()), None, "{not}");
        }
        assert_eq!(
            MachineFacts::read(serde_json::json!({})),
            Some(MachineFacts::default())
        );
    }
}
