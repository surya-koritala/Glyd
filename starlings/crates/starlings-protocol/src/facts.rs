//! What a machine of a cluster says of itself for the people who run it: its name, its load, its
//! heat, its room. It is shown and never decided on, so a part that is missing or damaged is left
//! out and nothing else is refused for it: a machine of a later release says more, or says it
//! otherwise, and its name and its release are still told.
use serde::{Deserialize, Deserializer, Serialize, de::DeserializeOwned};
use serde_json::Value;

/// A part of a machine's word, or what stands for none where this release does not read it.
fn part<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(said: D) -> Result<T, D::Error> {
    let said = Value::deserialize(said)?;
    Ok(serde_json::from_value(said).unwrap_or_default())
}
/// Those of a list that are records of their kind.
fn parts<'de, D: Deserializer<'de>, T: DeserializeOwned>(said: D) -> Result<Vec<T>, D::Error> {
    let said: Vec<Value> = part(said)?;
    let records = said.into_iter().filter(Value::is_object);
    Ok(records
        .filter_map(|record| serde_json::from_value(record).ok())
        .collect())
}

/// Bytes in all and free, as plain numbers: what a page reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Room {
    pub total: u64,
    pub free: u64,
}
/// A GPU as its driver tells it now.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuFacts {
    #[serde(deserialize_with = "part")]
    pub name: String,
    /// None: the machine's own memory is the GPU's too, or the driver does not say.
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub memory: Option<Room>,
    /// Percent of the last moment it worked in.
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub load: Option<u8>,
    /// Degrees Celsius.
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub heat: Option<i16>,
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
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
#[serde(default)]
pub struct NetworkFacts {
    #[serde(deserialize_with = "part")]
    pub name: String,
    /// Not in what a client is shown.
    #[serde(deserialize_with = "part", skip_serializing_if = "String::is_empty")]
    pub address: String,
    #[serde(deserialize_with = "part")]
    pub kind: NetworkKind,
    /// Megabits a second the two ends of the cable or the radio agreed on.
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub mbps: Option<u32>,
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MachineFacts {
    /// As its owner calls it.
    #[serde(deserialize_with = "part")]
    pub name: String,
    #[serde(deserialize_with = "part")]
    pub release: String,
    #[serde(deserialize_with = "part")]
    pub system: String,
    #[serde(deserialize_with = "part")]
    pub processor: String,
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub memory: Option<Room>,
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub swap: Option<Room>,
    /// The disk that holds the models; not where on it, which would say who the user is.
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub disk: Option<Room>,
    /// Percent of all its processors.
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub load: Option<u8>,
    #[serde(deserialize_with = "part", skip_serializing_if = "Option::is_none")]
    pub heat: Option<i16>,
    #[serde(deserialize_with = "parts", skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<GpuFacts>,
    #[serde(deserialize_with = "parts", skip_serializing_if = "Vec::is_empty")]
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
    pub fn read(said: Value) -> Option<Self> {
        let said = said.is_object().then_some(said)?;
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
            serde_json::json!(["den", "0.1.0"]),
            serde_json::json!(null),
        ] {
            assert_eq!(MachineFacts::read(not.clone()), None, "{not}");
        }
        for nothing in [
            serde_json::json!({}),
            serde_json::json!({"name": 5}),
            serde_json::json!({"password": "x"}),
            serde_json::json!({"later_release": true}),
        ] {
            let facts = MachineFacts::read(nothing.clone());
            assert_eq!(facts, Some(MachineFacts::default()), "{nothing}");
        }
    }
    /// A machine of a later release says more, and some of it in another form: what this release
    /// does not read is left out, part by part, and is not in what it shows.
    #[test]
    fn a_later_releases_word_keeps_its_name_and_release() {
        let said = serde_json::json!({
            "name": "den", "release": "9.0.0", "fans": [1200], "processor": ["a", "b"],
            "memory": {"total": 8, "free": 4, "kind": "new"}, "disk": {"total": 8},
            "load": "12", "heat": {"inside": 50},
            "gpus": [
                {"name": "one", "load": 300, "heat": 41, "slots": 2, "memory": 5},
                "two",
                {"name": 3, "watts": 23},
            ],
            "networks": [{"name": "en0", "address": "10.0.0.1", "kind": "new", "mbps": 1000}],
        });
        let gpu = |name: &str, heat, watts| GpuFacts {
            name: name.into(),
            heat,
            watts,
            ..GpuFacts::default()
        };
        let read = MachineFacts {
            name: "den".into(),
            release: "9.0.0".into(),
            memory: room_of(8, 4),
            gpus: vec![gpu("one", Some(41), None), gpu("", None, Some(23))],
            networks: vec![NetworkFacts {
                name: "en0".into(),
                address: "10.0.0.1".into(),
                kind: NetworkKind::Other,
                mbps: Some(1000),
            }],
            ..MachineFacts::default()
        };
        assert_eq!(MachineFacts::read(said).as_ref(), Some(&read));
        // (what is shown is read again by the machine that asked for it, and by this rule too)
        let shown = serde_json::to_value(&read).unwrap();
        for unknown in ["fans", "slots", "new"] {
            assert!(!shown.to_string().contains(unknown), "{shown}");
        }
        assert_eq!(serde_json::from_value::<MachineFacts>(shown).unwrap(), read);
    }
}
