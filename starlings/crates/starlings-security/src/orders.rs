//! What each worker of a cluster is asked to run beside the cluster's plan, and what it says of
//! itself (#200): both go with its heartbeat and the answer to it.
//!
//! Neither text is read here. The program that coordinates writes the one and reads the other, and
//! a worker checks what it is asked before it acts. A worker's orders are a list, whole each time
//! and each known by its digest: said twice, or by another coordinator, the same list changes
//! nothing, and what is not in it any more is over. Until the program that coordinates has said
//! them, a coordinator that has just started says nothing of them, and every worker keeps its own.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use starlings_protocol::{Digest, NodeId, byte_digest};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

/// The orders of one worker.
pub const MOST_ORDERS: usize = 8;
/// The bytes of one: it fits an answer beside a renewed certificate, without a notice.
pub const MOST_ORDER: usize = crate::Notice::MAX_TEXT;
/// The bytes of what a worker says of itself.
pub const MOST_SAID: usize = 4 * 1024;

fn text(text: &str, most: usize) -> Result<()> {
    match (1..=most).contains(&text.len()) && text.bytes().all(|b| b.is_ascii_graphic()) {
        true => Ok(()),
        false => Err(Error::Invalid),
    }
}
/// A worker's half of the exchange.
#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Asks {
    /// The orders it holds, by their digests.
    pub held: Vec<Digest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub said: Option<String>,
}
/// The coordinator's.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Told {
    /// All that this worker is to run.
    pub all: Vec<Digest>,
    /// The first of them that it does not hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub one: Option<String>,
}

/// What a worker said last, and how long ago.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Said {
    pub node: NodeId,
    pub text: String,
    pub age_ms: u64,
}
/// The orders as the coordinator has them.
#[derive(Default)]
pub(crate) struct Orders {
    /// None until they are set.
    given: Option<BTreeMap<NodeId, Vec<(Digest, String)>>>,
    said: BTreeMap<NodeId, (String, Instant)>,
}
impl Orders {
    pub fn set(&mut self, orders: BTreeMap<NodeId, Vec<String>>) -> Result<()> {
        let mut given = BTreeMap::new();
        for (node, texts) in orders {
            if texts.len() > MOST_ORDERS {
                return Err(Error::Capacity);
            }
            let mut list: Vec<(Digest, String)> = Vec::new();
            for one in texts {
                text(&one, MOST_ORDER)?;
                let digest = byte_digest(one.as_bytes());
                if !list.iter().any(|(d, _)| *d == digest) {
                    list.push((digest, one));
                }
            }
            given.insert(node, list);
        }
        self.given = Some(given);
        Ok(())
    }
    /// `asks` came from `node`, which is enrolled: what it is told, with an order's text where
    /// there is `room` for one.
    pub fn answer(
        &mut self,
        node: NodeId,
        asks: &Asks,
        room: bool,
        now: Instant,
    ) -> Result<Option<Told>> {
        if asks.held.len() > MOST_ORDERS {
            return Err(Error::Invalid);
        }
        if let Some(said) = &asks.said {
            text(said, MOST_SAID)?;
            self.said.insert(node, (said.clone(), now));
        }
        let Some(given) = &self.given else {
            return Ok(None);
        };
        let list = given.get(&node).map_or(&[][..], Vec::as_slice);
        let one = list.iter().find(|(d, _)| room && !asks.held.contains(d));
        Ok(Some(Told {
            all: list.iter().map(|(d, _)| d.clone()).collect(),
            one: one.map(|(_, text)| text.clone()),
        }))
    }
    pub fn said(&self, now: Instant) -> Vec<Said> {
        (self.said.iter())
            .map(|(node, (text, at))| Said {
                node: *node,
                text: text.clone(),
                age_ms: now.saturating_duration_since(*at).as_millis() as u64,
            })
            .collect()
    }
    /// What `node` said is over: it is no member any more, or has been away for long.
    pub fn forget(&mut self, now: Instant, after: Duration) {
        self.said
            .retain(|_, (_, at)| now.saturating_duration_since(*at) < after);
    }
}

/// The orders as a worker has them.
#[derive(Default)]
pub(crate) struct Held {
    list: Vec<(Digest, String)>,
    /// All of them, as the coordinator said last; None: it has said nothing of them.
    all: Option<Vec<Digest>>,
    /// They were given out as they are.
    given: Option<Vec<Digest>>,
    pub says: Option<String>,
}
impl Held {
    pub fn says(&mut self, said: Option<String>) -> Result<()> {
        if let Some(said) = &said {
            text(said, MOST_SAID)?;
        }
        self.says = said;
        Ok(())
    }
    pub fn asks(&self) -> Asks {
        Asks {
            held: self.list.iter().map(|(d, _)| d.clone()).collect(),
            said: self.says.clone(),
        }
    }
    /// The answer to `asks`: nothing of it is taken where a part of it cannot be.
    pub fn take(&mut self, told: Told) -> Result<()> {
        if told.all.len() > MOST_ORDERS {
            return Err(Error::Invalid);
        }
        let one = told
            .one
            .map(|one| text(&one, MOST_ORDER).map(|()| (byte_digest(one.as_bytes()), one)))
            .transpose()?;
        if let Some((digest, _)) = &one
            && !told.all.contains(digest)
        {
            return Err(Error::Invalid);
        }
        self.list.retain(|(d, _)| told.all.contains(d));
        if let Some(one) = one
            && !self.list.iter().any(|(d, _)| *d == one.0)
        {
            self.list.push(one);
        }
        self.all = Some(told.all);
        Ok(())
    }
    /// Every order, where they are another list than the one given out before, and all here.
    pub fn news(&mut self) -> Option<Vec<String>> {
        let all = self.all.as_ref()?;
        if self.given.as_ref() == Some(all) {
            return None;
        }
        let texts: Option<Vec<String>> = (all.iter())
            .map(|d| Some(self.list.iter().find(|(held, _)| held == d)?.1.clone()))
            .collect();
        let texts = texts?;
        self.given = Some(all.clone());
        Some(texts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(n: u8) -> NodeId {
        format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap()
    }
    /// The two halves as they talk: a worker that lost its orders asks for all of them again, one
    /// at a time, and has them all before it is given any; a coordinator that has just started
    /// ends nothing; an order that is taken away is over with the next answer.
    #[test]
    fn a_worker_has_its_whole_list_or_keeps_the_one_before() {
        let now = Instant::now();
        let (mut orders, mut held) = (Orders::default(), Held::default());
        let turn = |orders: &mut Orders, held: &mut Held, room| {
            if let Some(told) = orders.answer(node(1), &held.asks(), room, now).unwrap() {
                held.take(told).unwrap();
            }
            held.news()
        };
        let texts = |list: &[&str]| list.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        // (nothing is said yet)
        assert_eq!(turn(&mut orders, &mut held, true), None);
        orders
            .set([(node(1), texts(&["a", "b"])), (node(2), texts(&["c"]))].into())
            .unwrap();
        // (a notice took the room: it hears of them, and has none)
        assert_eq!(turn(&mut orders, &mut held, false), None);
        assert_eq!(turn(&mut orders, &mut held, true), None);
        let both = Some(texts(&["a", "b"]));
        assert_eq!(turn(&mut orders, &mut held, true), both);
        assert_eq!(turn(&mut orders, &mut held, true), None);
        // (another coordinator, before and after its own `up` said the same)
        let mut other = Orders::default();
        assert_eq!(turn(&mut other, &mut held, true), None);
        other.set([(node(1), texts(&["a", "b"]))].into()).unwrap();
        assert_eq!(turn(&mut other, &mut held, true), None);
        // One is over, and another begins: the list is given once the new one is here.
        other.set([(node(1), texts(&["b", "d"]))].into()).unwrap();
        assert_eq!(turn(&mut other, &mut held, false), None);
        assert_eq!(turn(&mut other, &mut held, true), Some(texts(&["b", "d"])));
        other.set(BTreeMap::new()).unwrap();
        assert_eq!(turn(&mut other, &mut held, true), Some(Vec::new()));
        // (a worker's daemon that starts again has none, and asks for them)
        orders.set([(node(1), texts(&["a"]))].into()).unwrap();
        let mut again = Held::default();
        assert_eq!(turn(&mut orders, &mut again, true), Some(texts(&["a"])));
    }
    /// Nothing longer, more, or of other characters than there may be is taken on either side, and
    /// what is refused changes nothing.
    #[test]
    fn orders_and_what_is_said_are_bounded_on_both_sides() {
        let now = Instant::now();
        let (mut orders, mut held) = (Orders::default(), Held::default());
        orders.set([(node(1), vec!["a".into()])].into()).unwrap();
        let long = "x".repeat(MOST_ORDER);
        let many: Vec<String> = (0..=MOST_ORDERS).map(|n| n.to_string()).collect();
        for refused in [
            vec![String::new()],
            vec!["two words".into()],
            vec![long.clone() + "x"],
            many.clone(),
        ] {
            assert!(orders.set([(node(1), refused)].into()).is_err());
        }
        let digests = |texts: &[String]| -> Vec<Digest> {
            texts.iter().map(|t| byte_digest(t.as_bytes())).collect()
        };
        let asks = |held: Vec<Digest>, said: Option<&str>| Asks {
            held,
            said: said.map(str::to_owned),
        };
        for refused in [
            asks(digests(&many), None),
            asks(Vec::new(), Some("two words")),
            asks(Vec::new(), Some(&"x".repeat(MOST_SAID + 1))),
        ] {
            assert_eq!(
                orders.answer(node(1), &refused, true, now),
                Err(Error::Invalid)
            );
        }
        assert!(orders.said(now).is_empty());
        let good = asks(Vec::new(), Some(&"x".repeat(MOST_SAID)));
        let told = orders.answer(node(1), &good, true, now).unwrap().unwrap();
        assert_eq!(told.one.as_deref(), Some("a"));
        held.take(told).unwrap();
        assert_eq!(held.news(), Some(vec!["a".into()]));
        let told = |all: Vec<Digest>, one: Option<&str>| Told {
            all,
            one: one.map(str::to_owned),
        };
        for refused in [
            told(digests(&many), None),
            // (one that is not of the list it is said with)
            told(digests(&["a".into()]), Some("b")),
            told(digests(&["b c".into()]), Some("b c")),
            told(digests(&[long.clone() + "x"]), Some(&(long.clone() + "x"))),
        ] {
            assert_eq!(held.take(refused), Err(Error::Invalid));
            assert_eq!((held.news(), held.asks().held.len()), (None, 1));
        }
        assert!(held.says(Some("two words".into())).is_err());
        // What was said has its age, and is forgotten.
        let later = now + Duration::from_secs(3);
        assert_eq!(orders.said(later)[0].age_ms, 3000);
        orders.forget(later, Duration::from_secs(4));
        assert_eq!(orders.said(later).len(), 1);
        orders.forget(later, Duration::from_secs(3));
        assert!(orders.said(later).is_empty());
    }
}
