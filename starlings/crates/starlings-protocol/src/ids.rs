//! Token IDs as one string of a record: a list of JSON numbers would meet the budget of nodes
//! (`parse_json`) at 16,384 of them, and a prompt can be longer.
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

/// The digits of a token's four, 6 bits each, the lowest first.
const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
/// One more than the largest token a list can hold.
const END: u32 = 1 << 24;

/// A list of token IDs, each below 2^24, written as four digits a token.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokenIds(pub Vec<u32>);

impl TokenIds {
    /// The most tokens a record of the most bytes holds, with a little left for its other fields.
    pub const MOST: usize = (crate::MAX_JSON_BYTES - 8 * 1024) / 4;
}
impl From<Vec<u32>> for TokenIds {
    fn from(ids: Vec<u32>) -> Self {
        Self(ids)
    }
}
impl From<&[u32]> for TokenIds {
    fn from(ids: &[u32]) -> Self {
        Self(ids.to_vec())
    }
}
impl std::ops::Deref for TokenIds {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.0
    }
}
impl Serialize for TokenIds {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut text = String::with_capacity(4 * self.0.len());
        for &id in &self.0 {
            if id >= END {
                return Err(serde::ser::Error::custom("token ID out of range"));
            }
            text.extend((0..4).map(|k| char::from(DIGITS[(id >> (6 * k)) as usize & 63])));
        }
        serializer.serialize_str(&text)
    }
}
impl<'de> Deserialize<'de> for TokenIds {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        if text.len() % 4 != 0 {
            return Err(de::Error::custom("token IDs cut off"));
        }
        let value = |digit: u8| match digit {
            b'A'..=b'Z' => Some(digit - b'A'),
            b'a'..=b'z' => Some(digit - b'a' + 26),
            b'0'..=b'9' => Some(digit - b'0' + 52),
            b'-' => Some(62),
            b'_' => Some(63),
            _ => None,
        };
        text.as_bytes()
            .chunks_exact(4)
            .map(|four| {
                four.iter()
                    .rev()
                    .try_fold(0, |id, &d| Some(id << 6 | u32::from(value(d)?)))
            })
            .collect::<Option<Vec<u32>>>()
            .map(Self)
            .ok_or_else(|| de::Error::custom("not a token ID's digit"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_list_reads_back_and_a_damaged_one_does_not() {
        for ids in [vec![], vec![0], vec![1, 63, 64, 151_935, END - 1]] {
            let text = serde_json::to_string(&TokenIds(ids.clone())).unwrap();
            assert_eq!(text.len(), 2 + 4 * ids.len());
            assert_eq!(*serde_json::from_str::<TokenIds>(&text).unwrap(), ids);
        }
        assert!(serde_json::to_string(&TokenIds(vec![END])).is_err());
        for damaged in [
            "\"AAA\"",
            "\"AAA=\"",
            "\"AA A\"",
            "\"\u{e9}AA\"",
            "[1]",
            "7",
        ] {
            assert!(
                serde_json::from_str::<TokenIds>(damaged).is_err(),
                "{damaged}"
            );
        }
    }
    /// The longest list goes through a record's own reader, where a list of numbers does not.
    #[test]
    fn a_long_list_fits_a_record() {
        let ids = TokenIds((0..TokenIds::MOST as u32).collect());
        let text = serde_json::to_vec(&ids).unwrap();
        let value = crate::parse_json(&text).unwrap();
        assert_eq!(serde_json::from_value::<TokenIds>(value).unwrap(), ids);
        assert!(crate::parse_json(&serde_json::to_vec(&ids[..20_000]).unwrap()).is_err());
    }
}
