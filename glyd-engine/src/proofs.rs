//! A secret that two programs have in common, proved by each to the other and sent by neither: an HMAC (RFC 2104, SHA-256) under a key made of the secret for one use alone,
//! over what it is of, the address dialled, a number that each side made for this once, and the message. Two `glyd serve` of one account greet each other by it
//! (src/server/apart.rs), and a request for shared weights is proved by it, and so is its answer (src/weights_key.rs).

/// What every proof between two sides is over.
#[derive(Clone)]
pub(crate) struct Proofs {
    of: &'static str,
    key: [u8; 32],
    over: Vec<u8>,
}

impl Proofs {
    /// `of`: the use, which no other use's proof is good for. `at`: the address dialled, as both sides write it. `first`, `second`: the two sides' numbers, the second one always of
    /// one length.
    pub(crate) fn new(of: &'static str, key: [u8; 32], at: &str, first: &[u8], second: &[u8]) -> Proofs {
        Proofs { of, key, over: [at.as_bytes(), &[0], first, second].concat() }
    }

    /// The proof of the side or the message `what`, over `bytes` too.
    pub(crate) fn mac(&self, what: &str, bytes: &[u8]) -> [u8; 32] {
        crate::service::hmac_sha256(&self.key, &[format!("{} {what}\0", self.of).as_bytes(), &self.over, bytes].concat())
    }
}

/// Compared whole, however early they part.
pub(crate) fn same_mac(a: &[u8; 32], b: &[u8; 32]) -> bool {
    a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0
}

/// A number for one use: 32 hex digits.
pub(crate) fn nonce() -> [u8; 32] {
    crate::service::random_hex(16).into_bytes().try_into().expect("32 hex digits")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A proof is the same bytes in every version: two versions of a program greet each other by it.
    #[test]
    fn a_proof_stays_what_it_was() {
        let p = Proofs::new("glyd-handover", [7; 32], "127.0.0.1\08100", &[1; 32], &[2; 32]);
        assert_eq!(crate::service::hex(&p.mac("prompts", &[])), "a3e0aeef8938435c89a2cd873e016f5e1f854f7e0fb4b6100d1549ff838701f4");
        let same = |q: &Proofs| same_mac(&p.mac("prompts", b"x"), &q.mac("prompts", b"x"));
        assert!(same(&p.clone()) && !same_mac(&p.mac("prompts", b"x"), &p.mac("answers", b"x")) && !same_mac(&p.mac("prompts", b"x"), &p.mac("prompts", b"y")));
        for (of, key, at, second) in [
            ("glyd-weights", 7, "127.0.0.1\08100", 2),
            ("glyd-handover", 8, "127.0.0.1\08100", 2),
            ("glyd-handover", 7, "127.0.0.1\08101", 2),
            ("glyd-handover", 7, "127.0.0.1\08100", 3),
        ] {
            assert!(!same(&Proofs::new(of, [key; 32], at, &[1; 32], &[second; 32])));
        }
        assert_ne!(nonce(), nonce());
    }
}
