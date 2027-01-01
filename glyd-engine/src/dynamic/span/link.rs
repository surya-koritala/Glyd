//! The channel between two machines of a group (`super`): TLS 1.3 on a TCP connection, each side showing a key that only who holds the group's secret file can make,
//! and frames of one kind of message each (`msg`).
//!
//! Both keys are Ed25519 keys made of the secret, one for the side that leads and one for the side that joins, and are shown as they are (RFC 7250, no certificate and
//! no authority): a side that shows another key, or none, is not talked to. Nothing of a message is sent before both keys are proven.

use super::msg;
use crate::ffi::{err, Error, Result};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::time::Duration;

/// What a frame begins with, and the version of the messages in it: a change of any of them is another version, which the other side refuses.
const MAGIC: [u8; 4] = *b"GLGR";
pub(super) const VERSION: u16 = 1;
/// The magic, the version, the kind, a zero, the body's bytes.
const HEAD: usize = 12;

/// The bytes a secret file has at most, and the characters of its secret at the least.
const FILE: u64 = 4096;
const SECRET: usize = 32;

/// How a secret file is made, for a refusal.
pub(super) const MAKE_SECRET: &str = "Make one with: (umask 077; openssl rand -hex 32 > group.secret), and give every machine of the group the same file";

/// The most bytes of a message of `kind`; None: no message has that kind.
fn most(kind: u8) -> Option<usize> {
    match kind {
        msg::STEP => Some(msg::MOST_STEP),
        msg::LOAD => Some(msg::MOST_LOAD),
        msg::BEAT => Some(0),
        msg::HELLO | msg::WELCOME | msg::REFUSED | msg::ANSWER | msg::END => Some(msg::MOST),
        _ => None,
    }
}

/// A message as a frame.
fn put(w: &mut dyn Write, kind: u8, body: &[u8]) -> Result<()> {
    if most(kind).is_none_or(|m| body.len() > m) {
        return err(format!("a message of kind {kind} and {} bytes is more than the group's machines send each other", body.len()));
    }
    let mut f = Vec::with_capacity(HEAD + body.len());
    f.extend(MAGIC);
    f.extend(VERSION.to_le_bytes());
    f.extend([kind, 0]);
    f.extend((body.len() as u32).to_le_bytes());
    f.extend(body);
    w.write_all(&f).and_then(|_| w.flush()).map_err(|e| Error(format!("writing to it: {e}")))
}

/// The next frame's kind and body: its length held to its kind's most before memory is taken for it.
fn take(r: &mut dyn Read) -> Result<(u8, Vec<u8>)> {
    let read = |e: std::io::Error| match e.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => Error("it is silent".into()),
        std::io::ErrorKind::UnexpectedEof => Error("it closed the connection".into()),
        _ => Error(format!("reading from it: {e}")),
    };
    let mut h = [0; HEAD];
    r.read_exact(&mut h).map_err(read)?;
    if h[..4] != MAGIC {
        return err("it does not speak the group's protocol");
    }
    let version = u16::from_le_bytes([h[4], h[5]]);
    if version != VERSION {
        return err(format!("it speaks version {version} of the group's protocol, and this engine version {VERSION}: run the same glyd on every machine"));
    }
    let (kind, n) = (h[6], u32::from_le_bytes([h[8], h[9], h[10], h[11]]) as usize);
    match most(kind) {
        Some(m) if h[7] == 0 && n <= m => {}
        _ => return err(format!("it sent a message of kind {kind} and {n} bytes, which the group's protocol does not have")),
    }
    let mut body = vec![0; n];
    r.read_exact(&mut body).map_err(read)?;
    Ok((kind, body))
}

trait Both: Read + Write + Send {}
impl<T: Read + Write + Send> Both for T {}

/// A connection to another machine of the group, both keys proven.
pub(in crate::dynamic) struct Conn {
    io: Box<dyn Both>,
    sock: TcpStream,
}

impl Conn {
    pub fn send(&mut self, kind: u8, body: &[u8]) -> Result<()> {
        put(&mut *self.io, kind, body)
    }

    pub fn recv(&mut self) -> Result<(u8, Vec<u8>)> {
        take(&mut *self.io)
    }

    /// How long a read waits for bytes (None: until they come), and a write for the other side to take them.
    pub fn waits(&self, read: Option<Duration>, write: Option<Duration>) -> Result<()> {
        self.sock.set_read_timeout(read).and_then(|_| self.sock.set_write_timeout(write)).map_err(|e| Error(format!("a connection of the group: {e}")))
    }

    /// The socket, for another thread to close the connection by.
    pub fn sock(&self) -> Result<TcpStream> {
        crate::os::another(&self.sock).map_err(|e| Error(format!("a connection of the group: {e}")))
    }
}

/// Which side of a connection a key is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Side {
    Leads,
    Joins,
}

/// The group's secret, from which each side's key is made. Its words are never shown.
#[derive(Clone)]
pub struct Secret(Vec<u8>);

impl Secret {
    /// The secret in the file at `path`; Err: why it is not taken, in words.
    pub fn read(path: &Path) -> std::result::Result<Secret, String> {
        let shown = path.display();
        let f = std::fs::File::open(path).map_err(|e| format!("{shown}: {e}"))?;
        let meta = f.metadata().map_err(|e| format!("{shown}: {e}"))?;
        if !meta.is_file() || meta.len() > FILE {
            return Err(format!("{shown} is not a file of at most {FILE} bytes"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if meta.permissions().mode() & 0o077 != 0 {
                return Err(format!("{shown} can be read or written by other accounts of this computer (chmod 600 {shown})"));
            }
        }
        let mut b = Vec::new();
        f.take(FILE).read_to_end(&mut b).map_err(|e| format!("{shown}: {e}"))?;
        Secret::of(&b).ok_or_else(|| format!("{shown} holds fewer than {SECRET} characters"))
    }

    fn of(b: &[u8]) -> Option<Secret> {
        let b = b.trim_ascii();
        (b.len() >= SECRET).then(|| Secret(b.to_vec()))
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod tls {
    use super::*;
    use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
    use rustls::crypto::{verify_tls13_signature_with_raw_key, CryptoProvider};
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName, SubjectPublicKeyInfoDer, UnixTime};
    use rustls::server::danger::{ClientCertVerified, ClientCertVerifier};
    use rustls::sign::CertifiedKey;
    use rustls::{DigitallySignedStruct, DistinguishedName, SignatureScheme};
    use std::sync::Arc;

    /// `side`'s key: the seed is the secret's HMAC-SHA256 of the side's name, in the PKCS #8 form of an Ed25519 key.
    fn key(p: &CryptoProvider, s: &Secret, side: Side) -> std::result::Result<Arc<CertifiedKey>, rustls::Error> {
        use hmac::{Hmac, KeyInit, Mac};
        let mut h = <Hmac<sha2::Sha256> as KeyInit>::new_from_slice(&s.0).map_err(|e| rustls::Error::General(e.to_string()))?;
        h.update(match side {
            Side::Leads => b"glyd group, version 1: the machine that leads",
            Side::Joins => b"glyd group, version 1: a machine that joins",
        });
        let mut der = vec![0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20];
        der.extend(h.finalize().into_bytes());
        let k = p.key_provider.load_private_key(PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(der)))?;
        let public = k.public_key().ok_or_else(|| rustls::Error::General("no public key".into()))?.to_vec();
        Ok(Arc::new(CertifiedKey::new(vec![CertificateDer::from(public)], k)))
    }

    /// The one key the other side may show.
    #[derive(Debug)]
    struct Only {
        key: Vec<u8>,
        p: Arc<CryptoProvider>,
    }

    impl Only {
        fn new(p: &Arc<CryptoProvider>, s: &Secret, side: Side) -> std::result::Result<Arc<Only>, rustls::Error> {
            let k = key(p, s, side)?;
            Ok(Arc::new(Only { key: k.end_entity_cert()?.to_vec(), p: p.clone() }))
        }
        fn is(&self, shown: &CertificateDer<'_>) -> std::result::Result<(), rustls::Error> {
            if shown.as_ref() == self.key.as_slice() {
                Ok(())
            } else {
                Err(rustls::Error::InvalidCertificate(rustls::CertificateError::ApplicationVerificationFailure))
            }
        }
        fn signed(&self, m: &[u8], c: &CertificateDer<'_>, d: &DigitallySignedStruct) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
            verify_tls13_signature_with_raw_key(m, &SubjectPublicKeyInfoDer::from(c.as_ref()), d, &self.p.signature_verification_algorithms)
        }
        fn old() -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
            Err(rustls::Error::General("TLS 1.3 alone".into()))
        }
    }

    impl ServerCertVerifier for Only {
        fn verify_server_cert(
            &self,
            shown: &CertificateDer<'_>,
            _: &[CertificateDer<'_>],
            _: &ServerName<'_>,
            _: &[u8],
            _: UnixTime,
        ) -> std::result::Result<ServerCertVerified, rustls::Error> {
            self.is(shown).map(|_| ServerCertVerified::assertion())
        }
        fn verify_tls12_signature(
            &self,
            _: &[u8],
            _: &CertificateDer<'_>,
            _: &DigitallySignedStruct,
        ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
            Only::old()
        }
        fn verify_tls13_signature(
            &self,
            m: &[u8],
            c: &CertificateDer<'_>,
            d: &DigitallySignedStruct,
        ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
            self.signed(m, c, d)
        }
        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            vec![SignatureScheme::ED25519]
        }
        fn requires_raw_public_keys(&self) -> bool {
            true
        }
    }

    impl ClientCertVerifier for Only {
        fn root_hint_subjects(&self) -> &[DistinguishedName] {
            &[]
        }
        fn verify_client_cert(
            &self,
            shown: &CertificateDer<'_>,
            _: &[CertificateDer<'_>],
            _: UnixTime,
        ) -> std::result::Result<ClientCertVerified, rustls::Error> {
            self.is(shown).map(|_| ClientCertVerified::assertion())
        }
        fn verify_tls12_signature(
            &self,
            _: &[u8],
            _: &CertificateDer<'_>,
            _: &DigitallySignedStruct,
        ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
            Only::old()
        }
        fn verify_tls13_signature(
            &self,
            m: &[u8],
            c: &CertificateDer<'_>,
            d: &DigitallySignedStruct,
        ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
            self.signed(m, c, d)
        }
        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            vec![SignatureScheme::ED25519]
        }
        fn requires_raw_public_keys(&self) -> bool {
            true
        }
    }

    fn leads(s: &Secret) -> std::result::Result<rustls::ServerConnection, rustls::Error> {
        let p = crate::server::tls::provider();
        let mut c = rustls::ServerConfig::builder_with_provider(p.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .with_client_cert_verifier(Only::new(&p, s, Side::Joins)?)
            .with_cert_resolver(Arc::new(rustls::server::AlwaysResolvesServerRawPublicKeys::new(key(&p, s, Side::Leads)?)));
        c.send_tls13_tickets = 0;
        rustls::ServerConnection::new(Arc::new(c))
    }

    fn joins(s: &Secret) -> std::result::Result<rustls::ClientConnection, rustls::Error> {
        let p = crate::server::tls::provider();
        let mut c = rustls::ClientConfig::builder_with_provider(p.clone())
            .with_protocol_versions(&[&rustls::version::TLS13])?
            .dangerous()
            .with_custom_certificate_verifier(Only::new(&p, s, Side::Leads)?)
            .with_client_cert_resolver(Arc::new(rustls::client::AlwaysResolvesClientRawPublicKeys::new(key(&p, s, Side::Joins)?)));
        c.resumption = rustls::client::Resumption::disabled();
        c.enable_sni = false;
        let name = ServerName::try_from("glyd-group").map_err(|e| rustls::Error::General(e.to_string()))?;
        rustls::ClientConnection::new(Arc::new(c), name)
    }

    /// The handshake on `sock` as `side`, each read and write of it bounded by `within`.
    pub fn over(mut sock: TcpStream, s: &Secret, side: Side, within: Duration) -> std::result::Result<Conn, NoConn> {
        let io = |e: std::io::Error| match e.get_ref().is_some_and(|x| x.is::<rustls::Error>()) {
            true => NoConn::Stranger,
            false => NoConn::Gone(e.to_string()),
        };
        let made = |e: rustls::Error| NoConn::Gone(e.to_string());
        sock.set_nonblocking(false)
            .and_then(|_| sock.set_nodelay(true))
            .and_then(|_| sock.set_read_timeout(Some(within)))
            .and_then(|_| sock.set_write_timeout(Some(within)))
            .map_err(io)?;
        let other = crate::os::another(&sock).map_err(io)?;
        let both: Box<dyn Both> = match side {
            Side::Leads => {
                let mut c = leads(s).map_err(made)?;
                while c.is_handshaking() {
                    c.complete_io(&mut sock).map_err(io)?;
                }
                Box::new(rustls::StreamOwned::new(c, sock))
            }
            Side::Joins => {
                let mut c = joins(s).map_err(made)?;
                while c.is_handshaking() {
                    c.complete_io(&mut sock).map_err(io)?;
                }
                Box::new(rustls::StreamOwned::new(c, sock))
            }
        };
        Ok(Conn { io: both, sock: other })
    }
}

/// Why a connection was not made.
#[derive(Debug)]
pub(super) enum NoConn {
    /// The other side's key is not the group's.
    Stranger,
    /// The network's word.
    Gone(String),
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) use tls::over;

#[cfg(target_arch = "wasm32")]
pub(super) fn over(_: TcpStream, _: &Secret, _: Side, _: Duration) -> std::result::Result<Conn, NoConn> {
    Err(NoConn::Gone("no connections in this build".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_read_as_it_was_written_and_a_damaged_one_is_refused() {
        let mut b = Vec::new();
        put(&mut b, msg::ANSWER, b"words").unwrap();
        assert_eq!(take(&mut &b[..]).unwrap(), (msg::ANSWER, b"words".to_vec()));
        assert!((0..b.len()).all(|n| take(&mut &b[..n]).is_err()));
        let with = |at: usize, v: u8| {
            let mut b = b.clone();
            b[at] = v;
            take(&mut &b[..]).unwrap_err().msg
        };
        assert!(with(0, b'x').contains("does not speak"));
        assert!(with(4, 9).contains("version 9") && with(4, 9).contains("the same glyd"));
        assert!(with(6, 99).contains("kind 99") && with(7, 1).contains("does not have"));
        // (a length past the kind's most is refused by its number, with none of its bytes there)
        assert!(with(11, 0xff).contains("does not have"));
        assert!(put(&mut Vec::new(), msg::HELLO, &vec![0; msg::MOST + 1]).is_err() && put(&mut Vec::new(), 99, &[]).is_err());
    }

    /// The secret file's rules: long enough, no other account's to read, its words in no refusal.
    #[test]
    fn a_secret_file_is_held_to_its_rules() {
        let dir = std::env::temp_dir().join(format!("glyd-group-secret-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("secret");
        let write = |t: &str, mode: u32| {
            std::fs::write(&p, t).unwrap();
            #[cfg(unix)]
            std::fs::set_permissions(&p, std::os::unix::fs::PermissionsExt::from_mode(mode)).unwrap();
            let _ = mode;
        };
        write(&format!("{}\n", "ab".repeat(32)), 0o600);
        assert_eq!(Secret::read(&p).ok().map(|s| s.0.len()), Some(64));
        write("hunter2hunter2\n", 0o600);
        let why = Secret::read(&p).err().unwrap();
        assert!(why.contains("fewer than 32") && !why.contains("hunter2"), "{why}");
        #[cfg(unix)]
        {
            write(&"ab".repeat(32), 0o644);
            assert!(Secret::read(&p).err().unwrap().contains("chmod 600"));
        }
        assert!(Secret::read(&dir).is_err() && Secret::read(&dir.join("none")).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
