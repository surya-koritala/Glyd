//! The store on S3, through the client in `bucket.rs`: an object larger
//! than a part goes up in parts and comes down in ranges, on several
//! connections.

use std::io::{Error, ErrorKind, Result};
use std::sync::Mutex;

pub use crate::bucket::Bucket as S3Backend;
use crate::bucket::{other, xml_text};
use crate::Backend;

/// Objects over this go up as parts of this size, and come down as
/// ranges of it, on several connections (one connection moves about
/// 100 MB/s); S3 takes 5 MB to 5 GB per part and 10,000 parts, so an
/// object of up to 160 GB.
const PART: usize = 16 << 20;
const PART_THREADS: usize = 8;

impl S3Backend {
    /// Multipart upload: `part`-sized pieces on up to `PART_THREADS`
    /// connections, then one completion; aborted if any piece fails,
    /// so no half-uploaded parts stay behind to be billed.
    fn write_parts(&self, key: &str, data: &[u8], part: usize) -> Result<()> {
        let name = self.full_key(key);
        let r = self.request("POST", key, &[("uploads".to_string(), String::new())], &[])?;
        let upload = match (r.status, xml_text(&r.body, "UploadId")) {
            (200, Some(id)) => id,
            (s, _) => return Err(other(format!("S3 create upload {name}: {s} {}", r.code()))),
        };
        let pieces: Vec<&[u8]> = data.chunks(part).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let etags: Vec<Mutex<Option<Result<String>>>> = pieces.iter().map(|_| Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            for _ in 0..PART_THREADS.min(pieces.len()) {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= pieces.len() {
                        break;
                    }
                    let query = [("partNumber".to_string(), (i + 1).to_string()), ("uploadId".to_string(), upload.clone())];
                    let result = self.request("PUT", key, &query, pieces[i]).and_then(|r| match (r.status, r.header("etag")) {
                        (200, Some(etag)) => Ok(etag.to_string()),
                        (s, _) => Err(other(format!("S3 upload part {} of {name}: {s} {}", i + 1, r.code()))),
                    });
                    *etags[i].lock().unwrap() = Some(result);
                });
            }
        });
        let mut xml = String::from("<CompleteMultipartUpload>");
        for (i, slot) in etags.iter().enumerate() {
            match slot.lock().unwrap().take() {
                Some(Ok(etag)) => {
                    xml.push_str(&format!("<Part><PartNumber>{}</PartNumber><ETag>{}</ETag></Part>", i + 1, etag.replace('&', "&amp;").replace('<', "&lt;")))
                }
                Some(Err(e)) => {
                    let _ = self.request("DELETE", key, &[("uploadId".to_string(), upload.clone())], &[]);
                    return Err(e);
                }
                None => unreachable!("every part is attempted"),
            }
        }
        xml.push_str("</CompleteMultipartUpload>");
        let r = self.request("POST", key, &[("uploadId".to_string(), upload.clone())], xml.as_bytes())?;
        // S3 may answer 200 and still fail; the body says.
        if r.status == 200 && xml_text(&r.body, "Error").is_none() && r.code().is_empty() {
            Ok(())
        } else {
            let _ = self.request("DELETE", key, &[("uploadId".to_string(), upload)], &[]);
            Err(other(format!("S3 complete upload {name}: {} {}", r.status, r.code())))
        }
    }
}

impl Backend for S3Backend {
    /// The first `PART` bytes say the object's size; the rest come as
    /// ranges on several connections, each asking for the same version
    /// (its ETag).
    fn read(&self, key: &str) -> Result<Vec<u8>> {
        let r = self.request_with("GET", key, &[], &[], &[("range", format!("bytes=0-{}", PART - 1))])?;
        match r.status {
            200 => return Ok(r.body),
            206 => {}
            404 => return Err(Error::new(ErrorKind::NotFound, format!("S3 GET {}: not found", self.full_key(key)))),
            416 => return Ok(Vec::new()),
            s => return Err(other(format!("S3 GET {}: {s} {}", self.full_key(key), r.code()))),
        }
        let total = r
            .header("content-range")
            .and_then(|v| v.rsplit('/').next())
            .and_then(|t| t.trim().parse::<usize>().ok())
            .ok_or_else(|| other(format!("S3 GET {}: a range without its size", self.full_key(key))))?;
        if r.body.len() >= total {
            return Ok(r.body);
        }
        let etag = r.header("etag").unwrap_or("").to_string();
        let mut out = vec![0u8; total];
        out[..r.body.len()].copy_from_slice(&r.body);
        let first = r.body.len();
        let pieces: Mutex<Vec<(usize, &mut [u8])>> = Mutex::new(out[first..].chunks_mut(PART).enumerate().map(|(i, c)| (first + i * PART, c)).collect());
        let failed: Mutex<Option<Error>> = Mutex::new(None);
        std::thread::scope(|scope| {
            for _ in 0..PART_THREADS {
                scope.spawn(|| loop {
                    let Some((at, piece)) = pieces.lock().unwrap().pop() else { break };
                    let mut extra = vec![("range", format!("bytes={}-{}", at, at + piece.len() - 1))];
                    if !etag.is_empty() {
                        extra.push(("if-match", etag.clone()));
                    }
                    let result = self.request_with("GET", key, &[], &[], &extra).and_then(|r| {
                        if r.status == 206 && r.body.len() == piece.len() {
                            piece.copy_from_slice(&r.body);
                            Ok(())
                        } else {
                            Err(other(format!("S3 GET {} range at {at}: {} {}", self.full_key(key), r.status, r.code())))
                        }
                    });
                    if let Err(e) = result {
                        *failed.lock().unwrap() = Some(e);
                        break;
                    }
                });
            }
        });
        match failed.into_inner().unwrap() {
            Some(e) => Err(e),
            None => Ok(out),
        }
    }
    fn write(&self, key: &str, data: &[u8]) -> Result<()> {
        if data.len() > PART {
            return self.write_parts(key, data, PART);
        }
        let r = self.request("PUT", key, &[], data)?;
        if r.status == 200 {
            Ok(())
        } else {
            Err(other(format!("S3 PUT {}: {} {}", self.full_key(key), r.status, r.code())))
        }
    }
    fn remove(&self, key: &str) -> Result<()> {
        let r = self.request("DELETE", key, &[], &[])?;
        if r.status == 204 || r.status == 404 {
            Ok(())
        } else {
            Err(other(format!("S3 DELETE {}: {} {}", self.full_key(key), r.status, r.code())))
        }
    }
    fn exists(&self, key: &str) -> bool {
        self.len(key).is_some()
    }
    fn len(&self, key: &str) -> Option<u64> {
        let r = self.request("HEAD", key, &[], &[]).ok()?;
        if r.status == 200 {
            r.header("content-length")?.parse().ok()
        } else {
            None
        }
    }
    fn list(&self) -> Result<Vec<(String, u64)>> {
        S3Backend::list(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bucket::*;
    use sha2::{Digest, Sha256};
    use std::time::{Duration, UNIX_EPOCH};

    /// The GET Object example of the SigV4 chapter of the S3 API
    /// reference (bucket examplebucket, us-east-1, 24 May 2013).
    #[test]
    fn sigv4_matches_the_documented_example() {
        let secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
        let canonical = "GET\n/test.txt\n\nhost:examplebucket.s3.amazonaws.com\nrange:bytes=0-9\nx-amz-content-sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\nx-amz-date:20130524T000000Z\n\nhost;range;x-amz-content-sha256;x-amz-date\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let to_sign = format!("AWS4-HMAC-SHA256\n20130524T000000Z\n20130524/us-east-1/s3/aws4_request\n{}", hex(&Sha256::digest(canonical.as_bytes())));
        assert_eq!(
            hex(&sign(&signing_key(secret, "20130524", "us-east-1"), to_sign.as_bytes())),
            "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );
    }

    #[test]
    fn dates_and_encoding() {
        assert_eq!(amz_date(UNIX_EPOCH + Duration::from_secs(1369353600)), ("20130524".to_string(), "20130524T000000Z".to_string()));
        assert_eq!(civil_from_days(days_from_civil(2026, 9, 21)), (2026, 9, 21));
        assert_eq!(uri_encode("a b/c+d~e", true), "a%20b/c%2Bd~e");
        assert_eq!(uri_encode("a/b", false), "a%2Fb");
        assert_eq!(xml_text(b"<r><Key>a&amp;b</Key></r>", "Key").as_deref(), Some("a&b"));
        assert_eq!(json_string(r#"{"AccessKeyId" : "AK", "Token":"t"}"#, "Token").as_deref(), Some("t"));
        assert_eq!(ini_value("[default]\nregion=x\n[profile p]\nregion = eu-west-1\n", "profile p", "region").as_deref(), Some("eu-west-1"));
    }

    /// Round trip against a real bucket when GLYD_S3_TEST=s3://bucket/prefix.
    #[test]
    fn live_round_trip() {
        let Ok(url) = std::env::var("GLYD_S3_TEST") else { return };
        let s3 = S3Backend::new(&url).unwrap();
        let key = format!("s3-test-{}/a b&c.bin", std::process::id());
        let data: Vec<u8> = (0..300_000u32).map(|i| (i * 7919 % 251) as u8).collect();
        assert!(!s3.exists(&key));
        s3.write(&key, &data).unwrap();
        assert_eq!(s3.len(&key), Some(data.len() as u64));
        assert_eq!(s3.read(&key).unwrap(), data);
        assert!(s3.list().unwrap().iter().any(|(k, n)| *k == key && *n == data.len() as u64));
        s3.remove(&key).unwrap();
        assert!(!s3.exists(&key));
        assert_eq!(s3.read(&key).unwrap_err().kind(), ErrorKind::NotFound);
        // Multipart: eight 5 MB parts, on parallel connections, read back
        // as ranges on parallel connections.
        let big: Vec<u8> = (0..40u32 << 20).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        let key = format!("s3-test-{}/parts.bin", std::process::id());
        s3.write_parts(&key, &big, 5 << 20).unwrap();
        assert_eq!(s3.len(&key), Some(big.len() as u64));
        assert_eq!(s3.read(&key).unwrap(), big);
        s3.remove(&key).unwrap();
        // Parts under S3's 5 MB minimum are refused at completion; the
        // upload is then aborted (no parts left behind: see
        // `aws s3api list-multipart-uploads`) and the error surfaces.
        let e = s3.write_parts(&key, &big[..3 << 20], 1 << 20).unwrap_err().to_string();
        assert!(e.contains("EntityTooSmall"), "{e}");
        assert!(!s3.exists(&key));
    }

    const KEY: &str = "AKIATESTKEY000000001";
    const SECRET: &str = "tEsTsEcReT/K7MDENG/bPxRfiCYzzzzEXAMPLEKEY";
    const PROXY_USER: &str = "alice";
    const PROXY_PASSWORD: &str = "s3cr3t-Pw0rd";

    /// Whether a request is signed as S3 checks it: the canonical request rebuilt from what arrived (the method, the path, the query, the headers its
    /// Authorization says were signed, the body's hash), signed with the secret, against the signature it carries.
    fn signed(r: &glyd_net::testing::Asked) -> bool {
        let Some(auth) = r.header("authorization") else { return false };
        let part = |name: &str| auth.split(name).nth(1).map(|x| x.split([',', ' ']).next().unwrap_or("").to_string());
        let (Some(credential), Some(names), Some(signature)) = (part("Credential="), part("SignedHeaders="), part("Signature=")) else { return false };
        let scope: Vec<&str> = credential.split('/').collect();
        if scope.len() != 5 || scope[0] != KEY {
            return false;
        }
        let (path, query) = r.target.split_once('?').unwrap_or((&r.target, ""));
        let payload = r.header("x-amz-content-sha256").unwrap_or("");
        if payload != hex(&Sha256::digest(&r.body)) {
            return false;
        }
        let headers: String = names.split(';').map(|n| format!("{n}:{}\n", r.header(n).unwrap_or(""))).collect();
        let canonical = format!("{}\n{path}\n{query}\n{headers}\n{names}\n{payload}", r.method);
        let to_sign = format!(
            "AWS4-HMAC-SHA256\n{}\n{}/{}/s3/aws4_request\n{}",
            r.header("x-amz-date").unwrap_or(""),
            scope[1],
            scope[2],
            hex(&Sha256::digest(canonical.as_bytes()))
        );
        names.split(';').any(|n| n == "host") && hex(&sign(&signing_key(SECRET, scope[1], scope[2]), to_sign.as_bytes())) == signature
    }

    /// An S3-compatible service in miniature (path-style, one bucket): it takes only requests signed with the test's key (for the host `host`, where one
    /// is given), and keeps objects in memory.
    fn fake_s3(host: Option<&'static str>) -> glyd_net::testing::Server {
        let objects: Mutex<std::collections::BTreeMap<String, Vec<u8>>> = Mutex::new(Default::default());
        glyd_net::testing::server(move |r| {
            let refuse = |code: &str| ("403 Forbidden".to_string(), Vec::new(), format!("<Error><Code>{code}</Code></Error>").into_bytes());
            if host.is_some_and(|h| r.header("host") != Some(h)) || !signed(r) {
                return refuse("SignatureDoesNotMatch");
            }
            let (path, query) = r.target.split_once('?').unwrap_or((&r.target, ""));
            let Some(key) = path.strip_prefix("/bucket/") else { return refuse("AccessDenied") };
            // (a key is kept as its bytes, not as the request's path writes them)
            let key = key.replace("%20", " ");
            let key = key.as_str();
            let mut objects = objects.lock().unwrap();
            match (r.method.as_str(), key) {
                ("GET", "") if query.contains("list-type=2") => {
                    let items: String = objects.iter().map(|(k, v)| format!("<Contents><Key>{k}</Key><Size>{}</Size></Contents>", v.len())).collect();
                    ("200 OK".into(), Vec::new(), format!("<ListBucketResult>{items}<IsTruncated>false</IsTruncated></ListBucketResult>").into_bytes())
                }
                ("PUT", key) => {
                    objects.insert(key.to_string(), r.body.clone());
                    ("200 OK".into(), Vec::new(), Vec::new())
                }
                ("GET" | "HEAD", key) => match objects.get(key) {
                    Some(v) if v.is_empty() || r.method == "HEAD" => ("200 OK".into(), Vec::new(), v.clone()),
                    Some(v) => {
                        let (a, b) = r.header("range").and_then(|x| x.strip_prefix("bytes=")).and_then(|x| x.split_once('-')).unwrap_or(("0", ""));
                        let a: usize = a.parse().unwrap_or(0);
                        let b = b.parse::<usize>().unwrap_or(usize::MAX).min(v.len() - 1);
                        ("206 Partial Content".into(), vec![("Content-Range".to_string(), format!("bytes {a}-{b}/{}", v.len()))], v[a..=b].to_vec())
                    }
                    None => ("404 Not Found".into(), Vec::new(), b"<Error><Code>NoSuchKey</Code></Error>".to_vec()),
                },
                ("DELETE", key) => {
                    objects.remove(key);
                    ("204 No Content".into(), Vec::new(), Vec::new())
                }
                _ => refuse("MethodNotAllowed"),
            }
        })
    }

    /// A store at the custom endpoint `endpoint` with the test's key, asking through `client`; nothing is read from the environment.
    fn store_at(endpoint: &str, secret: &str, client: crate::net::Client) -> S3Backend {
        S3Backend {
            bucket: "bucket".into(),
            prefix: "run".into(),
            region: Mutex::new("eu-central-1".into()),
            endpoint: Some(endpoint.into()),
            client,
            creds: Mutex::new(Some(Credentials { key: KEY.into(), secret: secret.into(), token: None, expires: None })),
        }
    }

    /// The proxies of this crate's own rules (src/net.rs) for a network whose HTTPS_PROXY and HTTP_PROXY are `address` and whose NO_PROXY is `no_proxy`.
    fn router(address: String, no_proxy: &'static str) -> crate::net::Router {
        Box::new(move |url| {
            crate::net::route_with(url, &|k| match k {
                "HTTPS_PROXY" | "HTTP_PROXY" => Some(address.clone()),
                "NO_PROXY" => Some(no_proxy.to_string()),
                _ => None,
            })
        })
    }

    /// The built-in authorities and the test proxy's own.
    fn roots(proxy: &glyd_net::testing::Proxy) -> crate::net::Roots {
        crate::net::Roots::built_in_and(std::slice::from_ref(&proxy.authority))
    }

    fn no_secrets(message: &str) {
        for secret in [SECRET, KEY, PROXY_USER, PROXY_PASSWORD] {
            assert!(!message.contains(secret), "{secret} is in: {message}");
        }
    }

    /// A store behind a proxy that inspects TLS (glyd-net's test proxy, its authority made on the spot, in front of the S3 service in miniature; nothing of
    /// the process's environment is set and no real network is asked). Its signed requests come through the proxy and are accepted: the signature covers the
    /// store's host and path, which the proxy does not change. With the built-in authorities alone the proxy's certificate is refused, in words that say what
    /// to set; a proxy that is given no password says so; a key the service does not take is its refusal. No message holds the secret key, the access key or
    /// the proxy's user and password.
    #[test]
    fn signed_requests_go_through_an_inspecting_proxy_and_no_message_holds_a_secret() {
        const HOST: &str = "s3.store.test";
        let s3 = fake_s3(Some(HOST));
        let proxy = glyd_net::testing::proxy(s3.port, &[HOST], Some((PROXY_USER, PROXY_PASSWORD)));
        let endpoint = format!("https://{HOST}");
        let through = |roots: &crate::net::Roots, address: String| crate::net::Client::with(roots, router(address, ""), settings);

        // the built-in authorities alone
        let untrusted = store_at(&endpoint, SECRET, through(&crate::net::Roots::built_in_and(&[]), proxy.address()));
        let e = untrusted.write("a.bin", b"hello").unwrap_err().to_string();
        assert!(e.contains("signed by an authority this computer does not trust") && e.contains("SSL_CERT_FILE") && e.contains("s3.store.test"), "{e}");
        assert!(e.contains(&format!("through the proxy http://127.0.0.1:{} (HTTPS_PROXY)", proxy.port)), "{e}");
        no_secrets(&e);
        assert!(s3.asked.lock().unwrap().is_empty(), "nothing is asked of the store over a connection that is not trusted");

        // the proxy's authority trusted: every operation, each request signed for the store's host
        let store = store_at(&endpoint, SECRET, through(&roots(&proxy), proxy.address()));
        let big: Vec<u8> = (0..70_000u32).map(|i| (i.wrapping_mul(2654435761) >> 11) as u8).collect();
        store.write("a.bin", b"hello").unwrap();
        store.write("dir/b with space.bin", &big).unwrap();
        assert_eq!(store.read("a.bin").unwrap(), b"hello");
        assert_eq!(store.read("dir/b with space.bin").unwrap(), big);
        assert_eq!((store.len("a.bin"), store.exists("nothing")), (Some(5), false));
        assert_eq!(S3Backend::list(&store).unwrap(), [("a.bin".to_string(), 5), ("dir/b with space.bin".to_string(), big.len() as u64)]);
        store.remove("a.bin").unwrap();
        assert_eq!(store.read("a.bin").unwrap_err().kind(), ErrorKind::NotFound);
        let asked = s3.asked.lock().unwrap().clone();
        assert!(asked.len() >= 8 && asked.iter().all(|r| r.header("host") == Some(HOST) && signed(r)), "{asked:#?}");
        assert!(asked.iter().any(|r| r.method == "PUT" && r.target == "/bucket/run/dir/b%20with%20space.bin"));
        let login = format!("Basic {}", glyd_net::testing::base64(format!("{PROXY_USER}:{PROXY_PASSWORD}").as_bytes()));
        let connects = proxy.connects.lock().unwrap().clone();
        assert!(
            connects.len() > 1 && connects[1..].iter().all(|(target, auth)| target == "s3.store.test:443" && auth.as_deref() == Some(login.as_str())),
            "{connects:?}"
        );

        // a key the service does not take: its refusal, with no key in it
        let wrong = store_at(&endpoint, "not-the-secret-0123456789abcdefghij", through(&roots(&proxy), proxy.address()));
        let e = wrong.write("c.bin", b"x").unwrap_err().to_string();
        assert!(e.contains("403 SignatureDoesNotMatch"), "{e}");
        assert!(!e.contains("not-the-secret"), "{e}");
        no_secrets(&e);

        // a proxy that is given no user and password
        let bare = store_at(&endpoint, SECRET, through(&roots(&proxy), format!("http://127.0.0.1:{}", proxy.port)));
        let e = bare.write("d.bin", b"x").unwrap_err().to_string();
        assert!(e.contains("asks for a user and a password (407)"), "{e}");
        no_secrets(&e);

        // NO_PROXY names the store: asked past the proxy (here no DNS answers the name, and the proxy hears nothing more)
        let before = proxy.connections.load(std::sync::atomic::Ordering::SeqCst);
        let past = store_at(&endpoint, SECRET, crate::net::Client::with(&roots(&proxy), router(proxy.address(), ".store.test"), settings));
        let e = past.write("e.bin", b"x").unwrap_err().to_string();
        assert!(!e.contains("through the proxy"), "{e}");
        no_secrets(&e);
        assert_eq!(proxy.connections.load(std::sync::atomic::Ordering::SeqCst), before);
    }

    /// A store on this computer (MinIO on localhost, in plain http) is asked directly, with every proxy variable set.
    #[test]
    fn a_store_on_this_computer_is_asked_directly() {
        let s3 = fake_s3(None);
        let proxy = glyd_net::testing::proxy(s3.port, &["unused.test"], None);
        let client = crate::net::Client::with(&crate::net::Roots::built_in_and(&[]), router(proxy.address(), ""), settings);
        let store = store_at(&format!("http://127.0.0.1:{}", s3.port), SECRET, client);
        store.write("a.bin", b"hello").unwrap();
        assert_eq!(store.read("a.bin").unwrap(), b"hello");
        assert_eq!(proxy.connections.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(s3.asked.lock().unwrap().iter().all(signed));
    }
}
