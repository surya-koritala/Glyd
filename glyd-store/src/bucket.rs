//! S3 over HTTPS: PUT, GET, HEAD, DELETE and ListObjectsV2, signed with
//! Signature Version 4. Credentials come from the environment
//! (`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`/`AWS_SESSION_TOKEN`),
//! then the shared files (`~/.aws/credentials` and `~/.aws/config`, the
//! `AWS_PROFILE` or default profile), then the instance role (ECS
//! container credentials, or EC2's IMDSv2), refreshed before they
//! expire. The region comes from `AWS_REGION`, `AWS_DEFAULT_REGION`,
//! the profile, or the bucket itself (a request to the wrong region is
//! answered with the right one and retried). `AWS_ENDPOINT_URL_S3` or
//! `AWS_ENDPOINT_URL` points at any S3-compatible service (MinIO,
//! Cloudflare R2, Backblaze B2, Ceph), which is addressed path-style.
//! Not covered: SSO and assume-role profiles; run those through
//! `aws configure export-credentials --format env` or the environment.
//!
//! Requests go by the rules of `src/net.rs` (the repository's one set of network rules, glyd-net's), as every program's
//! here do: through the proxy the environment names for the store's
//! address (`HTTPS_PROXY`, `NO_PROXY`; by CONNECT, so the signature, which
//! covers the store's host and path, is the same with a proxy and without),
//! trusting the certificate authorities the system and `SSL_CERT_FILE`
//! and its kin name beside the built-in ones. The metadata services that
//! give an instance's role are asked directly, never through a proxy. The
//! offline switch (`GLYD_OFFLINE`, `HF_HUB_OFFLINE`) does not stop these
//! requests: an `s3://` store is where the caller said its data is, and
//! on a network with no way out it is a server of that network. The
//! secret key signs and is in no message, and neither is a proxy's
//! password.
//!
//! This file is the client; what the store does with it is `s3.rs`. The
//! inference engine takes the same file by its path, to read a model's
//! weights from a bucket by ranges.

use std::io::{Error, ErrorKind, Result};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256};

const IMDS: &str = "http://169.254.169.254";
const ECS_CREDENTIALS: &str = "http://169.254.170.2";
const ATTEMPTS: u32 = 4;

#[derive(Clone)]
pub struct Credentials {
    pub key: String,
    pub secret: String,
    pub token: Option<String>,
    /// When the instance role's credentials lapse (`None`: static).
    pub expires: Option<Instant>,
}

pub struct Bucket {
    pub(crate) bucket: String,
    /// No trailing slash; may be empty.
    pub(crate) prefix: String,
    pub(crate) region: Mutex<String>,
    /// `https://bucket.s3.region.amazonaws.com` or the custom endpoint.
    pub(crate) endpoint: Option<String>,
    pub(crate) client: crate::net::Client,
    pub(crate) creds: Mutex<Option<Credentials>>,
}

/// An answer: its status is the caller's to read.
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    /// `<Code>` of an S3 error body.
    pub fn code(&self) -> String {
        xml_text(&self.body, "Code").unwrap_or_default()
    }
}

impl Bucket {
    /// `s3://bucket/prefix` (the prefix may be empty).
    pub fn new(url: &str) -> Result<Bucket> {
        let rest = url.strip_prefix("s3://").ok_or_else(|| bad("an s3:// url"))?;
        let (bucket, prefix) = rest.split_once('/').unwrap_or((rest, ""));
        if bucket.is_empty() {
            return Err(bad("an s3:// url with a bucket"));
        }
        let endpoint = std::env::var("AWS_ENDPOINT_URL_S3").or_else(|_| std::env::var("AWS_ENDPOINT_URL")).ok().map(|e| e.trim_end_matches('/').to_string());
        let region = std::env::var("AWS_REGION")
            .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
            .ok()
            .or_else(profile_region)
            .unwrap_or_else(|| "us-east-1".to_string());
        let client = crate::net::Client::new(settings);
        Ok(Bucket {
            bucket: bucket.to_string(),
            prefix: prefix.trim_end_matches('/').to_string(),
            region: Mutex::new(region),
            endpoint,
            client,
            creds: Mutex::new(None),
        })
    }

    /// The same bucket at `endpoint` (`http://HOST:PORT`), asked with these credentials, whatever the environment says.
    pub fn at(mut self, endpoint: &str, creds: Credentials) -> Bucket {
        self.endpoint = Some(endpoint.trim_end_matches('/').to_string());
        self.creds = Mutex::new(Some(creds));
        self
    }

    pub fn bucket(&self) -> &str {
        &self.bucket
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// The objects under the prefix: (key relative to the prefix, bytes),
    /// in key order.
    pub fn list(&self) -> Result<Vec<(String, u64)>> {
        let mut out = Vec::new();
        let mut token: Option<String> = None;
        let under = if self.prefix.is_empty() { String::new() } else { format!("{}/", self.prefix) };
        loop {
            let mut query = vec![("list-type".to_string(), "2".to_string()), ("prefix".to_string(), under.clone())];
            if let Some(t) = &token {
                query.push(("continuation-token".to_string(), t.clone()));
            }
            let r = self.request("GET", "", &query, &[])?;
            if r.status != 200 {
                return Err(other(format!("S3 list {}: {} {}", self.bucket, r.status, r.code())));
            }
            let text = String::from_utf8_lossy(&r.body);
            let mut rest = text.as_ref();
            while let Some(i) = rest.find("<Contents>") {
                let end = rest[i..].find("</Contents>").map(|e| i + e).unwrap_or(rest.len());
                let item = &rest[i..end];
                if let (Some(key), Some(size)) = (xml_text(item.as_bytes(), "Key"), xml_text(item.as_bytes(), "Size")) {
                    if let Ok(n) = size.parse::<u64>() {
                        out.push((key[under.len().min(key.len())..].to_string(), n));
                    }
                }
                rest = &rest[end..];
            }
            token = if xml_text(&r.body, "IsTruncated").as_deref() == Some("true") { xml_text(&r.body, "NextContinuationToken") } else { None };
            if token.is_none() {
                break;
            }
        }
        out.sort();
        Ok(out)
    }

    pub fn full_key(&self, key: &str) -> String {
        if self.prefix.is_empty() {
            key.to_string()
        } else {
            format!("{}/{}", self.prefix, key)
        }
    }

    /// Host and path for `key` ("" for the bucket itself).
    fn locate(&self, key: &str) -> (String, String, String) {
        let region = self.region.lock().unwrap().clone();
        // Path-style for custom endpoints and for dotted bucket names,
        // which break the wildcard certificate of virtual hosting.
        match &self.endpoint {
            Some(e) => {
                let (scheme, host) = e.split_once("://").unwrap_or(("https", e));
                (scheme.to_string(), host.to_string(), format!("/{}/{}", self.bucket, uri_encode(key, true)))
            }
            None if self.bucket.contains('.') => ("https".into(), format!("s3.{region}.amazonaws.com"), format!("/{}/{}", self.bucket, uri_encode(key, true))),
            None => ("https".into(), format!("{}.s3.{region}.amazonaws.com", self.bucket), format!("/{}", uri_encode(key, true))),
        }
    }

    /// One signed request with retries; a wrong-region answer moves the
    /// region and retries once.
    pub fn request(&self, method: &str, key: &str, query: &[(String, String)], body: &[u8]) -> Result<Response> {
        self.request_with(method, key, query, body, &[])
    }

    /// `request` with headers that are sent but not signed (a range).
    pub fn request_with(&self, method: &str, key: &str, query: &[(String, String)], body: &[u8], extra: &[(&str, String)]) -> Result<Response> {
        let mut moved = false;
        let mut delay = Duration::from_millis(200);
        let mut last = String::new();
        for attempt in 0..ATTEMPTS {
            if attempt > 0 {
                std::thread::sleep(delay);
                delay *= 2;
            }
            // No credentials is not a transient condition.
            let creds = self.credentials()?;
            match self.send(method, key, query, body, &creds, extra) {
                Ok(r) => {
                    if let Some(region) = r.header("x-amz-bucket-region").map(str::to_string).or_else(|| {
                        if r.status == 400 || r.status == 301 {
                            xml_text(&r.body, "Region")
                        } else {
                            None
                        }
                    }) {
                        if (r.status == 301 || r.status == 400) && !moved && region != *self.region.lock().unwrap() {
                            *self.region.lock().unwrap() = region;
                            moved = true;
                            continue;
                        }
                    }
                    if r.status == 403 && r.code() == "ExpiredToken" {
                        *self.creds.lock().unwrap() = None;
                        last = "ExpiredToken".into();
                        continue;
                    }
                    if matches!(r.status, 429 | 500 | 502 | 503 | 504) {
                        last = format!("{} {}", r.status, r.code());
                        continue;
                    }
                    return Ok(r);
                }
                Err(e) => last = e.to_string(),
            }
        }
        Err(other(format!("S3 {method} {}: gave up after {ATTEMPTS} attempts ({last})", self.full_key(key))))
    }

    fn send(&self, method: &str, key: &str, query: &[(String, String)], body: &[u8], creds: &Credentials, extra: &[(&str, String)]) -> Result<Response> {
        let full = if key.is_empty() { String::new() } else { self.full_key(key) };
        let (scheme, host, path) = self.locate(&full);
        let mut query: Vec<(String, String)> = query.to_vec();
        query.sort();
        let canonical_query = query.iter().map(|(k, v)| format!("{}={}", uri_encode(k, false), uri_encode(v, false))).collect::<Vec<_>>().join("&");
        let payload_hash = hex(&Sha256::digest(body));
        let (date, datetime) = amz_date(SystemTime::now());
        let mut headers =
            vec![("host".to_string(), host.clone()), ("x-amz-content-sha256".to_string(), payload_hash.clone()), ("x-amz-date".to_string(), datetime.clone())];
        if let Some(t) = &creds.token {
            headers.push(("x-amz-security-token".to_string(), t.clone()));
        }
        headers.sort();
        let signed = headers.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>().join(";");
        let canonical =
            format!("{method}\n{path}\n{canonical_query}\n{}\n{signed}\n{payload_hash}", headers.iter().map(|(k, v)| format!("{k}:{v}\n")).collect::<String>());
        let region = self.region.lock().unwrap().clone();
        let scope = format!("{date}/{region}/s3/aws4_request");
        let to_sign = format!("AWS4-HMAC-SHA256\n{datetime}\n{scope}\n{}", hex(&Sha256::digest(canonical.as_bytes())));
        let signature = hex(&sign(&signing_key(&creds.secret, &date, &region), to_sign.as_bytes()));
        let authorization = format!("AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed}, Signature={signature}", creds.key);
        let url = if canonical_query.is_empty() { format!("{scheme}://{host}{path}") } else { format!("{scheme}://{host}{path}?{canonical_query}") };
        // (direct, or through the proxy of the store's address: what is signed is the same either way)
        let via = self.client.route(&url).map_err(other)?;
        let agent = self.client.agent(via.as_ref());
        let apply = |mut req: ureq::RequestBuilder<ureq::typestate::WithoutBody>| {
            for (k, v) in &headers {
                if k != "host" {
                    req = req.header(k.as_str(), v.as_str());
                }
            }
            for (k, v) in extra {
                req = req.header(*k, v.as_str());
            }
            req.header("authorization", authorization.as_str())
        };
        let result = match method {
            "PUT" | "POST" => {
                // S3 answers before the body when asked to; without this
                // the store's 200 MB puts ended in a broken pipe.
                let mut req = if method == "PUT" { agent.put(&url) } else { agent.post(&url) }.header("expect", "100-continue");
                for (k, v) in &headers {
                    if k != "host" {
                        req = req.header(k.as_str(), v.as_str());
                    }
                }
                req.header("authorization", authorization.as_str()).send(body)
            }
            "GET" => apply(agent.get(&url)).call(),
            "HEAD" => apply(agent.head(&url)).call(),
            "DELETE" => apply(agent.delete(&url)).call(),
            _ => unreachable!(),
        };
        // (a certificate of an authority that is not trusted, or a proxy that refuses, in words that say what to set: the proxy without its user and password)
        let mut resp = result.map_err(|e| other(format!("S3 {method} {host}{path}: {}", crate::net::why(&e, &url, via.as_ref()))))?;
        let status = resp.status().as_u16();
        let headers = resp.headers().iter().map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string())).collect();
        let body = if method == "HEAD" {
            Vec::new()
        } else {
            resp.body_mut().with_config().limit(u64::MAX).read_to_vec().map_err(|e| other(format!("S3 {method} {host}{path}: {e}")))?
        };
        Ok(Response { status, headers, body })
    }

    fn credentials(&self) -> Result<Credentials> {
        let mut slot = self.creds.lock().unwrap();
        if let Some(c) = &*slot {
            if c.expires.map_or(true, |t| t > Instant::now() + Duration::from_secs(300)) {
                return Ok(c.clone());
            }
        }
        let c = env_credentials().or_else(profile_credentials).map(Ok).unwrap_or_else(role_credentials)?;
        *slot = Some(c.clone());
        Ok(c)
    }
}

/// The settings of every request to the store: a status is the caller's to read, no redirect is followed.
pub(crate) fn settings(b: crate::net::Builder) -> crate::net::Builder {
    b.http_status_as_error(false)
        .max_redirects(0)
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_await_100(Some(Duration::from_secs(3)))
        .user_agent(concat!(env!("CARGO_PKG_NAME"), "/", env!("CARGO_PKG_VERSION")))
}

// Credentials.

fn env_credentials() -> Option<Credentials> {
    let key = std::env::var("AWS_ACCESS_KEY_ID").ok()?;
    let secret = std::env::var("AWS_SECRET_ACCESS_KEY").ok()?;
    Some(Credentials { key, secret, token: std::env::var("AWS_SESSION_TOKEN").ok().filter(|t| !t.is_empty()), expires: None })
}

fn profile_name() -> String {
    std::env::var("AWS_PROFILE").unwrap_or_else(|_| "default".to_string())
}

fn home_file(var: &str, rel: &str) -> Option<String> {
    std::env::var(var).ok().or_else(|| std::env::var("HOME").ok().map(|h| format!("{h}/.aws/{rel}"))).and_then(|p| std::fs::read_to_string(p).ok())
}

/// `key` of `[section]` in an INI text.
pub(crate) fn ini_value(text: &str, section: &str, key: &str) -> Option<String> {
    let mut inside = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line.trim_matches(|c| c == '[' || c == ']').trim() == section;
        } else if inside {
            if let Some((k, v)) = line.split_once('=') {
                if k.trim() == key {
                    return Some(v.trim().to_string());
                }
            }
        }
    }
    None
}

fn profile_credentials() -> Option<Credentials> {
    let text = home_file("AWS_SHARED_CREDENTIALS_FILE", "credentials")?;
    let p = profile_name();
    let key = ini_value(&text, &p, "aws_access_key_id")?;
    let secret = ini_value(&text, &p, "aws_secret_access_key")?;
    Some(Credentials { key, secret, token: ini_value(&text, &p, "aws_session_token"), expires: None })
}

fn profile_region() -> Option<String> {
    let text = home_file("AWS_CONFIG_FILE", "config")?;
    let p = profile_name();
    let section = if p == "default" { p } else { format!("profile {p}") };
    ini_value(&text, &section, "region")
}

/// The container's or instance's role, through the metadata services.
fn role_credentials() -> Result<Credentials> {
    // (link-local addresses of the instance itself: asked directly, whatever proxy the environment names)
    let quick = crate::net::agent(crate::net::direct().http_status_as_error(false).timeout_global(Some(Duration::from_secs(2))));
    let text = if let Ok(uri) = std::env::var("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") {
        quick
            .get(format!("{ECS_CREDENTIALS}{uri}"))
            .call()
            .and_then(|mut r| r.body_mut().read_to_string())
            .map_err(|e| other(format!("container credentials: {e}")))?
    } else {
        let token = quick
            .put(format!("{IMDS}/latest/api/token"))
            .header("x-aws-ec2-metadata-token-ttl-seconds", "21600")
            .send_empty()
            .and_then(|mut r| r.body_mut().read_to_string())
            .map_err(|_| {
                other("no AWS credentials: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY, a profile in ~/.aws/credentials, or run on an instance with a role")
            })?;
        let role = quick
            .get(format!("{IMDS}/latest/meta-data/iam/security-credentials/"))
            .header("x-aws-ec2-metadata-token", &token)
            .call()
            .and_then(|mut r| r.body_mut().read_to_string())
            .map_err(|e| other(format!("instance role: {e}")))?;
        let role = role.lines().next().unwrap_or("").trim().to_string();
        quick
            .get(format!("{IMDS}/latest/meta-data/iam/security-credentials/{role}"))
            .header("x-aws-ec2-metadata-token", &token)
            .call()
            .and_then(|mut r| r.body_mut().read_to_string())
            .map_err(|e| other(format!("instance role {role}: {e}")))?
    };
    let field = |name: &str| json_string(&text, name);
    let (Some(key), Some(secret), Some(token)) = (field("AccessKeyId"), field("SecretAccessKey"), field("Token")) else {
        return Err(other("instance role: credentials document without keys"));
    };
    // Expiration is ISO 8601; the service hands out at least an hour,
    // and a refresh five minutes early on a six-hour lease is safe.
    let lease = field("Expiration").and_then(|e| seconds_until(&e)).unwrap_or(3600);
    Ok(Credentials { key, secret, token: Some(token), expires: Some(Instant::now() + Duration::from_secs(lease)) })
}

/// `"name": "value"` of a flat JSON object.
pub(crate) fn json_string(text: &str, name: &str) -> Option<String> {
    let i = text.find(&format!("\"{name}\""))?;
    let rest = &text[i + name.len() + 2..];
    let rest = &rest[rest.find(':')? + 1..];
    let rest = &rest[rest.find('"')? + 1..];
    Some(rest[..rest.find('"')?].to_string())
}

/// Seconds from now to an ISO 8601 UTC time like 2026-09-21T22:00:00Z.
fn seconds_until(iso: &str) -> Option<u64> {
    let b = iso.as_bytes();
    if b.len() < 19 {
        return None;
    }
    let num = |s: &str| s.parse::<i64>().ok();
    let (y, mo, d, h, mi, s) = (num(&iso[0..4])?, num(&iso[5..7])?, num(&iso[8..10])?, num(&iso[11..13])?, num(&iso[14..16])?, num(&iso[17..19])?);
    let at = days_from_civil(y, mo, d) * 86400 + h * 3600 + mi * 60 + s;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs() as i64;
    Some((at - now).max(0) as u64)
}

// Time and encoding.

pub(crate) fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

pub(crate) fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// (`YYYYMMDD`, `YYYYMMDDTHHMMSSZ`) of a time.
pub(crate) fn amz_date(t: SystemTime) -> (String, String) {
    let secs = t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (y, m, d) = civil_from_days(secs.div_euclid(86400));
    let rem = secs.rem_euclid(86400);
    let date = format!("{y:04}{m:02}{d:02}");
    (date.clone(), format!("{date}T{:02}{:02}{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60))
}

/// RFC 3986 encoding; `/` is kept in paths.
pub(crate) fn uri_encode(s: &str, path: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b'/' if path => out.push('/'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn sign(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("any key length");
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

pub(crate) fn signing_key(secret: &str, date: &str, region: &str) -> Vec<u8> {
    let k = sign(format!("AWS4{secret}").as_bytes(), date.as_bytes());
    let k = sign(&k, region.as_bytes());
    let k = sign(&k, b"s3");
    sign(&k, b"aws4_request")
}

/// The text of the first `<tag>` in an XML body, unescaped.
pub(crate) fn xml_text(body: &[u8], tag: &str) -> Option<String> {
    let text = std::str::from_utf8(body).ok()?;
    let open = format!("<{tag}>");
    let i = text.find(&open)? + open.len();
    let j = i + text[i..].find(&format!("</{tag}>"))?;
    Some(text[i..j].replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&"))
}

pub(crate) fn bad(what: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, format!("expected {what}"))
}

pub(crate) fn other(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::Other, msg.into())
}
