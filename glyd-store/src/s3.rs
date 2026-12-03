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

use std::io::{Error, ErrorKind, Result};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hmac::{Hmac, KeyInit, Mac};
use sha2::{Digest, Sha256};

use crate::Backend;

const IMDS: &str = "http://169.254.169.254";
const ECS_CREDENTIALS: &str = "http://169.254.170.2";
/// Objects over this go up as parts of this size, and come down as
/// ranges of it, on several connections (one connection moves about
/// 100 MB/s); S3 takes 5 MB to 5 GB per part and 10,000 parts, so an
/// object of up to 160 GB.
const PART: usize = 16 << 20;
const PART_THREADS: usize = 8;
const ATTEMPTS: u32 = 4;

#[derive(Clone)]
struct Credentials {
    key: String,
    secret: String,
    token: Option<String>,
    /// When the instance role's credentials lapse (`None`: static).
    expires: Option<Instant>,
}

pub struct S3Backend {
    bucket: String,
    /// No trailing slash; may be empty.
    prefix: String,
    region: Mutex<String>,
    /// `https://bucket.s3.region.amazonaws.com` or the custom endpoint.
    endpoint: Option<String>,
    client: crate::net::Client,
    creds: Mutex<Option<Credentials>>,
}

struct Response {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Response {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    /// `<Code>` of an S3 error body.
    fn code(&self) -> String {
        xml_text(&self.body, "Code").unwrap_or_default()
    }
}

impl S3Backend {
    /// `s3://bucket/prefix` (the prefix may be empty).
    pub fn new(url: &str) -> Result<S3Backend> {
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
        Ok(S3Backend {
            bucket: bucket.to_string(),
            prefix: prefix.trim_end_matches('/').to_string(),
            region: Mutex::new(region),
            endpoint,
            client,
            creds: Mutex::new(None),
        })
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

    fn full_key(&self, key: &str) -> String {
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
    fn request(&self, method: &str, key: &str, query: &[(String, String)], body: &[u8]) -> Result<Response> {
        self.request_with(method, key, query, body, &[])
    }

    /// `request` with headers that are sent but not signed (a range).
    fn request_with(&self, method: &str, key: &str, query: &[(String, String)], body: &[u8], extra: &[(&str, String)]) -> Result<Response> {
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

/// The settings of every request to the store: a status is the caller's to read, no redirect is followed.
fn settings(b: crate::net::Builder) -> crate::net::Builder {
    b.http_status_as_error(false)
        .max_redirects(0)
        .timeout_connect(Some(Duration::from_secs(10)))
        .timeout_await_100(Some(Duration::from_secs(3)))
        .user_agent(concat!("glyd-store/", env!("CARGO_PKG_VERSION")))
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
fn ini_value(text: &str, section: &str, key: &str) -> Option<String> {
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
fn json_string(text: &str, name: &str) -> Option<String> {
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

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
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
fn amz_date(t: SystemTime) -> (String, String) {
    let secs = t.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (y, m, d) = civil_from_days(secs.div_euclid(86400));
    let rem = secs.rem_euclid(86400);
    let date = format!("{y:04}{m:02}{d:02}");
    (date.clone(), format!("{date}T{:02}{:02}{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60))
}

/// RFC 3986 encoding; `/` is kept in paths.
fn uri_encode(s: &str, path: bool) -> String {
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

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sign(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = Hmac::<Sha256>::new_from_slice(key).expect("any key length");
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

fn signing_key(secret: &str, date: &str, region: &str) -> Vec<u8> {
    let k = sign(format!("AWS4{secret}").as_bytes(), date.as_bytes());
    let k = sign(&k, region.as_bytes());
    let k = sign(&k, b"s3");
    sign(&k, b"aws4_request")
}

/// The text of the first `<tag>` in an XML body, unescaped.
fn xml_text(body: &[u8], tag: &str) -> Option<String> {
    let text = std::str::from_utf8(body).ok()?;
    let open = format!("<{tag}>");
    let i = text.find(&open)? + open.len();
    let j = i + text[i..].find(&format!("</{tag}>"))?;
    Some(text[i..j].replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'").replace("&amp;", "&"))
}

fn bad(what: &str) -> Error {
    Error::new(ErrorKind::InvalidInput, format!("expected {what}"))
}

fn other(msg: impl Into<String>) -> Error {
    Error::new(ErrorKind::Other, msg.into())
}

#[cfg(test)]
mod tests {
    use super::*;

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
