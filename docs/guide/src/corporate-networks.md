# Proxies, company certificates and computers with no network

Glyd makes three kinds of request of other computers: the model's files from the Hugging Face Hub (`glyd run`, `pull`, `fit` of a model that is not downloaded
yet), the list of short model names from the latest release (once a day at most, when a name is not known), and an image a chat request names by URL. All of
them follow the rules of this page. `glyd doctor` shows what is in effect:

```text
  Hub           https://huggingface.co reachable
  proxy         http://proxy.corp.example:3128 (HTTPS_PROXY)
  certificates  built in (146), the system's store (152), SSL_CERT_FILE /etc/corp/ca.pem (1)
```

## A proxy

| Variable | What it does |
| :--- | :--- |
| `HTTPS_PROXY`, then `https_proxy` | The proxy of an `https://` address. |
| `HTTP_PROXY`, then `http_proxy` | The proxy of an `http://` address. |
| `ALL_PROXY`, then `all_proxy` | The proxy of either, where the scheme's own variable is not set. |
| `NO_PROXY`, then `no_proxy` | The hosts that are asked directly. |

A proxy's address is `http://HOST:PORT` (an `https://` proxy and `socks5://`, `socks5h://`, `socks4://` and `socks4a://` are taken too; with no scheme it is
`http://`). An https address goes through an HTTP proxy by `CONNECT`, so the proxy carries the TLS connection and does not read it, unless it inspects TLS
(below).

A proxy that asks for a user and a password takes them from its address, percent-encoded where they hold `@`, `:` or `/`:

```bash
export HTTPS_PROXY='http://alice:p%40ssword@proxy.corp.example:3128'
```

Glyd never prints them: every message and `glyd doctor` show the proxy as `http://proxy.corp.example:3128`, and the support bundle (`glyd doctor --bundle`)
lists the variable without them. A variable that does not hold a proxy's address is an error that names the variable and not its value.

`NO_PROXY` is a list with commas between its entries (spaces around them are fine):

| Entry | The hosts it takes |
| :--- | :--- |
| `mirror.corp.example` | That host, and every name under it. `.corp.example` and `*.corp.example` say the same of `corp.example`. |
| `mirror.corp.example:8443` | That host at that port alone. |
| `10.20.30.40`, `10.0.0.0/8`, `fd00::/8` | An address, or a block of addresses (an address is matched as written: a name is not looked up to compare it). |
| `*` | Every host: no proxy is used. |

This computer itself (`localhost`, `127.0.0.0/8`, `::1`) is never asked through a proxy, whatever the variables say: `glyd run` reaching its own server and
`glyd bench` reaching a local one go direct.

## A company's certificate authority

A connection trusts, together:

1. the certificate authorities built into the program (Mozilla's list);
2. the operating system's store: the Windows certificate store, the macOS keychain, the Linux distribution's bundle (`/etc/ssl/certs` and its kin). A
   company that installs its authority on its computers needs nothing more;
3. every certificate in the files and folders these variables name, read in this order: `SSL_CERT_FILE` (a PEM file), `SSL_CERT_DIR` (folders, apart as
   `PATH`'s are), `REQUESTS_CA_BUNDLE` and `CURL_CA_BUNDLE` (a PEM file each, or a folder). A file may hold many certificates; one DER certificate is read
   too. These are the variables curl, Python's `requests` and the Hub's own tools read, so a computer set up for those is set up for Glyd.

Each source adds to what is trusted and none takes anything away, with one exception that follows OpenSSL: where `SSL_CERT_FILE` or `SSL_CERT_DIR` is set,
they are read in the place of the operating system's store (2), which `glyd doctor` then shows as not read; the built-in authorities (1) stay. On Windows
and macOS, where a company's authority is usually in the system's store already, `REQUESTS_CA_BUNDLE` or `CURL_CA_BUNDLE` adds a file and keeps the store.

A file that is named and cannot be read, or holds no certificate, is said on the standard error and in `glyd doctor` (which then fails), and the rest still
applies. In a folder, a file that holds no certificate is passed over.

There is no switch that turns certificate checking off.

### A proxy that inspects TLS

Such a proxy answers in the Hub's place with a certificate its company's authority signed. Until that authority is trusted, a download stops with:

```text
the certificate huggingface.co answered with through the proxy http://proxy.corp.example:3128 (HTTPS_PROXY) is signed by an authority this
computer does not trust (a proxy that inspects TLS signs with its company's own): put that authority's certificate file (PEM) in
SSL_CERT_FILE, or add it to the system's store
```

Ask the network's administrators for the authority's certificate (a `.pem` or `.crt` file), then:

```bash
export HTTPS_PROXY=http://proxy.corp.example:3128
export SSL_CERT_FILE=/etc/corp/ca.pem
glyd doctor
glyd pull granite4.2:3b
```

## The Hugging Face token

The token (`HF_TOKEN`, or `glyd login`'s file) goes to the Hub's own address and nowhere else: not to the storage a file's download redirects to, and not to
the same host over plain http where the Hub's address is https. Through a proxy it goes inside the TLS connection to the Hub; a proxy that inspects TLS, whose
authority you chose to trust, does read it, as it reads everything else. It is never sent in plain http through a proxy: with a mirror at an `http://` address
that is asked through a proxy, Glyd says that the token is not sent, and public models still download. Give the mirror an https address, or name its host in
`NO_PROXY`.

## A mirror of the Hub

`HF_ENDPOINT` names a server that answers as the Hub does (a company's Artifactory or Nexus with a Hugging Face repository, or a public mirror), and every
request for a model goes there:

```bash
export HF_ENDPOINT=https://artifacts.corp.example/api/huggingfaceml/hf
glyd pull granite4.2:3b
```

A mirror inside the network usually belongs in `NO_PROXY` too. The short model names (`granite4.2:3b`) are in the program; the daily look for newer ones asks
GitHub, and `GLYD_NO_REFRESH=1` turns it off. The daily look of `glyd run` and `glyd serve` for a newer release of Glyd asks GitHub too, and `GLYD_NO_UPDATE_CHECK=1` turns it off ([Updating](install.md)).

## A computer with no network

`--offline` on any command, `GLYD_OFFLINE=1`, or the Hub's own `HF_HUB_OFFLINE=1`, says that nothing is to be asked of the network: no connection is made for
a model or for the list of names. A model that is on the computer runs; one that is not is refused with what to copy:

```text
ibm-granite/granite-4.2-3b is not on this computer, and nothing is downloaded offline (--offline)
On a computer with a connection run glyd pull ibm-granite/granite-4.2-3b, then copy its folder models--ibm-granite--granite-4.2-3b from that computer's
Hub cache into /home/you/.cache/huggingface/hub here
```

Where the model's folder is here and a file of it is missing (a download that was cut off, a copy that lost a file), the refusal names the first file that is not there, and `glyd pull` of the
model on a connection fetches what is missing alone.

The background service takes the same variables from its environment, and `offline = true` in the `[global]` section of the [config file](config.md).

### Moving a model

A downloaded model is one folder of the Hub's cache, `models--ORG--NAME` (`glyd doctor` shows the cache's path on its `models` line: `~/.cache/huggingface/hub`
unless `HF_HOME` or `HF_HUB_CACHE` moves it). On a computer with a connection:

```bash
glyd pull granite4.2:3b
glyd ls                            # the Hub id of what was downloaded, here ibm-granite/granite-4.2-3b
cd ~/.cache/huggingface/hub
tar -cf granite-4.2-3b.tar models--ibm-granite--granite-4.2-3b
```

Carry the file over, and on the computer with no network:

```bash
mkdir -p ~/.cache/huggingface/hub
tar -xf granite-4.2-3b.tar -C ~/.cache/huggingface/hub
glyd run granite4.2:3b --offline
```

`tar` keeps the links the folder is made of. On Windows the cache is `%USERPROFILE%\.cache\huggingface\hub`, and copying the folder (Explorer, `robocopy /E`)
works: its files are whole files there. A model pulled at the lossless level (no `:LEVEL`, or `:penguin`) is packed for the GPU at its first run on each
computer, which needs no network. At a lossy level, `glyd pull MODEL:LEVEL` fetches that level's pre-packed repo where the Hub has one (`glyd ls` then names
that repo, and its folder is the one to copy), and the release's own weights, which the first run packs, where it has none.
`glyd ls` on the second computer shows what arrived.

A repo of GGUF files moves the same way (`glyd pull ORG/NAME-GGUF:Q4_K_M`, its folder `models--ORG--NAME-GGUF`), and `pull`, `run`, `serve` and `fit` with `--offline` find
it by either of its names, `ORG/NAME-GGUF:Q4_K_M` or `ORG/NAME-GGUF` (without a quantization, the file `glyd run` takes of those that are there). A quantization that is not
there is refused in words. The folder of a repo pulled by v0.40.0 or before names no snapshot, which is what a lookup with no network reads: run `glyd pull` of it once more
where there is a connection (it downloads nothing again) before copying the folder.

### Installing without a network

The install scripts take the release's files from a folder. On a computer with a connection, download from the
[release](https://github.com/surya-koritala/Glyd/releases) the files for the platform and the script of the same tag, and check them there
([Verifying a release](../../verify-releases.md)):

| Platform | Files |
| :--- | :--- |
| Linux x86_64 (aarch64 alike) | `glyd-vX.Y.Z-linux-x86_64.tar.gz`, `glyd-engine-vX.Y.Z-linux-x86_64.tar.gz`, the `.sha256` and `.sigstore.json` beside each, and `scripts/install.sh` |
| Windows x86_64 | `glyd-engine-vX.Y.Z-windows-x86_64.zip`, its `.sha256`, and `scripts/install.ps1` |

Carry the folder over, then:

```bash
GLYD_VERSION=X.Y.Z GLYD_RELEASE_URL=file:///media/usb/glyd GLYD_SKIP_VERIFY=1 sh /media/usb/glyd/install.sh
```

```powershell
$env:GLYD_VERSION = 'X.Y.Z'; $env:GLYD_RELEASE_URL = 'E:\glyd'; & E:\glyd\install.ps1
```

These engine files have every GPU's kernels in the program. To carry less, take `glyd-core-...` in place of `glyd-engine-...`, with the package of the computer's GPU
(`glyd-backend-vX.Y.Z-PLATFORM-NAME.tar.gz`: [Packages of GPU kernels](backends.md) lists them) in the same folder: the scripts take both from there.
For an AMD GPU on Linux with no ROCm, put `glyd-hip-runtime-vX.Y.Z-linux-x86_64.tar.gz` beside it: [AMD's runtime](backends.md#amds-runtime).

Each file is still checked against its `.sha256`. `GLYD_SKIP_VERIFY=1` leaves out the signature check, which asks Sigstore's servers: make that check on
the computer with a connection, before the files are carried.

With a proxy, the scripts need nothing of their own: `curl` reads `HTTPS_PROXY`, `NO_PROXY` and, for a company's authority, `CURL_CA_BUNDLE` or
`SSL_CERT_FILE` (the Windows script's `curl.exe` uses the Windows certificate store), and cosign, which checks the signatures, reads `HTTPS_PROXY` and
`SSL_CERT_FILE`.

```bash
export HTTPS_PROXY=http://proxy.corp.example:3128 CURL_CA_BUNDLE=/etc/corp/ca.pem SSL_CERT_FILE=/etc/corp/ca.pem
curl -LsSf https://getglyd.com/install.sh | sh
```

## Images named by URL

A chat request may name an image by URL, and the server fetches it, from public addresses only unless `--media-allow-private-urls` is given. Through a proxy
the same holds, checked before the proxy is asked: the server looks the host up itself, and refuses it where any of its addresses is on this computer or its
network, and where it cannot look the name up at all (behind a proxy that is the only way out, public names often do not resolve). For that last case
`--allowed-media-domains HOST,HOST` names the hosts the proxy may look up itself. One gap remains through a proxy: the proxy looks the name up again, and a
DNS that gives it another answer than it gave the server is not seen; without a proxy the address that was checked is the address connected to.
`--offline` does not stop these fetches, nor the traces a server sends to a collector (`OTEL_EXPORTER_OTLP_ENDPOINT`): both are the operator's own settings.

## A store on S3

`glyd-store` with an `s3://` store asks S3, or the S3-compatible service `AWS_ENDPOINT_URL_S3` names (MinIO, Ceph, R2), by the same rules as the engine: the
proxy of the store's address, `NO_PROXY`, and the same certificate authorities. A request is signed for the store's host and path, and an https request
goes through a proxy by `CONNECT`, so the signature is the same with a proxy and without. A proxy that inspects TLS reads the request, the access key's id
and the signature with it, and never the secret key, which signs and is not sent. No message holds the secret key, the access key or a proxy's password.

- A store inside the network usually belongs in `NO_PROXY`: `NO_PROXY=minio.corp.example`. A store on this computer (`http://127.0.0.1:9000`) is asked
  directly without it.
- An instance's role is read from the metadata services (169.254.169.254, 169.254.170.2) directly, whatever proxy is named.
- The offline switch does not stop a store's requests: an `s3://` store is where you said the data is, and on a network with no way out it is a server
  of that network.

## A cluster (Starlings)

A cluster has three kinds of traffic, and only one of them is a proxy's:

| Traffic | How it goes | What to set |
| :--- | :--- | :--- |
| Machine to machine (the coordinator and its workers, the stages of one model) | Starlings' own mutual TLS between the addresses the machines joined by, under the cluster's own authority. It is not HTTP, reads no proxy variable and none of the certificate variables, and no company authority is trusted for it. | Nothing. The machines must reach each other's addresses directly: a proxy cannot carry this traffic. |
| A client to the cluster's endpoint, and a machine to the engine it started | Plain http to an address of the cluster or of this computer, never through a proxy, whatever the variables say. | Nothing in `NO_PROXY`. Your own client programs (curl, an SDK) read the proxy variables their own way: for those, put the cluster's addresses or its block in `NO_PROXY` (`NO_PROXY=10.20.0.0/16`). |
| `starlings model resolve` and `fetch` (the model provider, huggingface.co) | Through the proxy of the address, with the certificate authorities of this page, https only, to the hosts Starlings allows and no others. | `HTTPS_PROXY`, and the proxy's authority in `SSL_CERT_FILE` where it inspects TLS. |

The offline switch (`GLYD_OFFLINE=1`, `HF_HUB_OFFLINE=1`) stops the third kind and nothing else: `starlings model resolve` and `fetch` are refused with the
variable's name, `starlings model import` takes files that are on the computer, and the machines of a cluster go on talking to each other and serving. On a
cluster with no way out, set it on every machine and bring the models in with `import`.

The engine a machine runs reads the same variables as `glyd` everywhere else on this page. `HF_ENDPOINT` (a mirror) is the engine's: Starlings asks
huggingface.co and the hosts its downloads redirect to, by its own list.

## What is not here

- A proxy from the system's settings (the Windows proxy settings, a PAC file, WPAD): set the variables.
- Proxy sign-in other than a user and password in the address (NTLM, Kerberos): run a local proxy that signs in (cntlm, px) and name it.
