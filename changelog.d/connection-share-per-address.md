- `glyd serve` gives each client address a share of what it holds: `--max-connections-per-address` (a quarter of the connections by default) and
  `--max-body-bytes-per-address` (256 MiB of the 1 GiB of request bodies); 0 is no share, for a proxy that is every client's one address. One client address
  is an IPv4 address or an IPv6 /64 (`--ipv6-share-prefix`), an IPv4 address mapped into IPv6 being its IPv4 address; the TLS handshakes' share counts
  addresses the same way. The connections are sized from the open-file limit, which is raised to the hard limit at the start and said there; where the
  listener is full the kept connection that has waited longest gives way, keeping its place until it has closed. A request without the key, where its route
  needs one, is refused before its body is read.
