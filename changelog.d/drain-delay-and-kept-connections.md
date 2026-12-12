- `--drain-delay SECS` on `glyd serve` and `glyd service`: on SIGTERM `/ready` answers 503 for that long while every request is still served, then the drain
  begins. From then on every answer says `Connection: close`, and kept connections that wait for a next request are closed when the drain begins, so a client
  reconnects to a ready replica instead of meeting 503.
- `GET /health_generate` is no longer counted as a request in flight, so a deep probe does not keep an autoscaler's in-flight signal above 0.
