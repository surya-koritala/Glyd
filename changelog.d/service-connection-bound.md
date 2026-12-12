- `glyd service` bounds the connections it answers at once (1,024, or fewer where the open-file limit is lower), with a share for one client address
  (`--max-connections-per-address`); past either a connection is answered 503 at once and the service goes on. A thread the system will not start no longer
  ends the accept loop: that connection is answered 503 and the next is served. `GET /health` says the connections open, the bound, and whether it is full.
