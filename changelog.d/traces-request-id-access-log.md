- A request's W3C `traceparent` header is now its spans' parent: with traces on, its sequences' `glyd.request` spans are in the caller's trace, under the
  caller's span (a header that is not well formed is not taken).
- Every answer says its request's id in `X-Request-Id`: the client's own where it is 1 to 128 plain characters (letters, digits, `-_.:`), else the server's
  number for the request, which a reply's id carries.
- `glyd serve --access-log` (`GLYD_ACCESS_LOG=1`, `access_log` in the config file) writes a line on the standard error for each request answered: the address,
  the method and path (no query, header or body: no prompt, no key), the status, the time and the id.
