- `glyd serve` and `glyd service` serve HTTPS on their own port: `--tls-cert FILE --tls-key FILE` (PEM; TLS 1.2 and 1.3), every route on the one listener.
  `--tls-client-ca FILE` checks the clients' certificates against an authority, `--tls-client-auth required` (the default with an authority) or `optional`.
  A renewed certificate is loaded on SIGHUP or when the files change, with no restart: new connections get it, open ones and their streams keep theirs.
  An expired certificate, one not valid yet, or a key that is not the certificate's stops the start with the file's name and what is wrong. The flags have
  environment forms and config-file keys (`tls_cert`, `tls_key`, `tls_client_ca`, `tls_client_auth`).
