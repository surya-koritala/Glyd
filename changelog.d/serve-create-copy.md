- `glyd serve` answers `POST /api/create` and `POST /api/copy`, which were 501: a variant over the model it runs is kept in the
  model store, as `glyd create` and `glyd cp` keep one and as `glyd service` answers the same requests. The two write the store, so
  they are held as the service's are: from this computer's own address, with the account's secret in `X-Glyd-Auth` (403 without
  it; the API key does not stand in for it). A variant over another model is 404 with what makes it. The server goes on serving
  what it was started with; `glyd serve NAME` or the service runs the variant.
