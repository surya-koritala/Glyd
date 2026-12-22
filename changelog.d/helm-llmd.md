### Added
- **The Helm chart makes pods for llm-d's router** (`llmd.enabled`): the label its endpoint picker knows them by, the cache's events and their replay, and a NetworkPolicy that lets only the router's pods read those. `deploy/llm-d/router.values.yaml` is the router's half.
- `glyd serve --metrics-no-auth` answers `/metrics` without the API key, for a router or a scraper that sends none; the key guards the rest as before.

### Fixed
- The Helm chart's default image was 0.40.0's; it is this release's, and a check holds the two together.
- `glyd_cache_config_info` said the number of slots as the cache's blocks where a model's sequences are slots (4, for a cache of 2,048 blocks), so a router that sizes its index of a server's cache by it kept 4 blocks of each: it says the blocks.
