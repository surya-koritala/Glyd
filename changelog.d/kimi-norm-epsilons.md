- Kimi's delta attention's output norm is described at the config's `rms_norm_eps`, as the release's own model file builds it and as the GPU already
  ran it; the description and the CPU reference held 1e-5 whatever the config said. The release's is 1e-5, so nothing it computes moves.
- Kimi's latent attention norms its two latents at 1e-6 because the release's own model file builds them with the norm class's default, not with
  `rms_norm_eps`; the value is now one named constant with that reason beside it, and a test holds it on a config whose `rms_norm_eps` differs.
