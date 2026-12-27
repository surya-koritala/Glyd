### Added

- Builds with AMD's kernels (`GLYD_HIP=1` or `also`) need no ROCm on the computer: `glyd run`, `glyd serve` and `glyd backend fetch` bring AMD's runtime from the
  release where a GPU of AMD's is here and the system has none. It is checked against the SHA-256 in the program, and no administrator rights are needed
  ([AMD's runtime](docs/backends.md#amds-runtime)).
- Kernels for the Radeon RX 6000 series (`rocm-rdna2`).
- `glyd doctor` says why an AMD GPU is not used, with the command that mends it. `install.sh` recognises an AMD GPU, and takes the engine for it where the release has its
  kernels. No release has them yet.

### Changed

- The GPU of two compute units inside a desktop Ryzen is not used unless `GLYD_BACKEND` or `HIP_VISIBLE_DEVICES` names it: the processor is faster.
