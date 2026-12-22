# Glyd's container images, made from a release's own signed files, never from source (docker/fetch.sh checks each list's Sigstore signature and each
# tarball's sha256 against it, as scripts/install.sh does). Two images, two targets; the build context is this folder:
#
#   docker build -f docker/Dockerfile --target gpu --build-arg GLYD_VERSION=0.37.0 -t glyd docker/        glyd with the engine (glyd run, serve, pull, fit, doctor)
#   docker build -f docker/Dockerfile --target cpu --build-arg GLYD_VERSION=0.37.0 -t glyd:cpu docker/    the compression program alone
#
# The release pipeline (.github/workflows/release.yml, jobs docker and docker-tags) builds both for linux/amd64 and linux/arm64 and pushes them to ghcr.io/surya-koritala/glyd
# (VERSION and latest: the engine's; VERSION-cpu and cpu: the compression program's). Run (docs/guide/src/install.md, Docker):
#
#   docker run --gpus all -p 8000:8000 -e GLYD_API_KEY=KEY -v glyd-cache:/home/glyd/.cache ghcr.io/surya-koritala/glyd serve MODEL --host 0.0.0.0
#
# The engine image is NVIDIA's CUDA 12.9 base image with cuBLAS 12.9 from NVIDIA's apt repository that image sets up (the engine's own kernels are in
# the program; cuBLAS runs long prompts, and the engine runs without it; CUDA 12's cuBLAS loads on every driver the engine takes). NVIDIA_DISABLE_REQUIRE:
# the engine needs driver 535 or newer, not the 575 the base image asks of the host.
# (The base images are pinned by digest: the tag in the comment says which one.)
ARG GLYD_VERSION=0.37.0

FROM debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS fetch
ARG GLYD_VERSION
ARG GLYD_RELEASE_URL=
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates curl > /dev/null && rm -rf /var/lib/apt/lists/*
COPY fetch.sh /fetch.sh
RUN GLYD_VERSION="$GLYD_VERSION" GLYD_RELEASE_URL="$GLYD_RELEASE_URL" sh /fetch.sh

# The compression program alone (glyd FILE -o OUT, glyd-store). Its glyd run, serve and doctor say where the engine is: the gpu image (GLYD_IMAGE=cpu
# tells it that it is in this image; v0.37.0 and earlier name the release script instead).
FROM debian:13-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS cpu
ARG GLYD_VERSION
ENV GLYD_IMAGE=cpu
LABEL org.opencontainers.image.title="glyd (compression program)" \
      org.opencontainers.image.description="Glyd's compression program, from the release's signed tarball" \
      org.opencontainers.image.source="https://github.com/surya-koritala/Glyd" \
      org.opencontainers.image.url="https://getglyd.com" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${GLYD_VERSION}"
COPY --from=fetch /out/cpu/ /usr/local/lib/glyd/
RUN ln -s /usr/local/lib/glyd/glyd /usr/local/lib/glyd/glyd-store /usr/local/bin/ \
 && useradd --create-home --uid 10001 --shell /usr/sbin/nologin glyd
USER glyd
WORKDIR /home/glyd
ENTRYPOINT ["glyd"]
CMD ["--help"]

# glyd with Glyd's engine linked: the default image. `glyd serve` listens on 127.0.0.1 unless told, which is the container's own: --host 0.0.0.0 opens it to
# the published port, and an open address needs GLYD_API_KEY, or --insecure-no-auth where an open server is meant (publish the port on 127.0.0.1 only then).
# Models go under /home/glyd/.cache (the Hub's downloads and the packed copies): keep it on a volume.
# A managed platform runs the image through its entry point, `glyd`: SageMaker's `docker run IMAGE serve` is `glyd serve`, with the model in GLYD_MODEL, the address in
# GLYD_HOST and the platform's port (SAGEMAKER_BIND_TO_PORT, Vertex's AIP_HTTP_PORT, KServe's PORT, else 8080) taken from the environment; a page for each platform is
# in docs/guide/src (sagemaker.md, vertex.md, kserve.md).
FROM nvidia/cuda:12.9.1-base-ubuntu24.04@sha256:29e5e3425e2e0f5a4e97c9fb4695ba4887cd78210a43cf94c3bcafc6ab01c5e6 AS gpu
ARG GLYD_VERSION
LABEL org.opencontainers.image.title="glyd" \
      org.opencontainers.image.description="Glyd: compressed LLM inference (the engine and the compression program), from the release's signed tarballs" \
      org.opencontainers.image.source="https://github.com/surya-koritala/Glyd" \
      org.opencontainers.image.url="https://getglyd.com" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${GLYD_VERSION}"
COPY --from=fetch /out/gpu/ /usr/local/lib/glyd/
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates libcublas-12-9 > /dev/null && rm -rf /var/lib/apt/lists/* && ldconfig \
 && ln -s /usr/local/lib/glyd/glyd /usr/local/lib/glyd/glyd-engine /usr/local/lib/glyd/glyd-store /usr/local/bin/ \
 && useradd --create-home --uid 10001 --shell /usr/sbin/nologin glyd \
 && mkdir -p /home/glyd/.cache && chown glyd:glyd /home/glyd/.cache
ENV NVIDIA_DISABLE_REQUIRE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER glyd
WORKDIR /home/glyd
VOLUME ["/home/glyd/.cache"]
EXPOSE 8000
ENTRYPOINT ["glyd"]
CMD ["--help"]

# The same image on CUDA 13's base, with cuBLAS 13 (`:VERSION-cuda13`), for a platform whose nodes carry CUDA 13's libraries and want them from the image:
# the engine's kernels of both CUDA versions are in the release's tarball, and the driver of the node decides which load. The default image stays CUDA 12.9's.
FROM nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a56200486f71f181cad9310f6fd31b6bb21816ade15fc9c1e1e927a5c1 AS gpu-cuda13
ARG GLYD_VERSION
LABEL org.opencontainers.image.title="glyd" \
      org.opencontainers.image.description="Glyd: compressed LLM inference (the engine and the compression program), from the release's signed tarballs" \
      org.opencontainers.image.source="https://github.com/surya-koritala/Glyd" \
      org.opencontainers.image.url="https://getglyd.com" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${GLYD_VERSION}"
COPY --from=fetch /out/gpu/ /usr/local/lib/glyd/
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends ca-certificates libcublas-13-0 > /dev/null && rm -rf /var/lib/apt/lists/* && ldconfig \
 && ln -s /usr/local/lib/glyd/glyd /usr/local/lib/glyd/glyd-engine /usr/local/lib/glyd/glyd-store /usr/local/bin/ \
 && useradd --create-home --uid 10001 --shell /usr/sbin/nologin glyd \
 && mkdir -p /home/glyd/.cache && chown glyd:glyd /home/glyd/.cache
ENV NVIDIA_DISABLE_REQUIRE=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER glyd
WORKDIR /home/glyd
VOLUME ["/home/glyd/.cache"]
EXPOSE 8000
ENTRYPOINT ["glyd"]
CMD ["--help"]

# glyd for AMD GPUs, with AMD's HIP runtime (7.2.1), which the program opens as it opens NVIDIA's driver; the kernels are in the program. No release has this build yet, and
# no tag of ghcr.io/surya-koritala/glyd is it: the release pipeline builds it by hand (release.yml, job rocm) and gives the folder it was laid out in for the fetch stage.
#
#   docker run --device /dev/kfd --device /dev/dri --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)" -p 8000:8000 -e GLYD_API_KEY=KEY IMAGE serve MODEL --host 0.0.0.0
#
# The host needs the amdgpu driver alone (Linux's own), no ROCm. RCCL, AMD's library between GPUs, is not in the image (1.1 GB): the engine's own copies stand in for it.
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS rocm
ARG GLYD_VERSION
LABEL org.opencontainers.image.title="glyd (AMD GPUs)" \
      org.opencontainers.image.description="Glyd for AMD GPUs: compressed LLM inference (the engine and the compression program)" \
      org.opencontainers.image.source="https://github.com/surya-koritala/Glyd" \
      org.opencontainers.image.url="https://getglyd.com" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${GLYD_VERSION}"
COPY rocm.sh /tmp/rocm.sh
RUN bash /tmp/rocm.sh hip-runtime-amd && rm -rf /tmp/rocm.sh /var/lib/apt/lists/*
COPY --from=fetch /out/rocm/ /usr/local/lib/glyd/
RUN ln -s /usr/local/lib/glyd/glyd /usr/local/lib/glyd/glyd-engine /usr/local/lib/glyd/glyd-store /usr/local/bin/ \
 && useradd --create-home --uid 10001 --shell /usr/sbin/nologin glyd \
 && mkdir -p /home/glyd/.cache && chown glyd:glyd /home/glyd/.cache
USER glyd
WORKDIR /home/glyd
VOLUME ["/home/glyd/.cache"]
EXPOSE 8000
ENTRYPOINT ["glyd"]
CMD ["--help"]
