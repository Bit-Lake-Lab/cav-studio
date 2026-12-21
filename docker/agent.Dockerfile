# syntax=docker/dockerfile:1
#
# CavStudio agent image: the agent preinstalled (native engine). Build
# context: the repository root (the agent embeds torch/cav_studio_torch).
#
#   docker build -f docker/agent.Dockerfile -t cav-studio-agent .
#   docker run -d -e CAV_STUDIO_SERVER=http://<control>:7700 \
#       -e CAV_STUDIO_CODE=XXXX-XXXX -v cav-agent:/var/lib/cav-studio-agent cav-studio-agent
#
# With no command and both variables set, the agent joins once (credentials
# stay in the volume) and then trains.

FROM rust:1-bookworm AS build
WORKDIR /src/rust
COPY rust/ /src/rust/
COPY torch/cav_studio_torch/ /src/torch/cav_studio_torch/
# The image's own toolchain builds it; rust-toolchain.toml is left out by
# agent.Dockerfile.dockerignore so rustup does not download another one.
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/src/rust/target,sharing=locked \
    cargo build --release --locked -p cav-studio-agent \
    && install -m 0755 target/release/cav-studio-agent /usr/local/bin/cav-studio-agent

FROM debian:bookworm-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --user-group --home-dir /var/lib/cav-studio-agent \
        --create-home --shell /usr/sbin/nologin cavstudio
COPY --from=build /usr/local/bin/cav-studio-agent /usr/local/bin/cav-studio-agent
ENV CAV_STUDIO_DATA_DIR=/var/lib/cav-studio-agent \
    RUST_LOG=info
USER cavstudio
WORKDIR /var/lib/cav-studio-agent
VOLUME ["/var/lib/cav-studio-agent"]
ENTRYPOINT ["cav-studio-agent"]
