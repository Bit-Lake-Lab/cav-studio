# syntax=docker/dockerfile:1
#
# CavStudio agent with the PyTorch engine on NVIDIA GPUs: the agent plus
# Python and PyTorch's CUDA wheels, on NVIDIA's CUDA base image. The wheels
# bring their own CUDA libraries; the host brings the driver through the
# NVIDIA Container Toolkit. Build context: the repository root.
#
#   docker build -f docker/agent-cuda.Dockerfile -t cav-studio-agent-cuda .
#   docker run -d --gpus all -e CAV_STUDIO_SERVER=http://<control>:7700 \
#       -e CAV_STUDIO_CODE=XXXX-XXXX -v cav-agent-gpu:/var/lib/cav-studio-agent \
#       cav-studio-agent-cuda
#
# The defaults (CUDA 13.2, torch's cu132 wheels) need an NVIDIA driver for
# CUDA 13 (R580 or newer). For an older driver build with CUDA 12:
#
#   docker build -f docker/agent-cuda.Dockerfile \
#       --build-arg CUDA_BASE=nvidia/cuda:12.6.3-base-ubuntu24.04 \
#       --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 \
#       -t cav-studio-agent-cuda .
#
# Same entrypoint, user, volume and variables as agent.Dockerfile, plus
# CAV_STUDIO_PYTHON (the venv's Python).

ARG CUDA_BASE=nvidia/cuda:13.2.1-base-ubuntu24.04

FROM rust:1-bookworm AS build
WORKDIR /src/rust
COPY rust/ /src/rust/
COPY torch/cav_studio_torch/ /src/torch/cav_studio_torch/
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/src/rust/target,sharing=locked \
    cargo build --release --locked -p cav-studio-agent \
    && install -m 0755 target/release/cav-studio-agent /usr/local/bin/cav-studio-agent

FROM ${CUDA_BASE}
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu132
ARG TORCH_VERSION=
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates python3 python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --user-group --home-dir /var/lib/cav-studio-agent \
        --create-home --shell /usr/sbin/nologin cavstudio
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    python3 -m venv /opt/torch-venv \
    && /opt/torch-venv/bin/pip install --index-url "$TORCH_INDEX" "torch${TORCH_VERSION:+==$TORCH_VERSION}" \
    && /opt/torch-venv/bin/pip install numpy safetensors
COPY --from=build /usr/local/bin/cav-studio-agent /usr/local/bin/cav-studio-agent
ENV CAV_STUDIO_DATA_DIR=/var/lib/cav-studio-agent \
    CAV_STUDIO_PYTHON=/opt/torch-venv/bin/python \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    RUST_LOG=info
USER cavstudio
WORKDIR /var/lib/cav-studio-agent
VOLUME ["/var/lib/cav-studio-agent"]
ENTRYPOINT ["cav-studio-agent"]
