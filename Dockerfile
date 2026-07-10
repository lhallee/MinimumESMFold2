# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04

ARG PYTHON_VERSION=3.12
ARG TORCH_VERSION=2.13.0
ARG TORCHVISION_VERSION=0.28.0
ARG TORCH_CUDA_INDEX=cu130

ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:/usr/local/bin:$PATH \
    PYTHONPATH=/workspace \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_HOME=/workspace/.cache/huggingface \
    TORCH_HOME=/workspace/.cache/torch \
    XDG_CACHE_HOME=/workspace/.cache \
    TOKENIZERS_PARALLELISM=true

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        ninja-build \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-venv && \
    python${PYTHON_VERSION} -m venv /opt/venv && \
    ln -sf /opt/venv/bin/python /usr/local/bin/python && \
    ln -sf /opt/venv/bin/pip /usr/local/bin/pip

WORKDIR /workspace

COPY pyproject.toml README.md ./
COPY minimum_esmfold2 ./minimum_esmfold2
COPY tests ./tests

RUN pip install --upgrade pip setuptools wheel && \
    pip install \
        torch==${TORCH_VERSION} \
        torchvision==${TORCHVISION_VERSION} \
        --index-url https://download.pytorch.org/whl/${TORCH_CUDA_INDEX} && \
    pip install --no-deps \
        git+https://github.com/Biohub/transformers.git@3a8956fb4d4ea16b0ec8e71deef2c2909b6a5cbf && \
    pip install \
        accelerate \
        hf_transfer \
        huggingface_hub \
        numpy \
        pytest \
        safetensors \
        "transformer-engine[pytorch]" && \
    pip install --no-deps -e .

CMD ["bash"]
