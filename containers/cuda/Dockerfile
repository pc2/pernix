FROM nvidia/cuda:12.9.2-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        ninja-build \
        pkg-config \
        python3 \
        python3-venv \
    && python3 -m venv /opt/pernix-meson \
    && /opt/pernix-meson/bin/pip install --no-cache-dir 'meson==1.6.1' \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/pernix-meson/bin:${PATH}"
WORKDIR /workspace

CMD ["/bin/bash"]
