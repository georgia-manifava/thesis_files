# syntax=docker/dockerfile:1

ARG CUDA_VERSION=12.8.1
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu24.04 AS build

SHELL ["/bin/bash", "-c"]

WORKDIR /accel-sim

ENV CUDA_INSTALL_PATH=/usr/local/cuda
ENV PTXAS_CUDA_INSTALL_PATH=/usr/local/cuda
ENV BOOST_ROOT=/usr/include/boost
ENV PATH=/usr/local/cuda/bin:/venv/bin:$PATH
ENV GPUAPPS_ROOT=/accel-sim/gpu-app-collection

RUN apt-get update && apt-get install -y \
    wget build-essential xutils-dev bison zlib1g-dev libzstd-dev flex bc \
    libglu1-mesa-dev git g++ libssl-dev libxml2-dev libboost-all-dev \
    vim python3-setuptools python3-pip python3-venv cmake \
    libfreeimage3 libfreeimage-dev freeglut3-dev pkg-config \
    python3-doc python3-tk python3.12-venv python3.12-doc \
    binfmt-support psmisc apt-utils gdb curl bash-completion \
    gcc-14 g++-14 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create and activate a virtual environment, venv is needed because of PEP 668
RUN python3 -m venv /venv
ENV PATH="/venv/bin:$PATH"
RUN pip install --upgrade pip
RUN pip install pyyaml plotly psutil

# Accel-Sim framework
RUN git clone --recurse-submodules \
    https://github.com/accel-sim/accel-sim-framework.git \
    /accel-sim/accel-sim-framework

WORKDIR /accel-sim/accel-sim-framework

# gpu-app-collection
RUN git clone --recurse-submodules \
    https://github.com/accel-sim/gpu-app-collection.git \
    /accel-sim/gpu-app-collection

WORKDIR /accel-sim/gpu-app-collection

RUN sed -i 's/__nv_atomic_load_n(ptr_, __NV_ATOMIC_RELAXED)/*(volatile Storage *)ptr_/g' \
      src/cuda/cutlass-bench/include/cutlass/subbyte_reference.h

# autocomplete
RUN echo "source /usr/share/bash-completion/completions/git" >> ~/.bashrc

# Install fzf
RUN git clone --depth 1 \
    https://github.com/junegunn/fzf.git ~/.fzf && \
    ~/.fzf/install --all

# Get Nsight Systems
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends gnupg wget \
    && mkdir -p /etc/apt/keyrings

RUN wget -qO - \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub \
    | gpg --dearmor \
    | tee /usr/share/keyrings/nvidia-devtools-keyring.gpg > /dev/null

RUN echo "deb [signed-by=/usr/share/keyrings/nvidia-devtools-keyring.gpg] \
    http://developer.download.nvidia.com/devtools/repos/ubuntu2404/amd64 /" \
    | tee /etc/apt/sources.list.d/nvidia-devtools.list

RUN apt-get update \
    && apt-get install -y --no-install-recommends nsight-systems-cli

# llama.cpp
ARG LLAMA_REF=master
ARG BUILD_JOBS=2
ARG CUDA_ARCHITECTURES=70

WORKDIR /src
RUN git clone --depth 1 --single-branch --branch "${LLAMA_REF}" \
    https://github.com/ggml-org/llama.cpp.git /src/llama.cpp

WORKDIR /src/llama.cpp
COPY native/one-gpu-op.patch /tmp/one-gpu-op.patch
COPY native/ggml-one-gpu-op.h ggml/src/ggml-one-gpu-op.h

RUN git apply --check /tmp/one-gpu-op.patch \
    && git apply /tmp/one-gpu-op.patch

RUN cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
        -DBUILD_SHARED_LIBS=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_CUDA=ON \
        -DGGML_CUDA_GRAPHS=OFF \
        -DGGML_CUDA_FA=OFF \
        -DLLAMA_OPENSSL=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
    && cmake --build build --parallel "${BUILD_JOBS}" \
    && cmake --install build \
    && mkdir -p /usr/local/share/llama.cpp \
    && git rev-parse HEAD > /usr/local/share/llama.cpp/revision.txt

# Final image
FROM nvidia/cuda:${CUDA_VERSION}-cudnn-devel-ubuntu24.04 AS runtime

SHELL ["/bin/bash", "-c"]

ENV CUDA_INSTALL_PATH=/usr/local/cuda
ENV PTXAS_CUDA_INSTALL_PATH=/usr/local/cuda
ENV BOOST_ROOT=/usr/include/boost
ENV PATH=/usr/local/cuda/bin:/venv/bin:$PATH
ENV GPUAPPS_ROOT=/accel-sim/gpu-app-collection

RUN apt-get update && apt-get install -y \
    ca-certificates wget libgomp1 libssl3t64 libstdc++6 \
    git cmake build-essential python3 python3-pip python3-venv \
    bison flex xutils-dev bc \
    zlib1g-dev libzstd-dev libssl-dev libxml2-dev libboost-all-dev \
    libglu1-mesa-dev libfreeimage3 libfreeimage-dev freeglut3-dev \
    libgl1-mesa-dev \
    libx11-dev libxext-dev libxfixes-dev libxi-dev libxmu-dev \
    pkg-config \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /venv
ENV PATH="/venv/bin:$PATH"
RUN pip install --upgrade pip \
    && pip install pyyaml plotly psutil

COPY --from=build /usr/local/bin/ /usr/local/bin/
COPY --from=build /usr/local/lib/ /usr/local/lib/
COPY --from=build /usr/local/include/ /usr/local/include/
COPY --from=build /usr/local/share/llama.cpp/ /usr/local/share/llama.cpp/

COPY --from=build /accel-sim/accel-sim-framework/ /accel-sim/accel-sim-framework/
COPY --from=build /accel-sim/gpu-app-collection/ /accel-sim/gpu-app-collection/

# LLM model
COPY Llama-3.2-1B-Instruct-Q4_K_M.gguf /models/Llama-3.2-1B-Instruct-Q4_K_M.gguf

COPY run_llm.sh /usr/local/bin/run_llm.sh
RUN chmod +x /usr/local/bin/run_llm.sh

RUN ldconfig

WORKDIR /models
CMD ["bash"]
