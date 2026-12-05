FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

# Avoid interactive prompts during apt package installation
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies, C++20 build tools, Python 3, and utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    make \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create working directory
WORKDIR /workspace/gpuhive

# Copy codebase into container
COPY . /workspace/gpuhive

# Upgrade pip and install core dependencies
RUN python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel && \
    python3 -m pip install --no-cache-dir \
        pytest \
        "numpy>=1.24.0" \
        "gymnasium>=0.29.0" \
        "jinja2>=3.1.0" \
        "requests>=2.28.0" \
        "aioquic>=1.0.0" \
        "nvidia-ml-py>=12.0" \
        matplotlib \
        torch

# Pre-compile the native execution engine (libgpuhive_exec.so)
RUN bash gpuhive-runtime/scripts/build_runtime.sh && \
    test -f gpuhive-runtime/lib/libgpuhive_exec.so

# Install GPUHive planes into the environment
RUN python3 -m pip install --no-cache-dir --no-build-isolation -e ./gpuhive-rl -e ./gpuhive-runtime

# Configure Python path
ENV PYTHONPATH="/workspace/gpuhive/gpuhive-rl/src:/workspace/gpuhive/gpuhive-runtime/src:${PYTHONPATH}"

# Make entrypoint script executable
RUN chmod +x /workspace/gpuhive/docker/entrypoint.sh

# Expose ports for Operations Dashboard (8080) and RL Training Studio (8081)
EXPOSE 8080
EXPOSE 8081

# Default entrypoint and command
ENTRYPOINT ["/workspace/gpuhive/docker/entrypoint.sh"]
CMD ["dashboard"]
