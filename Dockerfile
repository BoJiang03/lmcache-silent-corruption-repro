# vLLM 0.35.0 + LMCache core (upstream dev) + LMCache_inprocess (in-process
# LMCacheConnectorV1 engine, split out of LMCache core in LMCache#6254).
#
# Build context: a directory holding ./LMCache and ./LMCache_inprocess checkouts
# (see build.sh). The vLLM image already ships nvcc 13.2 and torch 2.14.0+cu132,
# so LMCache's CUDA extensions are compiled in place against that torch.

ARG BASE_IMAGE=vllm/vllm-openai:v0.35.0
FROM ${BASE_IMAGE}

ARG LMCACHE_VERSION=0.6.1.dev0
ARG LMCACHE_INPROCESS_VERSION=0.6.1.dev0
ARG TORCH_CUDA_ARCH_LIST="9.0 10.0"
ARG MAX_JOBS=32
ARG LMCACHE_COMMIT=unknown
ARG LMCACHE_INPROCESS_COMMIT=unknown

ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=${MAX_JOBS} \
    NVCC_THREADS=4 \
    LMCACHE_CUDA_MAJOR=13 \
    CPATH=/usr/local/lib/python3.14/dist-packages/nvidia/cu13/include
# ^ the vLLM image has nvcc + cudart/cublas headers under /usr/local/cuda but
#   not cusparse.h/cusolverDn.h (pulled in by ATen/cuda/CUDAContextLight.h);
#   torch's own nvidia-*-cu13 wheels ship them, at the exact runtime versions.

COPY LMCache /opt/src/LMCache
COPY LMCache_inprocess /opt/src/LMCache_inprocess

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# 1. drop the image-bundled lmcache 0.5.7.post1 (it still ships the old
#    in-tree adapter files, which would overlap with lmcache_inprocess)
# 2. build deps (grpcio-tools generates the gRPC stubs at build time)
# 3. build LMCache core with its CUDA ops (lmcache.cuda_ops) against the image's
#    torch (--no-build-isolation keeps torch 2.14.0+cu132). --no-deps: every
#    runtime dep is already in the vLLM image; resolving them would only
#    downgrade opentelemetry-* (core pins <=1.40 at this revision, relaxed later
#    on dev) and google-api-core under vLLM.
# 4. install the pure-Python in-process package without deps
# 5. fail the build if lmcache.cuda_ops does not dlopen (LMCache otherwise
#    silently falls back to slow torch copies)
RUN pip uninstall -y lmcache && \
    uv pip install --system -r /opt/src/LMCache/requirements/build.txt && \
    cd /opt/src/LMCache && \
    SETUPTOOLS_SCM_PRETEND_VERSION=${LMCACHE_VERSION} \
      uv pip install --system --no-build-isolation --no-deps -v . 2>&1 | tail -60 && \
    cd /opt/src/LMCache_inprocess && \
    SETUPTOOLS_SCM_PRETEND_VERSION=${LMCACHE_INPROCESS_VERSION} \
      uv pip install --system --no-build-isolation --no-deps . && \
    cd / && python3 /opt/src/LMCache/.github/scripts/assert_native_ops.py lmcache.cuda_ops && \
    python3 /opt/src/LMCache/.github/scripts/assert_native_ops.py lmcache.lmcache_native && \
    printf 'lmcache=%s\nlmcache_inprocess=%s\n' "${LMCACHE_COMMIT}" "${LMCACHE_INPROCESS_COMMIT}" > /opt/src/COMMITS

LABEL repro.lmcache.commit=${LMCACHE_COMMIT} \
      repro.lmcache_inprocess.commit=${LMCACHE_INPROCESS_COMMIT}

WORKDIR /vllm-workspace
ENTRYPOINT ["vllm", "serve"]
