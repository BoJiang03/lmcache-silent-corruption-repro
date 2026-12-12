#!/usr/bin/env bash
# Build the three images used by repro.sh:
#   $TAG       vLLM 0.35.0 + LMCache core + LMCache_inprocess, unmodified
#   $TAG-p1    + patch_preempt.py   (crash fix; without it the engine dies on the first decode step)
#   $TAG-p2    + patch_fused_v2.py  (fix for the fused K/V layout corruption)
# env: WORK (checkout dir, default ./build), TAG (default lmcache-repro/vllm035:6d82647e),
#      DOCKER_BUILD_ARGS (extra docker build args, e.g. labels)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/build}
TAG=${TAG:-lmcache-repro/vllm035:6d82647e}
CORE=6d82647e9a978de6df33b8809a33ea89d98d64c2       # LMCache dev, 2026-12-07 (= LMCache_inprocess/UPSTREAM_REVISION)
INPROC=ad47085138cc38cdb67bffb88234ce8fdda9d8b3     # LMCache_inprocess main, 2026-12-09
read -ra extra <<< "${DOCKER_BUILD_ARGS:-}"
mkdir -p "$WORK"
for r in LMCache:$CORE LMCache_inprocess:$INPROC; do
  repo=${r%%:*} rev=${r##*:}
  [ -d "$WORK/$repo" ] || git clone -q "https://github.com/LMCache/$repo" "$WORK/$repo"
  git -C "$WORK/$repo" fetch -q origin && git -C "$WORK/$repo" checkout -q "$rev"
done
DOCKER_BUILDKIT=1 docker build -f "$HERE/Dockerfile" "${extra[@]}" \
  --build-arg LMCACHE_COMMIT=$CORE --build-arg LMCACHE_INPROCESS_COMMIT=$INPROC -t "$TAG" "$WORK"
docker build -f "$HERE/Dockerfile.p1" "${extra[@]}" --build-arg BASE="$TAG" -t "$TAG-p1" "$HERE"
docker build -f "$HERE/Dockerfile.p2" "${extra[@]}" --build-arg BASE="$TAG-p1" -t "$TAG-p2" "$HERE"
docker images | grep -F "${TAG%%:*}"
