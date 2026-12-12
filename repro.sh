#!/usr/bin/env bash
# Reproduce LMCache (in-process connector) bugs on vLLM 0.35, without any checker.
# Each run starts one engine and sends each of two ~9k-token prompts twice, with a different request in between
# (greedy, 64 tokens, logprobs), and compares
# request 2 (served from a cache) with request 1 (computed). The control serves request 2 from vLLM's own GPU
# prefix cache instead of LMCache; with LMCache, vLLM's prefix cache is off so a hit can only come from LMCache.
#
#   GPU=0 ./repro.sh fused    # Qwen3-8B: control, LMCache (corrupts), LMCache + fused-layout fix
#   GPU=0 ./repro.sh gemma    # gemma-4-31B-it: control, LMCache (corrupts; no fix yet)
#   GPU=0 ./repro.sh crash    # unmodified image: engine dies on the first decode step
#
# Needs the images from build_images.sh and one 80+ GB GPU (gemma: ~62 GB weights + 24 GiB cache).
# env: HF_HUB_CACHE (host HF hub cache, default ~/.cache/huggingface/hub; models download there if missing),
#      HF_TOKEN (gated models), HF_HUB_OFFLINE=1 (models already cached), TAG (image tag prefix, default lmcache-repro/vllm035:6d82647e),
#      PORT (default 18990), OUT (default ./out/<case>), DOCKER_ARGS (extra docker run args, e.g. labels)
set -euo pipefail
CASE=${1:?usage: repro.sh fused|gemma|crash}
: "${GPU:?set GPU to one GPU index}"
HERE=$(cd "$(dirname "$0")" && pwd)
HUB=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
TAG=${TAG:-lmcache-repro/vllm035:6d82647e}
PORT=${PORT:-18990}
OUT=${OUT:-$HERE/out/$CASE}
NAME=lmcache-repro-$$
read -ra dargs <<< "${DOCKER_ARGS:-}"
mkdir -p "$OUT"
trap 'docker rm -f $NAME >/dev/null 2>&1 || true' EXIT

QWEN=(Qwen/Qwen3-8B b968826d9c46dd6066d109eabc6255188de91218 8589934592)
GEMMA=(google/gemma-4-31B-it 842da3794eaa0b77d5f08bae87a17459d91ff475 25769803776 --language-model-only)

# run <label> <image> <lmcache|prefix> <model> <revision> <gpu cache bytes> [engine args...]
run() {
  local label=$1 image=$2 mode=$3 model=$4 rev=$5 kv=$6; shift 6
  local cache=(--enable-prefix-caching)
  [ "$mode" = lmcache ] && cache=(--no-enable-prefix-caching
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}')
  echo "== $label: $image, request 2 from ${mode/prefix/vLLM GPU prefix cache}"
  docker run -d --init --name $NAME --gpus "\"device=$GPU\"" --ipc host -p $PORT:8000 "${dargs[@]}" \
    -v "$HUB:/hf" -e HF_HUB_CACHE=/hf ${HF_TOKEN:+-e HF_TOKEN} ${HF_HUB_OFFLINE:+-e HF_HUB_OFFLINE} -e PYTHONHASHSEED=0 \
    -e LMCACHE_CHUNK_SIZE=256 -e LMCACHE_LOCAL_CPU=True -e LMCACHE_MAX_LOCAL_CPU_SIZE=40 \
    "$image" "$model" --revision "$rev" --served-model-name m --port 8000 --max-model-len 16384 \
    --max-logprobs 5 --kv-cache-memory-bytes "$kv" "${cache[@]}" "$@" >/dev/null
  local ok=0
  for _ in $(seq 360); do
    curl -sf localhost:$PORT/v1/models >/dev/null && { ok=1; break; }
    [ "$(docker inspect -f '{{.State.Running}}' $NAME)" = true ] || break
    sleep 5
  done
  if [ $ok = 1 ]; then
    python3 "$HERE/client.py" $PORT "$label" "$OUT/$label.json" || true
  else
    echo "   engine did not start"
  fi
  sleep 2
  docker logs $NAME > "$OUT/$label.log" 2>&1 || true
  grep -E "LMCache hit tokens: [0-9]+, need to load|Unable to determine preemption" "$OUT/$label.log" \
    | tail -6 | sed 's/^.*\(LMCache hit tokens\|AttributeError\)/   \1/' | cut -c1-160 || true
  docker rm -f $NAME >/dev/null
}

case $CASE in
  fused)
    run control      $TAG-p2 prefix  "${QWEN[@]}"
    run lmcache      $TAG-p1 lmcache "${QWEN[@]}"
    run lmcache-fix  $TAG-p2 lmcache "${QWEN[@]}" ;;
  gemma)
    run control      $TAG-p2 prefix  "${GEMMA[@]}"
    run lmcache      $TAG-p2 lmcache "${GEMMA[@]}" ;;
  crash)
    run unmodified   $TAG    lmcache "${QWEN[@]}" ;;
  *) echo "unknown case $CASE"; exit 2 ;;
esac
python3 "$HERE/client.py" --summary "$OUT"
