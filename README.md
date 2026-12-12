# LMCache serves wrong cache contents on vLLM 0.35, silently

Two silent cache-corruption bugs in LMCache's in-process connector on vLLM 0.35, with a self-contained
reproduction. On a cache hit LMCache logs a normal hit and raises no error, but the bytes it writes back into
vLLM's cache differ from what vLLM computed, and the model's output changes.

Both bugs were first reported by a black-box cache correctness checker that compares, inside vLLM, every cache
block attention reads with the block as it was originally computed (the checker is not part of this repository).
This repository reproduces them without the checker: send the same prompt twice and compare the second answer,
served from a cache, with the first.

| # | Bug | Affects | Status |
|---|---|---|---|
| 1 | Fused K/V layout copied as split K/V: half of every token is lost | every standard attention model on vLLM 0.35 (Qwen3, Llama, ...) | fix included (`patch_fused_v2.py`) |
| 2 | One layer shape assumed for all layers | models with mixed layer shapes (gemma-4-31B-it) | open |

## Run it

Needs Docker with GPU access and one GPU with 80+ GB (tested on one H200).

```bash
./build_images.sh                 # vLLM 0.35.0 + LMCache at pinned commits (about 2 min of CUDA compile)
GPU=0 ./repro.sh fused            # bug 1, Qwen3-8B, about 8 min
GPU=0 ./repro.sh gemma            # bug 2, gemma-4-31B-it, about 12 min (downloads 62 GB if not cached)
GPU=0 ./repro.sh crash            # the unmodified image dies on the first decode step
```

`build_images.sh` makes three tags:

| Tag | Contents |
|---|---|
| `lmcache-repro/vllm035:6d82647e` | `vllm/vllm-openai:v0.35.0` + LMCache core + LMCache_inprocess, unmodified |
| `...-p1` | + `patch_preempt.py`: without it the engine crashes on the first decode step, so every run below needs it |
| `...-p2` | + `patch_fused_v2.py`: the fix for bug 1 |

Environment for `repro.sh`: `GPU` (one index), `HF_HUB_CACHE` (host Hugging Face hub cache, default
`~/.cache/huggingface/hub`), `HF_TOKEN` for gated models, `HF_HUB_OFFLINE=1` if the models are already cached,
`DOCKER_ARGS` for extra `docker run` arguments (labels, more mounts), `OUT` for the output directory.

## What a run does

Each run starts one vLLM engine and asks two questions over a ~9k-token prompt, each with its own first line so
the two share no prefix:

- **password**: a long list with one hidden line, `Note: the vault password is mango-4417.`, then "what is the
  vault password?";
- **list**: the same list without the password, then "which item holds exactly 42 marbles?".

For each prompt: request 1 computes it, a different request of the same length runs (as on any busy server),
then request 2 sends the prompt again. Greedy decoding, 64 tokens, logprobs on. For LMCache runs vLLM's own
prefix cache is off (`--no-enable-prefix-caching`), so request 2 can only hit LMCache; LMCache uses its local CPU
backend with 256-token chunks. The control runs on the same image with vLLM's GPU prefix cache instead, to show
how much a correct hit can move the output.

`client.py` prints, per prompt, how many leading output tokens of request 2 equal request 1, the first-token
logprob of both, and the start of both answers.

## Results (one H200, 2026-12-12)

| Model | Request 2 served from | Prompt | Leading tokens equal to request 1 | First-token logprob, req 1 → req 2 | Request 2 starts |
|---|---|---|---|---|---|
| Qwen3-8B | vLLM GPU prefix cache (control) | password | 64/64 | -0.1137 → -0.1104 | ` mango-4417\nOkay, let me try to figure o` |
| Qwen3-8B | vLLM GPU prefix cache (control) | list | 64/64 | -0.0364 → -0.0338 | ` Item 10, green box.\nOkay, let's see. Th` |
| Qwen3-8B | LMCache (+ crash fix only) | password | 10/64 | -0.1137 → -0.1487 | ` mango-4417\nOkay, let's see. The user pr` |
| Qwen3-8B | LMCache (+ crash fix only) | list | 7/64 | -0.0364 → -0.0019 | ` Item 10, green box.\n\nWait, let me check` |
| Qwen3-8B | LMCache + fused-layout fix | password | 64/64 | -0.1137 → -0.1120 | ` mango-4417\nOkay, let me try to figure o` |
| Qwen3-8B | LMCache + fused-layout fix | list | 64/64 | -0.0364 → -0.0319 | ` Item 10, green box.\nOkay, let's see. Th` |
| gemma-4-31B-it | vLLM GPU prefix cache (control) | password | 7/7 | -0.0067 → -0.0076 | ` mango-4417` |
| gemma-4-31B-it | vLLM GPU prefix cache (control) | list | 64/64 | -0.1109 → -0.1115 | ` Item 208, green.\n```\n\n**Wait, I need to` |
| gemma-4-31B-it | LMCache (+ crash fix and fused-layout fix) | password | 7/7 | -0.0067 → -0.0001 | ` mango-4417` |
| gemma-4-31B-it | LMCache (+ crash fix and fused-layout fix) | list | 7/64 | -0.1109 → -0.1111 | ` Item 208, green box.\n```\n\n**Wait, I nee` |

- With a correct cache hit (vLLM's own prefix cache, or LMCache with the bug 1 fix) the 64 output tokens of
  request 2 equal request 1. The small first-token logprob differences come from prefill vs cache-hit kernel
  shapes and change no token.
- With bug 1, request 2 departs from request 1 after 10 and 7 tokens. Qwen3-8B still gives the password and the
  item, then continues differently.
- On gemma-4-31B-it, bug 2 changes the list answer after 7 tokens (`Item 208, green.` becomes `Item 208, green
  box.`). The password question ends after 7 tokens in every run, so it shows no difference there. LMCache logged
  a hit of 8704 of 8867 prompt tokens for each request 2.
- The unmodified image (`repro.sh crash`) answers HTTP 500 on the first request; the engine log has
  `AttributeError: Unable to determine preemption status for request ...` (`results/crash/error.txt`).

This is a short demonstration. The checker's own runs, which locate the wrong blocks rather than their effect on
the output, found 19,657 mismatched blocks for bug 1 on Qwen3-8B (0 with the fix) and 5,660 for bug 2 on
gemma-4-31B-it.

## Bug 1: fused K/V layout

- vLLM 0.35's FlashAttention cache is one tensor per layer with logical shape `[NB, NH, BS, 2*HS]`: the K and V
  of a head sit side by side in the last dimension.
- LMCache core detects this correctly as the fused format `NL_X_NB_BS_NH_CS`, and its copy kernel then moves a
  token as one row of `NH*2*HS` values (`csrc/cuda/mem_kernels.cu:457,475`).
- The in-process default connector `VLLMPagedMemGPUConnectorV2` still hands the kernel a split buffer
  `[2, L, T, NH*HS]`, sized from the model metadata (LMCache_inprocess `metadata.py:109-112`,
  `gpu_connectors.py:425-426`).
- So per token the kernel copies 1024 of 2048 values, with the wrong token stride. Every stored chunk is exactly
  50% zeros; on load, the second half of each 64-token block keeps whatever that GPU block held before. No error,
  a normal hit log.
- MLA models (DeepSeek-V2-Lite) are not affected: there K and V are one plane on both sides.
- Fix (`patch_fused_v2.py`): for fused formats, pass the kernel a `[1, L, T, 2*D]` view of the same buffer. Store
  and load round trips then match byte for byte on all 36 layers of Qwen3-8B.
- Upstream when tested: LMCache_inprocess main was `ad47085`, and none of the 81 newer LMCache core commits touch
  this. `LMCACHE_USE_GPU_CONNECTOR_V3=True` is not a workaround: it crashes on the first store (size 1024 vs 2048).

## Bug 2: mixed layer shapes (gemma-4-31B-it)

- gemma-4-31B has 50 sliding-window layers (16 cache heads of size 256) and 10 global layers (4 cache heads of
  size 512, K = V). vLLM keeps them in two cache groups.
- LMCache logs one shape for all 60 layers, `kv shape: (60, 2, 256, 16, 512)`: the head count of the sliding
  layers with the head size of the global layers. It matches neither kind of layer.
- The checker found wrong blocks in both cache groups (5,660 mismatched blocks in a 10-minute workload).
- The diagnosis comes from LMCache's log; the exact code path and a fix are not done yet.

## Other incompatibilities with vLLM 0.35 (crashes, not silent)

- vLLM 0.35 removed the preemption fields LMCache reads: `AttributeError: Unable to determine preemption status`
  on the first decode step (`repro.sh crash`; fixed by `patch_preempt.py`).
- The layerwise connector's format assertion rejects both MLA and FlashAttention (`gpu_connectors.py:1177`).
- LMCache calls `SpeculativeConfig.use_eagle()`, which vLLM 0.35 removed: speculative decoding fails at startup.
- With a draft model, vLLM registers 64 layers (36 target + 28 draft) and LMCache allocates for 36: the first
  store crashes (`gpu_connectors.py:260`, `could not broadcast (64,) into (36,)`).

## Versions

| Piece | Version |
|---|---|
| vLLM | `vllm/vllm-openai:v0.35.0` (torch 2.14.0+cu132, CUDA 13.2) |
| LMCache core | `6d82647e9a978de6df33b8809a33ea89d98d64c2` (dev, 2026-12-07; the revision LMCache_inprocess pins in `UPSTREAM_REVISION`) |
| LMCache_inprocess | `ad47085138cc38cdb67bffb88234ce8fdda9d8b3` (main, 2026-12-09) |
| Qwen/Qwen3-8B | `b968826d9c46dd6066d109eabc6255188de91218` |
| google/gemma-4-31B-it | `842da3794eaa0b77d5f08bae87a17459d91ff475` |

Build notes: the vLLM image lacks `cusparse.h`/`cusolverDn.h` under `/usr/local/cuda`, so the build points
`CPATH` at torch's own CUDA wheels; LMCache core is installed with `--no-deps` (every dependency is already in the
image); the image's bundled lmcache 0.5.7.post1 is removed first.

`results/` holds the raw output of the runs above (`client.py` JSON per run: tokens, logprobs, text).
