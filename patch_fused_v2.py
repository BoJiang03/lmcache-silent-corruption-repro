"""Fix for LMCache_inprocess ad47085 + LMCache core 6d82647e on vLLM >= 0.31 (fused K/V layout), 2026-12-12.

vLLM's FlashAttention cache is one tensor per layer, logical [NB, NH, BS, 2*HS] (K | V packed per head, physical
NHD [NB, BS, NH, 2*HS]). Core detection maps it to EngineKVFormat.NL_X_NB_BS_NH_CS, a fused format: the CUDA
kernel multi_layer_kv_transfer (csrc/cuda/mem_kernels.cu) then runs with k_or_v_size == 1 and takes
scalars_per_token = key_value.size(3), i.e. it expects a [1, L, T, NH*2*HS] buffer. The in-process default
connector VLLMPagedMemGPUConnectorV2 still hands it KV_2LTD objects [2, L, T, NH*HS] sized from the model
metadata, so the kernel copies only NH*HS elements per token with a token stride of NH*HS instead of NH*2*HS:
store reads the wrong half-tokens into the K plane (V plane stays zero) and load writes back only the first half
of every engine block. No error is raised.

Fix (V2 only, the default connector): for fused-packed formats, pass the kernel a [1, L, T, 2*D] view of the same
contiguous buffer (byte size is identical). Same-layout round trips become exact. The stored chunk is then the
packed per-head K|V row, i.e. KV_2LTD in name only (a consumer that reads K and V planes, e.g. blending or a
different-layout engine, would still misread it; the proper upstream fix is a K/V-splitting kernel path or
sizing objects from the detected format)."""
import sys

p = sys.argv[1]
s = open(p).read()
start = s.index("class VLLMPagedMemGPUConnectorV2(")
end = s.index("class VLLMPagedMemGPUConnectorV3(")
c = s[start:end]


def sub(old, new, count):
    global c
    assert c.count(old) == count, (old, c.count(old))
    c = c.replace(old, new)


sub("""        self.engine_kv_format, kv_caches = normalize_kv_and_discover_format(
            kv_caches, EngineType.VLLM, layout_hints=self.layout_hints
        )
""", """        self.engine_kv_format, kv_caches = normalize_kv_and_discover_format(
            kv_caches, EngineType.VLLM, layout_hints=self.layout_hints
        )
        # Fused K/V formats (vLLM [NB, BS, NH, 2*HS]) are moved by the kernel as
        # kv_size == 1 rows of NH*2*HS; see _kernel_buf.
        # First Party
        from lmcache.v1.common.kv_format.specs import get_spec_class

        self._fused_packed = get_spec_class(self.engine_kv_format).is_fused_packed
""", 1)
sub("""    @_lmcache_nvtx_annotate
    def to_gpu(self""", """    def _kernel_buf(self, t: torch.Tensor) -> torch.Tensor:
        \"\"\"[2, L, T, D] -> [1, L, T, 2*D] view for fused K/V formats (same bytes).\"\"\"
        if getattr(self, "_fused_packed", False) and t.shape[0] == 2:
            return t.view(1, t.shape[1], t.shape[2], 2 * t.shape[3])
        return t

    @_lmcache_nvtx_annotate
    def to_gpu(self""", 1)
sub("""            memory_obj.tensor,
            kv_cache_pointers,""", """            self._kernel_buf(memory_obj.tensor),
            kv_cache_pointers,""", 1)
sub("""                    memory_obj.tensor,
                    kv_cache_pointers,""", """                    self._kernel_buf(memory_obj.tensor),
                    kv_cache_pointers,""", 1)
sub("""                    tmp_gpu_buffer,
                    kv_cache_pointers,""", """                    self._kernel_buf(tmp_gpu_buffer),
                    kv_cache_pointers,""", 1)
open(p, "w").write(s[:start] + c + s[end:])
print("patched", p)
