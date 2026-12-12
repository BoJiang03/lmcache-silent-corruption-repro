"""Patch for LMCache_inprocess ad47085 on vLLM 0.35: CachedRequestData has neither resumed_req_ids nor
resumed_from_preemption, because vLLM 0.35 re-sends a resumed (preempted) request in full as a new request
(scheduler.py: "A resumed request is re-sent in full, like a new one"). So a cached request is never a resumed one.
Without this, build_connector_meta raises AttributeError on the first decode step and the engine dies."""
import re, sys
p = sys.argv[1]
s = open(p).read()
old = """            else:
                # This case should not be reached with supported vLLM versions.
                # Raising an error is safer than assuming not preempted.
                raise AttributeError("""
new = """            elif not hasattr(cached_reqs, "resumed_req_ids"):
                # vLLM >= 0.35: resumed requests are re-sent as new requests
                preempted = False
            else:
                raise AttributeError("""
assert s.count(old) == 1, "pattern not found"
open(p, "w").write(s.replace(old, new))
print("patched", p)
