"""Send each prompt twice (greedy) with a different request in between, record both answers; or summarize a case
directory (--summary DIR)."""
import json
import os
import sys
import urllib.request

COLOURS = ["red", "blue", "green", "amber"]
ITEMS = [f"Item {i}: the {COLOURS[i % 4]} box holds {i * 7 % 101} marbles." for i in range(600)]
PASSWORD = "mango-4417"
NEEDLE = ITEMS[:37] + [f"Note: the vault password is {PASSWORD}."] + ITEMS[37:]
# Each prompt starts with its own line, so the two share no prefix: a request 1 is never served from the cache of
# the other prompt.
PROMPTS = {
    # one hidden fact, then a question about it: easy to judge right or wrong
    "password": "Vault inventory.\n" + " ".join(NEEDLE)
                + "\nQuestion: what is the vault password? Answer with the password only.\nAnswer:",
    # a lookup over the whole list: the answer depends on many cached tokens
    "list": "Warehouse list.\n" + " ".join(ITEMS)
            + "\nQuestion: which item holds exactly 42 marbles, and what colour is its box? Answer briefly.\nAnswer:",
}
# a different request of the same length, sent between the two copies, as on any busy server: it takes over the
# GPU blocks request 1 freed, so whatever a cache hit leaves unwritten shows someone else's data
OTHER = " ".join(f"Row {i}: the {COLOURS[(i + 1) % 4]} crate holds {i * 13 % 97} apples." for i in range(600))


def ask(port, prompt):
    body = {"model": "m", "prompt": prompt, "max_tokens": 64, "temperature": 0, "logprobs": 5,
            "skip_special_tokens": False}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    c = json.load(urllib.request.urlopen(req, timeout=600))
    ch = c["choices"][0]
    return {"text": ch["text"], "lp": ch["logprobs"]["token_logprobs"], "tokens": ch["logprobs"]["tokens"],
            "prompt_tokens": c["usage"]["prompt_tokens"]}


def same_prefix(a, b):
    n = 0
    for x, y in zip(a["tokens"], b["tokens"]):
        if x != y:
            break
        n += 1
    return n


def line(name, a, b):
    lp = f"{a['lp'][0]:.4f} -> {b['lp'][0]:.4f}"
    same = f"{same_prefix(a, b)}/{len(a['tokens'])}"
    return f"{name:<9} {same:<12} {lp:<20} {a['text'][:40]!r} | {b['text'][:40]!r}"


def record(port, label, path):
    out = {"label": label, "prompts": {}}
    try:
        for name, prompt in PROMPTS.items():
            r1 = ask(port, prompt)
            ask(port, OTHER)
            out["prompts"][name] = {"req1": r1, "req2": ask(port, prompt)}
    except Exception as e:  # e.g. the engine died
        out["error"] = f"{type(e).__name__}: {e}"
    json.dump(out, open(path, "w"), indent=1)
    for name, r in out["prompts"].items():
        print("  ", line(name, r["req1"], r["req2"]))
    if "error" in out:
        print("   request failed:", out["error"][:120])


def summary(d):
    print(f"\n{'run':<12} {'prompt':<9} {'same tokens':<12} {'first-token logprob':<20} request 1 | request 2")
    for f in sorted(os.listdir(d)):
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(d, f)))
        for name, p in r["prompts"].items():
            print(f"{r['label']:<12} {line(name, p['req1'], p['req2'])}")
        if "error" in r:
            print(f"{r['label']:<12} request failed: {r['error'][:90]}")


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary(sys.argv[2])
    else:
        record(sys.argv[1], sys.argv[2], sys.argv[3])
