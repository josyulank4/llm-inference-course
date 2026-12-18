"""Lesson 19 DEMO: page the cache, reuse the prefix.

The KV cache, not compute, caps the batch. Contiguous allocation
reserves max-length for every request; paged allocation (16-token
blocks, like OS virtual memory) reserves what exists, and shared
prefix blocks are stored once. Same memory budget, three allocators.
Deterministic, offline, standard library only.

Usage:
    python3 -m lesson19.kvcache --show
    python3 -m lesson19.kvcache
"""
import random
import sys

import servecommon as S

KV_BUDGET_GB = 60.0     # 80 GB HBM - 13 GB fp8 weights - 7 GB reserve
MAX_LEN = 8192
BLOCK = 16
N_REQUESTS = 4000


def capacity_tokens():
    return int(KV_BUDGET_GB * 1e9 / S.KV_BYTES_PER_TOKEN)


def requests():
    """(prompt, output, shared_prefix_tokens) per request."""
    rng = random.Random(19019)
    kinds = [S.KIND_PROFILE[k] for k in S.KINDS]
    out = []
    for _ in range(N_REQUESTS):
        _r, prompt, gen, _a, _b, pfx = rng.choice(kinds)
        p = max(32, int(rng.gauss(prompt, prompt * 0.45)))
        o = max(8, int(rng.gauss(gen, gen * 0.5)))
        out.append((p, o, int(p * pfx)))
    return out


def admit(allocator):
    """Greedy admission until the token budget is exhausted."""
    budget = capacity_tokens()
    used = 0
    admitted = 0
    shared_pool = 0
    for prompt, gen, shared in requests():
        need = allocator(prompt, gen, shared)
        if allocator is paged_prefix:
            fresh = need - shared
            cost = fresh + max(0, shared - shared_pool)
            shared_pool = max(shared_pool, shared)
        else:
            cost = need
        if used + cost > budget:
            break
        used += cost
        admitted += 1
    return admitted, used


def contiguous(prompt, gen, shared):
    return MAX_LEN


def paged(prompt, gen, shared):
    total = prompt + gen
    return -(-total // BLOCK) * BLOCK


def paged_prefix(prompt, gen, shared):
    return paged(prompt, gen, shared)


def measure():
    rows = {}
    for name, fn in (("contiguous", contiguous), ("paged", paged),
                     ("paged+prefix", paged_prefix)):
        admitted, used = admit(fn)
        rows[name] = {"admitted": admitted,
                      "used_tokens": used,
                      "waste": 1 - used / capacity_tokens()}
    return rows


def show():
    print("=== THE CACHE, AS SET ===")
    print("KV budget %.0f GB, %d bytes/token, capacity %d tokens"
          % (KV_BUDGET_GB, S.KV_BYTES_PER_TOKEN, capacity_tokens()))
    print("max length %d, block %d tokens" % (MAX_LEN, BLOCK))


def main():
    if "--show" in sys.argv:
        show()
        return
    rows = measure()
    print("=== KV ALLOCATION, MEASURED ===")
    print("%-15s %10s %14s" % ("allocator", "admitted", "tokens used"))
    for name, r in rows.items():
        print("%-15s %10d %14d" % (name, r["admitted"], r["used_tokens"]))
    print()
    print("Contiguous reservation admits %d requests; paging admits "
          "%d on the same silicon. The batch limit was never compute."
          % (rows["contiguous"]["admitted"], rows["paged"]["admitted"]))
    print("kvcache demo complete")


if __name__ == "__main__":
    main()
