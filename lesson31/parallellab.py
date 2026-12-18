"""Lesson 31 DEMO: split the model, pay the tax.

Tensor parallelism shards weights and KV across GPUs but pays an
all-reduce in every layer of every step; pipeline parallelism pays a
bubble. This lab prices both taxes against the latency they buy.
Deterministic, offline, standard library only.

Usage:
    python3 -m lesson31.parallellab --show
    python3 -m lesson31.parallellab
"""
import sys

import servecommon as S

BATCH = 32
CTX = 1800
HIDDEN = 5120
LINK_GBPS = 400.0     # NVLink-class fabric, per GPU pair effective
PCIE_GBPS = 32.0      # the fabric you actually get on cheap nodes


def tp_step_ms(tp, link_gbps=LINK_GBPS):
    """Decode step under tensor parallelism."""
    shard_bytes = (S.WEIGHT_GB["fp8"] * 1e9
                   + BATCH * CTX * S.KV_BYTES_PER_TOKEN) / tp
    compute_ms = shard_bytes / S.GPU_BW_BPS * 1000
    if tp == 1:
        return compute_ms, 0.0
    # two all-reduces per layer, ring factor 2*(tp-1)/tp
    msg_bytes = BATCH * HIDDEN * 2
    ring = 2 * (tp - 1) / tp
    comm_ms = (2 * S.LAYERS * ring * msg_bytes
               / (link_gbps * 1e9) * 1000)
    return compute_ms + comm_ms, comm_ms


def pp_efficiency(stages, microbatches):
    """Pipeline bubble: idle fraction (p-1)/(m+p-1)."""
    return microbatches / (microbatches + stages - 1)


def measure():
    rows = {}
    for tp in (1, 2, 4, 8):
        step, comm = tp_step_ms(tp)
        step_pcie, _ = tp_step_ms(tp, PCIE_GBPS)
        rows[tp] = {
            "step_ms": step,
            "comm_ms": comm,
            "comm_share": comm / step if step else 0,
            "tok_s": BATCH / (step / 1000),
            "tok_s_per_gpu": BATCH / (step / 1000) / tp,
            "step_pcie_ms": step_pcie,
        }
    rows["pp"] = {(p, m): pp_efficiency(p, m)
                  for p in (2, 4) for m in (4, 8, 16, 32)}
    return rows


def show():
    print("=== THE SPLIT, AS SET ===")
    print("batch %d, ctx %d, hidden %d, layers %d"
          % (BATCH, CTX, HIDDEN, S.LAYERS))
    print("fabric %.0f GB/s NVLink-class, %.0f GB/s PCIe"
          % (LINK_GBPS, PCIE_GBPS))


def main():
    if "--show" in sys.argv:
        show()
        return
    rows = measure()
    print("=== TENSOR PARALLELISM, MEASURED ===")
    print("%-5s %9s %9s %10s %12s %11s" % ("TP", "step ms",
          "comm ms", "comm share", "tok/s", "tok/s/GPU"))
    for tp in (1, 2, 4, 8):
        r = rows[tp]
        print("%-5d %9.2f %9.2f %10.3f %12.0f %11.0f" % (
            tp, r["step_ms"], r["comm_ms"], r["comm_share"],
            r["tok_s"], r["tok_s_per_gpu"]))
    print("same split over PCIe: TP4 step %.1f ms, TP8 step %.1f ms"
          % (rows[4]["step_pcie_ms"], rows[8]["step_pcie_ms"]))
    print()
    print("=== PIPELINE BUBBLE, MEASURED ===")
    for (p, m), eff in sorted(rows["pp"].items()):
        print("stages %d microbatches %2d  efficiency %.3f" % (p, m, eff))
    print()
    print("Parallelism buys latency and memory headroom; it never "
          "buys throughput per dollar. The fabric decides the tax.")
    print("parallellab demo complete")


if __name__ == "__main__":
    main()
