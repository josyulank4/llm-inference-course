"""Lesson 23 DEMO: quantize and measure the damage.

Precision is a serving lever: fewer weight bytes read per decode
step, more HBM left for KV cache, faster prefill -- and a quality
price that is not uniform across workloads. This lab measures the
ladder bf16 / fp8 / int8 / int4 on speed, memory, and retained
quality per workload kind. Deterministic, offline, stdlib only.

Usage:
    python3 -m lesson23.quantlab --show
    python3 -m lesson23.quantlab
"""
import sys

import servecommon as S

BATCH = 32
CTX = 1800
# Extra quality loss at low precision for reasoning-heavy kinds:
# long chains amplify small per-token errors.
SENSITIVITY = {"agent": 2.2, "code": 1.8, "rag": 1.3, "summary": 1.1,
               "chat": 1.0, "support": 0.9, "extract": 0.7,
               "voice": 0.8}


def quality(precision, kind):
    loss = (1 - S.QUALITY[precision]) * SENSITIVITY[kind]
    return 1 - loss


def measure():
    rows = {}
    for prec in ("bf16", "fp8", "int8", "int4"):
        step_ms = S.decode_step_s(BATCH, CTX, prec) * 1000
        kv_gb = S.GPU_HBM_GB - S.WEIGHT_GB[prec] - 7.0
        rows[prec] = {
            "weights_gb": S.WEIGHT_GB[prec],
            "kv_gb": kv_gb,
            "kv_tokens": int(kv_gb * 1e9 / S.KV_BYTES_PER_TOKEN),
            "step_ms": step_ms,
            "decode_tok_s": BATCH / (step_ms / 1000),
            "prefill_tok_s": S.prefill_tok_s(prec),
            "quality_worst": min(quality(prec, k) for k in S.KINDS),
            "quality_agent": quality(prec, "agent"),
            "quality_extract": quality(prec, "extract"),
        }
    return rows


def show():
    print("=== THE LADDER, AS SET ===")
    print("batch %d, ctx %d, HBM %.0f GB, reserve 7 GB"
          % (BATCH, CTX, S.GPU_HBM_GB))
    for prec in ("bf16", "fp8", "int8", "int4"):
        print("%-5s weights %5.1f GB  base quality %.3f"
              % (prec, S.WEIGHT_GB[prec], S.QUALITY[prec]))


def main():
    if "--show" in sys.argv:
        show()
        return
    rows = measure()
    print("=== QUANTIZATION, MEASURED ===")
    print("%-6s %8s %9s %9s %10s %9s %9s" % ("prec", "weights",
          "KV tokens", "step ms", "decode t/s", "qual agent",
          "qual extr"))
    for prec, r in rows.items():
        print("%-6s %7.1fG %9d %9.1f %10.0f %9.3f %9.3f" % (
            prec, r["weights_gb"], r["kv_tokens"], r["step_ms"],
            r["decode_tok_s"], r["quality_agent"],
            r["quality_extract"]))
    print()
    print("FP8 buys most of the speed for a rounding error of "
          "quality; INT4 doubles KV room again and bills the "
          "reasoning workloads for it.")
    print("quantlab demo complete")


if __name__ == "__main__":
    main()
