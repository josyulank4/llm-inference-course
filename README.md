# LLM Inference in Production — companion code

Working code for the Udemy course **LLM Inference in Production** by
Naveen Kumar Josyula. Standard-library Python only, fully offline,
deterministic: run anything today or next month and the numbers match.

## The frozen workload

`servecommon.py` holds the course exam: 96 traffic windows (8 workload
kinds x 12 — chat, RAG, agent, code, summary, support, extraction,
voice), split golden 64 / held-back 32, frozen by SHA-256 fingerprint.
The simulator is an honest analytic stand-in, not a GPU benchmark:
prefill is compute-bound, decode is memory-bound, queueing follows an
M/M/1-style waiting factor, and every constant is declared in the open.

Through-line, measured on the golden set: the naive server (static
batching, bf16, no prefix cache, fixed 8-GPU fleet) attains SLO on
0.415 of requests at $1.45 per million output tokens; the engineered
stack (continuous batching, paged KV + prefix cache, FP8, speculative
decoding, routing/admission, autoscaling) attains 0.991 at $0.32.

## Hands-on checkpoints

Every DEMO lesson has two tags: `lXX-start` (the honest starting
ground — the lesson module does not exist yet) and `lXX-finish` (the
module exactly as typed on screen). Check out a start tag, watch the
import fail, build the module with the video, then run:

    python3 validate.py
    python3 -m lessonXX.<module>

`validate.py` pins every number the narration claims. If it prints
OVERALL: PASS, your checkout matches the course.
