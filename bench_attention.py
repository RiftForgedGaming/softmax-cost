# SPDX-FileCopyrightText: 2026 RiftForged Development Corp
# SPDX-License-Identifier: Apache-2.0
"""Times causal softmax attention written out step by step against PyTorch's fused kernel, forward and backward, on random inputs.

    python bench_attention.py --out results/my_gpu_attention.json

No model and no data are loaded. "Written out" is a plain, unoptimised version: one PyTorch call per step of the formula. This compares
code paths. It doesn't time softmax on its own.

Four cases, named by the format of the inputs and output:
  written_out_bfloat16   bfloat16 in and out; q and k are cast to float32, so the scores, softmax and dropout are float32; the
                         weights are cast back, and the multiply by v is bfloat16
  written_out_float32    float32 throughout
  fused_bfloat16         bfloat16 in and out; what the kernel uses inside is PyTorch's choice
  fused_float32          float32 in and out

The written-out version is handed a finished causal mask, so building the mask isn't timed."""
import argparse
import math
import time

import torch
import torch.nn.functional as F

from bench_common import Timer, refuse_existing, write


def written_out(q, k, v, dropout, blocked):
    s = q.float() @ k.float().transpose(-2, -1)
    w = torch.softmax((s / math.sqrt(q.shape[-1])).masked_fill(blocked, float("-inf")), dim=-1)
    return F.dropout(w, dropout, True).to(v.dtype) @ v


def fused(q, k, v, dropout, _blocked):
    return F.scaled_dot_product_attention(q, k, v, dropout_p=dropout, is_causal=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="a new JSON file")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--head-width", type=int, default=64)
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--calls", type=int, default=24, help="calls per repetition (default: 6 layers x 4 micro-batches)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--duty", type=float, default=1.0, help="share of the time the GPU may be busy")
    a = ap.parse_args()
    refuse_existing(a.out)
    timer = Timer(a.reps, a.warmup, a.duty)
    torch.manual_seed(1)
    dev = torch.device("cuda")
    shape = (a.batch, a.heads, a.context, a.head_width)
    blocked = torch.ones(a.context, a.context, dtype=torch.bool, device=dev).triu(1)

    def case(fn, dtype):
        def f():
            parts = []
            for _ in range(a.calls):
                q, k, v = (torch.randn(shape, device=dev, dtype=dtype, requires_grad=True) for _ in range(3))
                g = torch.randn(shape, device=dev, dtype=dtype)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(q, k, v, a.dropout, blocked).backward(g)
                torch.cuda.synchronize()
                parts.append(time.perf_counter() - t0)
            return parts
        return f

    with torch.no_grad():                                                  # the same function, up to rounding
        q, k, v = (torch.randn(shape, device=dev) for _ in range(3))
        diff = float((written_out(q, k, v, 0.0, blocked) - fused(q, k, v, 0.0, blocked)).abs().max())
    write(a.out, {"what": "causal softmax attention, random inputs, forward and backward, time per repetition of all calls",
                  "batch": a.batch, "heads": a.heads, "head_width": a.head_width, "context": a.context, "calls": a.calls,
                  "dropout": a.dropout, "reps": a.reps, "warmup": a.warmup, "duty": a.duty,
                  "largest_output_difference_float32_no_dropout": diff,
                  "written_out_bfloat16": timer("written_out_bfloat16", case(written_out, torch.bfloat16)),
                  "written_out_float32": timer("written_out_float32", case(written_out, torch.float32)),
                  "fused_bfloat16": timer("fused_bfloat16", case(fused, torch.bfloat16)),
                  "fused_float32": timer("fused_float32", case(fused, torch.float32))})


if __name__ == "__main__":
    main()
