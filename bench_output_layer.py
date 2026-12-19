# SPDX-FileCopyrightText: 2026 RiftForged Development Corp
# SPDX-License-Identifier: Apache-2.0
"""Times the output layer alone, forward and backward: ordinary softmax cross-entropy against SRN, on random inputs.

    python bench_output_layer.py --out results/my_gpu_output_layer.json

No model and no data are loaded. bfloat16 autocast, medians, one CUDA GPU."""
import argparse

import torch
import torch.nn.functional as F

import srn
from bench_common import Timer, refuse_existing, write


def run(N, V, d, dp, Ks, timer, dev):
    h = torch.randn(N, d, device=dev).requires_grad_(True)
    W = (torch.randn(V, d, device=dev) * 0.02).requires_grad_(True)
    P = (torch.randn(dp, d, device=dev) * 0.02).requires_grad_(True)
    e = (torch.randn(V, dp, device=dev) * 0.02).requires_grad_(True)
    b = torch.zeros(V, device=dev, requires_grad=True)
    y = torch.randint(0, V, (N,), device=dev)

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16)

    def fwd_bwd(loss_fn):
        def f():
            for t in (h, W, P, e, b):
                t.grad = None
            with amp():
                loss = loss_fn()
            loss.backward()
        return f

    out = {"N": N}
    out["softmax_fwd_bwd"] = timer(f"N {N} softmax", fwd_bwd(lambda: F.cross_entropy((h @ W.t()).float(), y, reduction="sum")))
    for K in Ks:
        out[f"srn_K{K}_fwd_bwd"] = timer(f"N {N} SRN K {K}", fwd_bwd(lambda: srn.loss_sum(h, W, P, e, b, y, K)[0]))

    K = max(Ks)
    with torch.no_grad(), amp():                                           # where the forward time goes, part by part
        s = srn.small_scores(h, P, e, b)
        idx = srn.support_ids(s, K)
        parts = {
            "softmax_dense_product": lambda: (h @ W.t()).float(),
            "small_scores": lambda: srn.small_scores(h, P, e, b),
            "choose_S_with_tie_rule": lambda: srn.support_ids(s, K),
            "choose_S_plain_topk": lambda: s.topk(K, dim=-1, sorted=False),
            "gather_K_rows_and_multiply": lambda: torch.bmm(F.embedding(idx, W), h[:, :, None]),
            "logsumexp_over_V": lambda: torch.logsumexp(s, dim=-1),
            "logsumexp_outside_S": lambda: torch.logsumexp(s.scatter(1, idx, float("-inf")), dim=-1),
        }
        out[f"fwd_parts_K{K}"] = {name: timer(f"N {N} {name}", fn) for name, fn in parts.items()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="a new JSON file")
    ap.add_argument("--rows", type=int, nargs="+", default=[2048, 8192], help="rows (token positions) per call")
    ap.add_argument("--classes", type=int, default=8192, help="V")
    ap.add_argument("--width", type=int, default=384, help="d")
    ap.add_argument("--small-width", type=int, default=32, help="d'")
    ap.add_argument("--K", type=int, nargs="+", default=[0, 8, 64])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--duty", type=float, default=1.0, help="share of the time the GPU may be busy")
    a = ap.parse_args()
    if not 0 < max(a.K) < a.classes or min(a.K) < 0:
        raise SystemExit("--K values must be 0 or more and below --classes, with at least one above 0")
    refuse_existing(a.out)
    timer = Timer(a.reps, a.warmup, a.duty)
    torch.manual_seed(1)
    dev = torch.device("cuda")
    runs = [run(N, a.classes, a.width, a.small_width, a.K, timer, dev) for N in a.rows]
    write(a.out, {"what": "output layer alone, random inputs, bf16 autocast, forward and backward unless named fwd",
                  "V": a.classes, "d": a.width, "d_small": a.small_width, "reps": a.reps, "warmup": a.warmup, "duty": a.duty,
                  "runs": runs})


if __name__ == "__main__":
    main()
