# SPDX-FileCopyrightText: 2026 RiftForged Development Corp
# SPDX-License-Identifier: Apache-2.0
"""Checks that SRN's fast path gives normalised probabilities, and the same loss and gradients as a slow reference. Runs on the CPU in seconds: python tests/test_srn.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch

import srn

N, V, D, DP, K = 64, 256, 32, 8, 16


def case(seed=0):
    """Inputs where the correction matters: the largest |r| is 8, and half the targets are the top class."""
    gen = torch.Generator().manual_seed(seed)
    h, W = torch.randn(N, D, generator=gen), torch.randn(V, D, generator=gen)
    W *= 8.0 / float((h @ W.t()).abs().max())
    P, e = torch.randn(DP, D, generator=gen) * 0.3, torch.randn(V, DP, generator=gen)
    b, y = torch.randn(V, generator=gen) * 0.5, torch.randint(0, V, (N,), generator=gen)
    y[::2] = srn.small_scores(h, P, e, b).argmax(-1)[::2]
    return h, W, P, e, b, y


def reference_loss(h, W, P, e, b, y, k, g):
    return -srn.dense_logp(h, W, P, e, b, k, g).gather(1, y[:, None]).sum()


def rel(a, b):
    return abs(float(a) - float(b)) / abs(float(b))


def test_arithmetic_of_Z():
    """Plain arithmetic on four numbers: the short sum for Z equals the full sum, 25/16."""
    q, g = [1 / 2, 1 / 4, 1 / 8, 1 / 8], [2, 1, 3 / 2, 1]
    short = 1 + q[0] * (g[0] - 1) + q[2] * (g[2] - 1)
    assert short == sum(a * b for a, b in zip(q, g)) == 25 / 16
    assert abs(sum(a * b / short for a, b in zip(q, g)) - 1) < 1e-15


def test_probabilities_sum_to_one_and_fast_path_agrees_on_every_class():
    h, W, P, e, b, _ = case()
    for g in ("exp", "pow2"):
        logp = srn.dense_logp(h, W, P, e, b, K, g)
        assert float((logp.exp().sum(-1) - 1).abs().max()) < 1e-5
        for c in range(0, V, 17):
            y = torch.full((N,), c)
            assert rel(srn.loss_sum(h, W, P, e, b, y, K, g)[0], -logp[:, c].sum()) < 1e-5


def test_all_classes_with_uniform_small_scores_is_softmax():
    h, W, P, e, b, y = case()
    ours = srn.loss_sum(h, W, P, e * 0, b * 0, y, V)[0]
    assert rel(ours, torch.nn.functional.cross_entropy(h @ W.t(), y, reduction="sum")) < 1e-6


def test_no_short_list_is_softmax_of_the_small_scores():
    h, W, P, e, b, y = case()
    want = torch.nn.functional.cross_entropy(srn.small_scores(h, P, e, b), y, reduction="sum")
    assert rel(srn.loss_sum(h, W, P, e, b, y, 0)[0], want) < 1e-6


def test_fast_path_matches_reference_in_loss_and_gradient():
    for g in ("exp", "pow2"):
        grads = []
        losses = []
        for fn in (lambda *t: srn.loss_sum(*t, K, g)[0], lambda *t: reference_loss(*t, K, g)):
            h, W, P, e, b, y = case()
            params = [t.requires_grad_(True) for t in (h, W, P, e, b)]
            loss = fn(*params, y)
            grads.append(torch.autograd.grad(loss, params))
            losses.append(loss.detach())
        assert rel(*losses) < 1e-6
        for fast, ref in zip(*grads):
            assert float((fast - ref).abs().max() / ref.abs().max()) < 1e-5


def test_both_kinds_of_target_are_covered():
    h, W, P, e, b, y = case()
    _, inside, total = srn.loss_sum(h, W, P, e, b, y, K)
    assert 0 < float(inside) < float(total) == N


def test_ignored_targets_are_left_out():
    h, W, P, e, b, y = case()
    masked = y.clone()
    masked[10:] = srn.IGNORE
    full = srn.loss_sum(h[:10], W, P, e, b, y[:10], K)
    part = srn.loss_sum(h, W, P, e, b, masked, K)
    assert rel(part[0], full[0]) < 1e-6 and float(part[2]) == 10


def test_short_list_ties_go_to_the_lower_id():
    gen = torch.Generator().manual_seed(3)
    s = torch.randint(-3, 4, (200, 50), generator=gen).float()
    s = torch.cat([torch.where((s == 0) & (torch.rand(s.shape, generator=gen) < 0.5), torch.tensor(-0.0), s), torch.zeros(1, 50)])
    for k in (1, 7, 49, 50):
        for row, got in zip(s.tolist(), srn.support_ids(s, k).tolist()):
            assert got == sorted(sorted(range(50), key=lambda i: (-row[i], i))[:k])


def test_pow2_is_exact_and_continuous_at_whole_numbers():
    n = torch.arange(-3, 7, dtype=torch.float64)
    at = srn.log_g(n, "pow2")
    assert float((at - n * srn.LN2).abs().max()) < 1e-12
    for eps in (-1e-9, 1e-9):
        assert float((srn.log_g(n + eps, "pow2") - at).abs().max()) < 1e-8


def test_pow2_gradient_matches_finite_differences():
    """Central differences between whole numbers, where the function is smooth; the right-hand difference at whole numbers."""
    eps = 1e-6
    x = torch.arange(-4, 4, dtype=torch.float64)[:, None] + torch.linspace(0.05, 0.95, 19, dtype=torch.float64)
    for at, lo, hi in ((x, x - eps, x + eps), (x[:, 0].floor(), x[:, 0].floor(), x[:, 0].floor() + eps)):
        at = at.clone().requires_grad_(True)
        grad, = torch.autograd.grad(srn.log_g(at, "pow2").sum(), at)
        assert float((grad - (srn.log_g(hi, "pow2") - srn.log_g(lo, "pow2")) / (hi - lo)).abs().max()) < 2e-6


if __name__ == "__main__":
    tests = [(k, f) for k, f in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for name, f in tests:
        try:
            f()
            print("ok  ", name)
        except Exception as err:
            failed += 1
            print("FAIL", name, type(err).__name__, err)
    print(f"{len(tests) - failed}/{len(tests)} passed, torch {torch.__version__}")
    sys.exit(1 if failed else 0)
