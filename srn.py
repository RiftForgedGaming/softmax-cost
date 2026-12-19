# SPDX-FileCopyrightText: 2026 RiftForged Development Corp
# SPDX-License-Identifier: Apache-2.0
"""A short-list residual output layer (SRN, "sparse-residual normaliser"): probabilities over V classes that sum to exactly 1 in
exact arithmetic, with the full-width dot products limited to K of them. They are SRN's own probabilities, not ordinary softmax's.

Per row (h is the hidden vector, d wide; V classes):
  s_i  = u . e_i + b_i,  u = P h           small scores; P is d' x d, e is V x d', b is V.  q = softmax(s)
  S    = the K classes with the largest s, ties to the lower id (no gradient through the choice)
  r_i  = h . w_i for i in S                w_i is the full-width row of class i
  p_i  = q_i g(r_i) / Z for i in S,  q_i / Z otherwise
  Z    = 1 + sum over S of q_i (g(r_i) - 1)                      which is exactly the sum of q_i g(r_i) over all V
  loss = -log q_y - [y in S] log g(r_y) + log Z

g is exp, or pow2(x) = 2^floor(x) (1 + x - floor(x)). Both are positive and equal 1 at 0, which is all the formula needs.

K = 0 leaves the small scores alone (Z = 1). K >= V corrects every class; with e = 0 and b = 0 that is ordinary softmax.

`loss_sum` is the fast path. `dense_logp` is the slow reference the tests compare it with.
"""
import math

import torch
import torch.nn.functional as F

IGNORE = -100                   # targets with this value are left out of the loss
ID_SPAN = 1 << 20               # support_ids packs the class id into 20 bits, so V <= 2^20
LN2 = math.log(2.0)


def log_g(r: torch.Tensor, g: str) -> torch.Tensor:
    """log g(r). For pow2 the gradient is 1 / (1 + fraction), the right-hand derivative at whole numbers."""
    if g == "exp":
        return r
    if g == "pow2":
        fl = torch.floor(r)
        return fl * LN2 + torch.log1p(r - fl)
    raise ValueError(f"g must be 'exp' or 'pow2', not {g!r}")


def support_ids(s: torch.Tensor, K: int) -> torch.Tensor:
    """The K largest scores of every row of s ([N, V]), ties to the lower id. Returns [N, K] ids, each row ascending and distinct.

    The float's bits are mapped to an int32 in the same order, then packed with the id into one int64 key. The keys are strictly
    ordered, so the chosen set doesn't depend on how topk breaks ties. NaN is not handled."""
    N, V = s.shape
    if V > ID_SPAN:
        raise ValueError(f"V = {V}; support_ids handles at most {ID_SPAN} classes")
    if K >= V:
        return torch.arange(V, device=s.device, dtype=torch.int64).expand(N, V)
    if K <= 0:
        return torch.empty(N, 0, device=s.device, dtype=torch.int64)
    x = (s.detach().float() + 0.0).contiguous()
    bits = x.view(torch.int32)
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    ids = torch.arange(V, device=s.device, dtype=torch.int64)
    comp = key.to(torch.int64) * ID_SPAN + (ID_SPAN - 1 - ids)
    top = comp.topk(K, dim=-1, sorted=False).indices
    return top.sort(dim=-1).values


def small_scores(h, P, e, b) -> torch.Tensor:
    """s = (P h) . e_i + b_i as float32, [N, V]. The two products follow the caller's autocast setting."""
    return ((h @ P.t()) @ e.t()).float() + b.float()


def loss_sum(h, W, P, e, b, y, K: int, g: str = "exp"):
    """Summed cross-entropy of p against targets y, in nats.

    h [N, d], W [V, d], P [d', d], e [V, d'], b [V], y [N]. Returns (loss, number of targets inside S, number of targets)."""
    V = e.shape[0]
    valid = y != IGNORE
    ys = torch.where(valid, y, torch.zeros_like(y))
    s = small_scores(h, P, e, b)
    lse_all = torch.logsumexp(s, dim=-1)
    logq_y = s.gather(1, ys[:, None]).squeeze(1) - lse_all
    if K <= 0:
        loss_n = -logq_y
        in_s = torch.zeros_like(valid)
    else:
        if K >= V:
            r = (h @ W.t()).float()
            lg = log_g(r, g)
            terms = (s - lse_all[:, None]) + lg
            lg_y = lg.gather(1, ys[:, None]).squeeze(1)
            in_s = torch.ones_like(valid)
        else:                                            # only K full-width rows are read
            idx = support_ids(s, K)
            W_S = F.embedding(idx, W)
            r = torch.bmm(W_S, h[:, :, None]).squeeze(-1).float()
            logq_S = s.gather(1, idx) - lse_all[:, None]
            lg = log_g(r, g)
            logq_out = torch.logsumexp(s.scatter(1, idx, float("-inf")), dim=-1) - lse_all
            terms = torch.cat([logq_out[:, None], logq_S + lg], dim=1)      # log Z without computing 1 - q(S)
            hit = idx == ys[:, None]
            lg_y = (lg * hit).sum(-1)
            in_s = hit.any(-1)
        loss_n = -logq_y - lg_y + torch.logsumexp(terms, dim=-1)
    total = (loss_n * valid).sum().float()
    return total, (in_s & valid).sum().float(), valid.sum().float()


def dense_logp(h, W, P, e, b, K: int, g: str = "exp") -> torch.Tensor:
    """Reference: log p for all V classes, [N, V], as one ordinary log-softmax of s + [i in S] log g(r)."""
    s = small_scores(h, P, e, b)
    if K <= 0:
        return torch.log_softmax(s, dim=-1)
    member = torch.zeros_like(s, dtype=torch.bool).scatter_(1, support_ids(s, K), True)
    r = (h @ W.t()).float()
    return torch.log_softmax(s + torch.where(member, log_g(r, g), torch.zeros_like(r)), dim=-1)
