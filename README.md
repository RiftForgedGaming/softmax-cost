# softmax-cost

Two small measurements of what softmax costs on one laptop GPU, with the code to repeat them:

1. **The output layer.** We tried to make it cheaper with a short-list variant, SRN. It needs far fewer multiplications, and **it was
   slower than ordinary softmax**: it took 7.2 to 7.9 times as long (unoptimised PyTorch, V = 8,192, d = 384, K = 64). Its probabilities add up to 1
   over all the classes, but they aren't the ones softmax would give.
2. **Attention.** A plain, unoptimised version of causal softmax attention, written out step by step, took 3.1 times as long as
   PyTorch's fused kernel in float32, and 7.9 times as long in bfloat16. This compares two ways of running the same formula. It
   doesn't time softmax on its own.

We're publishing the first one because it didn't work: the multiplication count says it should win, and the clock says it doesn't.

## The variant: SRN

A language model's output layer takes a hidden vector `h` (width `d`) and scores all `V` classes with it, which costs `V x d`
multiplications. SRN scores every class with a much narrower layer (width `d'`), then corrects only the `K` best with the full width:

    q = softmax(s)                    s = the narrow scores, all V classes
    S = the K classes with the largest s
    p_i = q_i g(r_i) / Z   for i in S          r_i = h . w_i, the full-width score
    p_i = q_i / Z          otherwise
    Z   = 1 + sum over S of q_i (g(r_i) - 1)

`g` is `exp`, or `pow2`, a piecewise-linear stand-in for `2^x`.

**Z is exact apart from rounding, not an estimate.** Outside S nothing changes, so those classes add up to `1 - sum over S of q_i`. Inside S they add up
to `sum over S of q_i g(r_i)`. Add the two and you get Z. So `p` adds up to 1 over all `V` classes, whichever classes
are in S. It's SRN's own distribution, not softmax's.

It still reads all `V` classes, only more narrowly. That lowers the constant, not the order of the cost.

| V = 8,192, d = 384, d' = 32, K = 64 | Multiplications per row |
|---|---|
| Softmax, `V x d` | 3,145,728 |
| SRN, `V x d' + K x d` (and `d' x d` for the projection) | 299,008 |

The count covers the forward matrix products only. It leaves out the backward pass, the softmax or log-sum step and choosing S. The
times below include all of them.

**This isn't claimed as new.** It's close to adaptive softmax, SVD-softmax and short-list output layers. We haven't done a literature
search.

## Results

NVIDIA GeForce RTX 4060 Laptop GPU, torch 2.14.1+cu130, 2026-12-19, run with `--duty 0.75`. Random inputs, no model. Each figure is the middle of three runs' medians, with the lowest and highest run in brackets.

**Output layer, forward and backward** (bfloat16 autocast, 8,192 classes, 30 repetitions):

| | 2,048 rows, ms | Against softmax | 8,192 rows, ms | Against softmax |
|---|---|---|---|---|
| Softmax | 4.55 (4.54 to 4.57) | 1 | 16.10 (16.04 to 16.14) | 1 |
| SRN, K = 0 | 7.30 (7.28 to 7.31) | 1.60x | 28.16 (28.14 to 28.25) | 1.75x |
| SRN, K = 8 | 26.82 (26.74 to 26.83) | 5.89x | 105.25 (105.16 to 105.30) | 6.54x |
| SRN, K = 64 | 32.56 (32.47 to 32.59) | 7.15x | 126.65 (126.55 to 126.70) | 7.87x |

Even `K = 0`, with nothing corrected, is slower than softmax. Choosing S with a strict tie rule is a large part of the cost at
`K = 64`. Timed on its own at 8,192 rows it takes 45.5 ms, against 126.7 ms for the whole forward and backward pass. No gradient goes
through the choice, so it has no backward pass of its own. A plain `topk` takes 6.8 ms, but doesn't promise which of two equal
scores it picks. Switching to it would not be enough to catch up.

**Attention, forward and backward** (batch 8, 6 heads of width 64, context 512, dropout 0.1, 24 calls, 50 repetitions):

| Input and output format | Written out, ms | Fused kernel, ms | Written out against fused |
|---|---|---|---|
| float32 | 176.9 (176.8 to 177.0) | 56.4 (56.3 to 56.6) | 3.1x |
| bfloat16 | 182.7 (182.4 to 183.1) | 23.2 (23.0 to 23.3) | 7.9x |

- **float32:** both versions take and return float32, and the written-out one computes in it throughout.
- **bfloat16:** the written-out version casts `q` and `k` up, so its scores, softmax and dropout are float32. It then casts the weights back, and
  the multiply by `v` is bfloat16. The fused kernel takes and returns bfloat16; what it uses inside is PyTorch's choice.
- **Not timed:** building the causal mask. The written-out version is handed a finished one.
- **Same formula:** in float32 with dropout off, the two outputs differ by at most 0.0000022. We didn't compare the bfloat16 outputs or
  the gradients. With dropout on, as timed, each version draws its own random mask.

The full numbers, including the time of each part, are in [`results/`](results).

## Limits

- One laptop GPU and one set of shapes. The three runs followed each other with no cool-down, apart from the short pauses `--duty 0.75`
  adds. Other hardware may give other ratios.
- We didn't optimise SRN beyond what's here. A custom kernel might change the result.
- **Larger vocabularies weren't measured.** The full-width product is a bigger share of the work there, so SRN could do better. We
  make no claim either way. `--classes` and `--width` let you try.
- This repository measures time, not quality. In our own short training runs at this size, a network using SRN also learned worse than
  one using softmax. Those runs aren't included, so you can't check that here.
- Random inputs stand in for real hidden vectors.
- The written-out attention wasn't tuned. A better one might narrow the gap.

## Run it

Python 3.10 or newer and PyTorch. The tests run on the CPU; the benchmarks need a CUDA GPU.

    pip install -r requirements.txt
    python tests/test_srn.py
    python bench_output_layer.py --out results/my_gpu_output_layer.json
    python bench_attention.py --out results/my_gpu_attention.json

The tests check that the probabilities sum to 1, that the fast path matches a plain reference in loss and in gradients, that SRN
becomes ordinary softmax when the small scores are uniform and it corrects every class, that the gradient of `pow2` matches finite
differences, and that ties are broken the same way every time.

## Related

[rust-softmax](https://github.com/RiftForgedGaming/rust-softmax): ordinary softmax in plain Rust, with a C interface.

## Licence

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 RiftForged Development Corp.
Contributions need a sign-off: see [CONTRIBUTING.md](CONTRIBUTING.md).
