# SPDX-FileCopyrightText: 2026 RiftForged Development Corp
# SPDX-License-Identifier: Apache-2.0
"""What the two benchmarks share: a synchronised timer, and a result file that is never overwritten."""
import json
import os
import statistics
import sys
import time

import torch


class Timer:
    def __init__(self, reps: int, warmup: int, duty: float):
        if reps < 1 or warmup < 0 or not 0.0 < duty <= 1.0:
            raise SystemExit("need --reps >= 1, --warmup >= 0 and 0 < --duty <= 1")
        self.reps, self.warmup, self.duty = reps, warmup, duty

    def __call__(self, name: str, fn) -> dict:
        """Milliseconds of fn(), GPU-synchronised, after the warm-up calls. If fn returns a list, its entries are times
        in seconds and their sum is used instead. --duty below 1 sleeps between calls to keep a small machine cool; sleeps aren't timed."""
        rows = []
        for i in range(self.reps + self.warmup):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            result = fn()
            torch.cuda.synchronize()
            total = time.perf_counter() - t0
            if i >= self.warmup:
                rows.append(sum(result) if isinstance(result, list) else total)
            if (i + 1) % 10 == 0 or i + 1 == self.reps + self.warmup:
                print(f"{name}: {i + 1}/{self.reps + self.warmup}", file=sys.stderr, flush=True)
            del result
            if self.duty < 1.0:
                time.sleep(total * (1.0 / self.duty - 1.0))
        ms = [t * 1e3 for t in rows]
        return {"median_ms": round(statistics.median(ms), 3), "min_ms": round(min(ms), 3), "max_ms": round(max(ms), 3)}


def refuse_existing(path: str):
    if os.path.exists(path):
        raise SystemExit(f"{path} already exists; results are never overwritten")
    if not torch.cuda.is_available():
        raise SystemExit("this benchmark times a CUDA GPU, and none is available")


def write(path: str, doc: dict):
    doc = {**doc, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
        f.write("\n")
    print(json.dumps(doc, indent=1))
