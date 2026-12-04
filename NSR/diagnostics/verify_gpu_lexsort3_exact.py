"""Exactness check of ``NSR_Dynamic_Scalable._gpu_lexsort3`` (the GPU lexicographic argsort).

The C layer sorts its ERZ records with this function. A sized packed-key path was added for bounds
that do not fit the fixed 24 + 15 + 24 bit layout (for example ``(u, v, r)`` with more than 2^15
entities), so that the sort keeps two int64 buffers instead of the temporaries of the multi-pass
path. This script checks that every path returns exactly the permutation of the previous
implementation and of the stable CPU reference ``np.lexsort((c, b, a))``:

  Part A  random keys with many ties, for bound combinations that select each path;
  Part B  every call the dynamical model makes while learning its C layer on WN18RR and FB15K-237
          is intercepted and replayed through both implementations.

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/diagnostics/verify_gpu_lexsort3_exact.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))

import NSR_Dynamic_Scalable as D  # noqa: E402
from benchmark_unified_gated import CONFIGS  # noqa: E402
from evaluate import load_dataset  # noqa: E402


def previous_lexsort3(a, b, c, max_a, max_b, max_c):
    """``_gpu_lexsort3`` as it was before the sized packed-key path was added (verbatim)."""
    a64, b64, c64 = a.to(torch.int64), b.to(torch.int64), c.to(torch.int64)
    if max_a <= (1 << 24) and max_b <= (1 << 15) and max_c <= (1 << 24):
        return torch.argsort((a64 << 39) | (b64 << 24) | c64)
    idx = torch.argsort(c64)
    if max_a * max_b <= (1 << 62):
        return idx[torch.argsort(a64[idx] * max_b + b64[idx], stable=True)]
    idx = idx[torch.argsort(b64[idx], stable=True)]
    return idx[torch.argsort(a64[idx], stable=True)]


def path_name(max_a: int, max_b: int, max_c: int) -> str:
    if max_a <= (1 << 24) and max_b <= (1 << 15) and max_c <= (1 << 24):
        return "fixed packed"
    bits = [(m - 1).bit_length() if m > 1 else 0 for m in (max_a, max_b, max_c)]
    return "sized packed" if sum(bits) <= 63 else "multi-pass"


def check(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, max_a: int, max_b: int, max_c: int,
          label: str) -> bool:
    new = D._gpu_lexsort3(a, b, c, max_a, max_b, max_c)
    old = previous_lexsort3(a, b, c, max_a, max_b, max_c)
    ref = torch.as_tensor(np.lexsort((c.cpu().numpy(), b.cpu().numpy(), a.cpu().numpy())),
                          device=a.device)
    same_old = torch.equal(new, old)
    same_ref = torch.equal(new, ref)
    ordered = bool(torch.equal(new.sort().values.long(), torch.arange(new.numel(), device=a.device)))
    ok = same_old and same_ref and ordered
    print(f"  [{'OK' if ok else 'FAIL'}] {label:52s} n={new.numel():>9,} path={path_name(max_a, max_b, max_c):13s} "
          f"== previous: {same_old}  == np.lexsort: {same_ref}", flush=True)
    return ok


def part_a() -> bool:
    print("== Part A: random keys with many ties ==", flush=True)
    rng = np.random.default_rng(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # (max_a, max_b, max_c, n, label): the first three select the sized packed path, the next two the
    # unchanged paths, the last one is too wide for one key.
    cases = [
        (40_559, 40_559, 22, 400_000, "(u, v, r) bounds of WN18RR"),
        (14_505, 14_505, 474, 400_000, "(u, v, r) bounds of FB15K-237"),
        (2_000_000, 2_000_000, 100, 2_000_000, "(u, v, r) bounds of the 20M-edge graph"),
        (16_777_216, 32768, 16_777_216, 200_000, "fixed layout at its exact bounds"),
        (40_559, 22, 40_559, 200_000, "old packed layout (u, r, v)"),
        ((1 << 31) - 1, (1 << 31) - 1, 1, 200_000, "31 + 31 + 0 = 62 bits"),
        ((1 << 31) - 1, (1 << 31) - 1, 3, 200_000, "31 + 31 + 2 = 64 bits"),
    ]
    ok = True
    for max_a, max_b, max_c, n, label in cases:
        # half of the keys come from tiny alphabets (many exact duplicates), half from the full range
        n_small = n // 2
        a = np.concatenate([rng.integers(0, min(max_a, 40), size=n_small), rng.integers(0, max_a, size=n - n_small)])
        b = np.concatenate([rng.integers(0, min(max_b, 40), size=n_small), rng.integers(0, max_b, size=n - n_small)])
        c = np.concatenate([rng.integers(0, min(max_c, 3), size=n_small), rng.integers(0, max_c, size=n - n_small)])
        perm = rng.permutation(n)
        ta, tb, tc = (torch.as_tensor(x[perm].astype(np.int32), device=dev) for x in (a, b, c))
        ok &= check(ta, tb, tc, max_a, max_b, max_c, label)
        del ta, tb, tc
    return ok


def part_b() -> bool:
    print("\n== Part B: the calls made by learn_C_layer on real graphs ==", flush=True)
    real = D._gpu_lexsort3
    calls: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int, torch.Tensor]] = []

    def spy(a, b, c, max_a, max_b, max_c):
        out = real(a, b, c, max_a, max_b, max_c)
        calls.append((a.clone(), b.clone(), c.clone(), int(max_a), int(max_b), int(max_c), out.clone()))
        return out

    ok = True
    for name in ("WN18RR", "FB15K-237"):
        data = load_dataset(name, ROOT / "KINSHIP_1990")
        model = D.NSRDynamicERZC(data["N"], data["M"], D.NSRConfig(**CONFIGS[name]))
        model.encode_triples(data["train"])
        model.learn_WRR_hebbian(seed=42)
        calls.clear()
        D._gpu_lexsort3 = spy
        try:
            model.learn_C_layer(seed=42, reset=True)
        finally:
            D._gpu_lexsort3 = real
        print(f"  {name}: {len(calls)} sort call(s) intercepted", flush=True)
        for i, (a, b, c, max_a, max_b, max_c, out) in enumerate(calls):
            old = previous_lexsort3(a, b, c, max_a, max_b, max_c)
            same = torch.equal(out, old)
            ok &= same
            print(f"  [{'OK' if same else 'FAIL'}] call {i}: n={a.numel():,} bounds=({max_a}, {max_b}, {max_c}) "
                  f"path={path_name(max_a, max_b, max_c):13s} == previous: {same}", flush=True)
        calls.clear()
        del model
        torch.cuda.empty_cache()
    return ok


def main() -> None:
    ok = part_a()
    ok &= part_b()
    assert ok, "_gpu_lexsort3 disagrees with the previous implementation or with np.lexsort"
    print("\nGPU LEXSORT3 == PREVIOUS IMPLEMENTATION == NP.LEXSORT", flush=True)


if __name__ == "__main__":
    main()
