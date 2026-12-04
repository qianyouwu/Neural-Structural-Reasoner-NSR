"""Full regression of the GPU iteration branch (all four task packages).

Runs every verification script of the branch in order of increasing cost and reports one line per
script. Every script is run in a fresh interpreter so that GPU state of one test cannot hide a
problem of the next. The exit code of this script is non-zero if any check fails.

  1. verify_erz_kernels_exact        - task 1: the three C-layer routing paths and their fallbacks are
                                       bit-identical to the v0 CPU reference
  2. verify_gpu_lexsort3_exact       - task 1/4: the GPU lexicographic sort == previous implementation
                                       == np.lexsort
  3. verify_dynamic_scalable         - task 1: equivalence + large KGs + 1M entities / 5M edges
  4. verify_dynamic_streaming        - task 2: single-fact updates == from-scratch rebuild, on the
                                       small graphs and on FB15K-237 (--with-fb15k237)
  5. diagnostics/check_channel_eval  - task 3: sparse channel evaluation == dense reference (12 checks)
  6. diagnostics/check_channel_baseline_vs_model
                                     - task 3: the channel baseline scores exactly what the model's
                                       own query function scores
  7. stress_test_dynamic_15m_20m     - task 4: faithful dynamics at 15M and 20M edges
  8. benchmark_large_kgs             - task 4: Hetionet, CoDEx-L and DB100K (small evaluation subsample)
  9. benchmark_unified_gated         - task 3: the validation-tuned channel benchmark (WN18RR only,
                                       keeps the regression under ~25 minutes)

Run from the repository root:
    PYSTOW_HOME=.datasets .venv/bin/python NSR/run_full_regression.py [--skip-stress] [--skip-bench]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / ".venv" / "bin" / "python")

CHECKS: List[Tuple[str, List[str], str]] = [
    ("verify_erz_kernels_exact", ["NSR/verify_erz_kernels_exact.py"], "task 1 - C-layer kernels exact"),
    ("verify_gpu_lexsort3_exact", ["NSR/diagnostics/verify_gpu_lexsort3_exact.py"], "task 1/4 - GPU lexicographic sort exact"),
    ("verify_dynamic_scalable", ["NSR/verify_dynamic_scalable.py"], "task 1 - equivalence, large KGs, 1M/5M"),
    ("verify_dynamic_streaming", ["NSR/verify_dynamic_streaming.py", "--with-fb15k237"], "task 2 - streaming == rebuild"),
    ("check_channel_eval", ["NSR/diagnostics/check_channel_eval.py"], "task 3 - sparse eval == dense"),
    ("check_channel_baseline", ["NSR/diagnostics/check_channel_baseline_vs_model.py"], "task 3 - channel baseline == model query"),
    ("stress_dynamic_15m_20m", ["NSR/stress_test_dynamic_15m_20m.py"], "task 4 - 15M / 20M edges"),
    ("benchmark_large_kgs", ["NSR/benchmark_large_kgs.py", "--eval-size", "1000", "--stream-updates", "0",
                             "--output", "/tmp/regression_large_kgs.json"], "task 4 - Hetionet, CoDEx-L, DB100K"),
    ("benchmark_unified_gated", ["NSR/benchmark_unified_gated.py", "--datasets", "WN18RR", "--trials", "60",
                                 "--output", "/tmp/regression_unified.json"], "task 3 - channel benchmark"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-stress", action="store_true", help="skip the 15M/20M stress test")
    ap.add_argument("--skip-bench", action="store_true", help="skip the channel benchmark")
    args = ap.parse_args()
    skip = set()
    if args.skip_stress:
        skip.add("stress_dynamic_15m_20m")
    if args.skip_bench:
        skip.add("benchmark_unified_gated")
    # inherit the environment (CUDA / LD_LIBRARY_PATH) and only pin the dataset cache
    env = dict(os.environ, PYSTOW_HOME=".datasets")
    log_dir = ROOT / "NSR" / "Results" / "regression_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Tuple[bool, float, str]] = {}
    for name, cmd, desc in CHECKS:
        if name in skip:
            print(f"[SKIP] {name:28s} {desc}")
            continue
        log = log_dir / f"{name}.log"
        t0 = time.perf_counter()
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.run([PY, *cmd], cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
        ok = proc.returncode == 0
        results[name] = (ok, time.perf_counter() - t0, str(log))
        print(f"[{'PASS' if ok else 'FAIL'}] {name:28s} {time.perf_counter()-t0:7.1f}s  {desc}", flush=True)
    n_fail = sum(1 for ok, _t, _l in results.values() if not ok)
    print(f"\n{'ALL CHECKS PASSED' if n_fail == 0 else f'{n_fail} CHECK(S) FAILED'} ({len(results)} run)")
    for name, (ok, secs, log) in results.items():
        if not ok:
            print(f"  see {log}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
