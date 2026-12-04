"""Profile ``learn_C_layer`` of a NSR_Dynamic_Scalable module (cProfile breakdown).

Usage (from the repository root):
    .venv/bin/python NSR/diagnostics/profile_c_layer.py <module_path.py> <1m|WN18RR|FB15K-237|YAGO3-10> [top_n]

``<module_path.py>`` can be the v0 snapshot (``NSR/_v0_baseline/NSR_Dynamic_Scalable.py``)
or the working copy (``NSR/NSR_Dynamic_Scalable.py``), so both can be compared.
"""

from __future__ import annotations

import cProfile
import importlib.util
import pstats
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "NSR"))
sys.path.insert(0, str(ROOT / "NSR" / "NSR_assistant"))


def load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_1m_seed():
    """Identical generator to verify_dynamic_scalable.part3 (same seed & sizes)."""
    N, M = 1_000_000, 50
    rng = np.random.default_rng(42)
    E_bg = 4_940_000
    bg_h = rng.integers(0, N, size=E_bg, dtype=np.int32)
    bg_t = rng.integers(0, N, size=E_bg, dtype=np.int32)
    bg_r = rng.integers(5, M, size=E_bg, dtype=np.int32)
    m_ns = bg_h != bg_t
    bg = np.stack([bg_h[m_ns], bg_r[m_ns], bg_t[m_ns]], axis=1)
    n_tot = 20500
    h2 = rng.integers(0, N, size=n_tot, dtype=np.int32)
    x2 = (h2 + rng.integers(1, 500, size=n_tot, dtype=np.int32)) % N
    t2 = (x2 + rng.integers(1, 500, size=n_tot, dtype=np.int32)) % N
    ok = (h2 != t2) & (h2 != x2) & (x2 != t2)
    h2, x2, t2 = h2[ok], x2[ok], t2[ok]
    e1 = np.stack([h2, np.zeros(len(h2), dtype=np.int32), x2], axis=1)
    e2 = np.stack([x2, np.ones(len(x2), dtype=np.int32), t2], axis=1)
    ec = np.stack([h2[:20000], np.full(20000, 2, dtype=np.int32), t2[:20000]], axis=1)
    test_q = np.stack([h2[20000:], np.full(len(h2) - 20000, 2, dtype=np.int32), t2[20000:]], axis=1)
    train_arr = np.concatenate([bg, e1, e2, ec], axis=0)
    return N, M, train_arr, test_q


def main():
    mod_path, which = sys.argv[1], sys.argv[2]
    top_n = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    D = load_module(mod_path, "dynmod_under_profile")

    if which == "1m":
        N, M, train, test_q = build_1m_seed()
        cfg = D.NSRConfig(
            T_thresh=0.2, C_hebbian_mode="running_mean",
            C_min_support=10, C_rule_threshold=0.5,
            C_dense_memory_limit_bytes=1, erz_arena_cap=512, erz_batch_size=8192,
        )
        use_WRR_learn = False
    else:
        from evaluate import load_dataset

        data = load_dataset(which, ROOT / "KINSHIP_1990")
        N, M, train = data["N"], data["M"], data["train"]
        cfg = D.NSRConfig(**{
            "WN18RR": dict(T_thresh=0.12, W_RR_sigmoid_k=0.90, C_hebbian_mode="ema", C_min_support=2,
                           C_rule_threshold=0.1, erz_arena_cap=1024, erz_batch_size=4096),
            "FB15K-237": dict(T_thresh=0.65, W_RR_sigmoid_k=0.185, C_hebbian_mode="running_mean",
                              C_min_support=2, C_rule_threshold=0.1, C_dense_memory_limit_bytes=1,
                              erz_arena_cap=2048, erz_batch_size=2048),
            "YAGO3-10": dict(T_thresh=0.102, W_RR_sigmoid_k=2.856, C_hebbian_mode="running_mean",
                             C_min_support=2, C_rule_threshold=0.1, C_dense_memory_limit_bytes=1,
                             erz_arena_cap=2048, erz_batch_size=2048),
        }[which])
        use_WRR_learn = True

    m = D.NSRDynamicERZC(N, M, cfg)
    if isinstance(train, np.ndarray):
        m.encode_triples_array(train, already_unique=False)
    else:
        m.encode_triples(train)
    if use_WRR_learn:
        m.learn_WRR_hebbian(seed=42)
    else:
        m._d_W_RR = torch.from_numpy(np.ascontiguousarray(m.W_RR, dtype=np.float32)).to(m.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    pr = cProfile.Profile()
    t0 = time.perf_counter()
    pr.enable()
    m.learn_C_layer(seed=42, reset=True)
    pr.disable()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    print(f"[{which}] module={Path(mod_path).parent.name} learn_C_layer wall={wall:.3f}s | "
          f"active_rules={m.C_learning_stats['active_rules']} | VRAM_peak={m.vram_peak_mb():.0f}MB", flush=True)
    st = pstats.Stats(pr)
    st.sort_stats("cumulative").print_stats(top_n)


if __name__ == "__main__":
    main()
