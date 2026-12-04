"""Loaders for the larger real knowledge graphs of task package 4 (Hetionet, CoDEx-L, DB100K).

``NSR_assistant/evaluate.py`` only knows the small benchmark datasets and is one of the original
repository files that must not be modified, so the loaders live here. They reuse the unchanged
``pykeen_dataset_to_dict`` of ``evaluate.py`` and return exactly the dictionary shape of
``load_dataset`` (``entities``, ``relations``, ``train``, ``valid``, ``test``, ``N``, ``M``), so
``build_filter_known``, the channel benchmark and the streaming engine work unchanged.

The validation and test splits of these graphs are large (Hetionet: 225,020 triples each). Filtered
tail ranking scores every entity of the graph for every query, so the splits are subsampled with a
fixed seed. The *filter* is still built from the complete splits (``filter_splits`` returns them),
never from the subsample, otherwise true tails would be counted as wrong answers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

import sys

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "NSR" / "NSR_assistant") not in sys.path:
    sys.path.insert(0, str(_ROOT / "NSR" / "NSR_assistant"))

from evaluate import pykeen_dataset_to_dict  # noqa: E402  (read-only use of the original module)

Triple = Tuple[int, int, int]

LARGE_DATASETS = ("Hetionet", "CoDEx-L", "DB100K")
# size of the evaluation splits that are used for the metrics (fixed seed, stratified over relations)
DEFAULT_EVAL_SIZE = 5000


def _pykeen_class(name: str):
    import pykeen.datasets  # noqa: F401  (registers the dataset classes)

    import pykeen.datasets as pkd

    table = {"Hetionet": "Hetionet", "CoDEx-L": "CoDExLarge", "DB100K": "DB100K"}
    return getattr(pkd, table[name])


def _subsample(triples: Sequence[Triple], size: int, seed: int) -> List[Triple]:
    """Stratified subsample of ``triples``: at most ``size`` triples, every relation represented.

    Stratification keeps the rare relations of Hetionet and DB100K (470 relations) in the evaluation
    set; a plain uniform sample of 5,000 triples out of 225,020 would drop most of them.
    """
    if len(triples) <= size:
        return list(triples)
    rng = np.random.default_rng(seed)
    arr = np.asarray(triples, dtype=np.int64)
    rels = arr[:, 1]
    per_relation = max(1, size // int(rels.max() + 1))
    keep_idx: List[np.ndarray] = []
    for r in np.unique(rels):
        idx = np.flatnonzero(rels == r)
        take = min(len(idx), per_relation)
        keep_idx.append(rng.choice(idx, size=take, replace=False))
    chosen = np.sort(np.concatenate(keep_idx))
    if len(chosen) > size:  # more relations than size / per_relation: trim uniformly
        chosen = np.sort(rng.choice(chosen, size=size, replace=False))
    return [(int(h), int(r), int(t)) for h, r, t in arr[chosen].tolist()]


def load_large_dataset(name: str, *, eval_size: int = DEFAULT_EVAL_SIZE, seed: int = 42) -> Dict[str, Any]:
    """Load one of ``LARGE_DATASETS`` in the ``load_dataset`` dictionary format.

    ``valid`` and ``test`` hold the subsampled evaluation splits; ``filter_splits`` holds the complete
    validation and test splits for the filtered ranking. The training split is always complete.
    """
    if name not in LARGE_DATASETS:
        raise ValueError(f"Unknown large dataset: {name!r} (choose from {LARGE_DATASETS})")
    data = pykeen_dataset_to_dict(_pykeen_class(name)())
    full_valid = [(int(h), int(r), int(t)) for h, r, t in data["valid"]]
    full_test = [(int(h), int(r), int(t)) for h, r, t in data["test"]]
    train = [(int(h), int(r), int(t)) for h, r, t in data["train"]]
    data["train"] = train
    data["valid"] = _subsample(full_valid, eval_size, seed)
    data["test"] = _subsample(full_test, eval_size, seed + 1)
    data["filter_splits"] = {"valid": full_valid, "test": full_test}
    data["N"] = len(data["entities"])
    data["M"] = len(data["relations"])
    data["eval_size"] = (len(data["valid"]), len(data["test"]))
    data["full_split_size"] = (len(full_valid), len(full_test))
    return data


def build_filter_known_complete(data: Dict[str, Any], split: str = "test"):
    """``build_filter_known`` over the COMPLETE splits of a dataset loaded here.

    ``split`` selects the evaluation split whose true tails must be filtered; the other splits are
    always the complete ones so that no true tail is ever ranked as a wrong answer.
    """
    from evaluate import build_filter_known

    filt = data.get("filter_splits", {})
    valid_full = filt.get("valid", data["valid"])
    test_full = filt.get("test", data["test"])
    if split == "test":
        return build_filter_known(data["train"], valid_full, test_full)
    if split == "valid":
        return build_filter_known(data["train"], valid_full, test_full)
    raise ValueError("split must be 'valid' or 'test'")


if __name__ == "__main__":  # smoke test: sizes only
    for nm in LARGE_DATASETS:
        d = load_large_dataset(nm)
        print(f"{nm:10s} N={d['N']:>7,} M={d['M']:>4,} train={len(d['train']):>9,} "
              f"valid(eval)={len(d['valid']):,}/{d['full_split_size'][0]:,} "
              f"test(eval)={len(d['test']):,}/{d['full_split_size'][1]:,} "
              f"relations in eval={len({r for _h, r, _t in d['test']})}")
