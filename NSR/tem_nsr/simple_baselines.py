"""Simple comparison baselines for Task 2 (Cross-Graph Inductive Generalization):
  1. PureRuleBaseline: entity-agnostic L_C rules only (no L_G, no W_RR).
  2. InductiveRGCNBaseline: lightweight 2-layer PyTorch R-GCN using entity-ID-free
     relational signatures psi(e), trained with BCE on G_train and evaluated
     inductively on entity-disjoint G_test.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .tem_latent_nsr import (
    NSRBaseline,
    NSRConfig,
    compute_entity_relational_signatures,
)

Triple = Tuple[int, int, int]


class PureRuleBaseline:
    """Explicit 2-hop compositional rule baseline (W_CC only, no W_RR, no L_G)."""

    def __init__(self, num_entities: int, num_relations: int, cfg: Optional[NSRConfig] = None):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.inner = NSRBaseline(self.N, self.M, cfg)

    def fit(self, triples: Sequence[Triple]) -> "PureRuleBaseline":
        self.inner.encode_triples(triples)
        self.inner.learn_C_layer_alg3()
        return self

    def transfer_to_new_graph(
        self,
        num_entities_new: int,
        support_triples: Sequence[Triple],
    ) -> "PureRuleBaseline":
        out = PureRuleBaseline(num_entities_new, self.M, NSRConfig.from_dict(self.inner.cfg.to_dict()))
        out.inner = self.inner.transfer_to_new_graph(num_entities_new, support_triples)
        out.inner.W_RR.fill(0.0)
        return out

    def query(self, h: int, r: int, **kwargs) -> Dict[int, float]:
        kw = dict(kwargs)
        kw["use_WRR"] = False
        kw["use_C_layer"] = True
        return self.inner.query(h, r, **kw)


class _InductiveRGCNNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_relations: int):
        super().__init__()
        self.R = 2 * num_relations
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        # Basis-decomposed relation message weights for compact inductive GNN
        self.rel_w1 = nn.Parameter(torch.randn(self.R, hidden_dim, hidden_dim) * 0.08)
        self.self_w1 = nn.Linear(hidden_dim, hidden_dim)
        self.rel_w2 = nn.Parameter(torch.randn(self.R, hidden_dim, hidden_dim) * 0.08)
        self.self_w2 = nn.Linear(hidden_dim, hidden_dim)
        # Bilinear DistMult-like decoder per relation (supports asymmetric via proj)
        self.dec_rel = nn.Parameter(torch.randn(num_relations, hidden_dim, hidden_dim) * 0.1)

    def encode(
        self,
        x: torch.Tensor,
        edge_index_by_r: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        N = x.shape[0]
        h = F.relu(self.in_proj(x))

        # Layer 1
        msg = torch.zeros_like(h)
        deg = torch.zeros(N, 1, device=x.device)
        for r, (src, dst) in enumerate(edge_index_by_r):
            if src.numel() == 0:
                continue
            m = h[src] @ self.rel_w1[r]
            msg.index_add_(0, dst, m)
            deg.index_add_(0, dst, torch.ones((dst.numel(), 1), device=x.device))
        h = F.relu(self.self_w1(h) + msg / deg.clamp(min=1.0))

        # Layer 2
        msg2 = torch.zeros_like(h)
        deg2 = torch.zeros(N, 1, device=x.device)
        for r, (src, dst) in enumerate(edge_index_by_r):
            if src.numel() == 0:
                continue
            m = h[src] @ self.rel_w2[r]
            msg2.index_add_(0, dst, m)
            deg2.index_add_(0, dst, torch.ones((dst.numel(), 1), device=x.device))
        h = self.self_w2(h) + msg2 / deg2.clamp(min=1.0)
        return F.normalize(h, p=2, dim=-1)

    def score_tails(self, z: torch.Tensor, h_idx: torch.Tensor, r_idx: torch.Tensor) -> torch.Tensor:
        # z_h: (B, D), W_r: (B, D, D) -> q: (B, D) -> logits: (B, N)
        z_h = z[h_idx]
        W_r = self.dec_rel[r_idx]
        q = torch.bmm(z_h.unsqueeze(1), W_r).squeeze(1)
        return q @ z.T


class InductiveRGCNBaseline:
    """Lightweight 2-layer inductive R-GCN trained with backprop on G_train.

    Used strictly as a black-box neural reference baseline in Task 2.
    """

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        *,
        hidden_dim: int = 32,
        epochs: int = 120,
        lr: float = 1e-2,
        seed: int = 42,
    ):
        self.N = int(num_entities)
        self.M = int(num_relations)
        self.hidden_dim = int(hidden_dim)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net: Optional[_InductiveRGCNNet] = None
        self._cached_z: Optional[np.ndarray] = None
        self._cached_dec: Optional[np.ndarray] = None

    def _prepare_graph(
        self,
        num_entities: int,
        triples: Sequence[Triple],
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        psi = compute_entity_relational_signatures(num_entities, self.M, triples)
        x = torch.tensor(psi, dtype=torch.float32, device=self.device)
        src_by_r: List[List[int]] = [[] for _ in range(2 * self.M)]
        dst_by_r: List[List[int]] = [[] for _ in range(2 * self.M)]
        for h, r, t in triples:
            src_by_r[int(r)].append(int(h))
            dst_by_r[int(r)].append(int(t))
            src_by_r[int(r) + self.M].append(int(t))
            dst_by_r[int(r) + self.M].append(int(h))
        edges = [
            (
                torch.tensor(s, dtype=torch.long, device=self.device),
                torch.tensor(d, dtype=torch.long, device=self.device),
            )
            for s, d in zip(src_by_r, dst_by_r)
        ]
        return x, edges

    def fit(self, triples: Sequence[Triple]) -> "InductiveRGCNBaseline":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        x, edges = self._prepare_graph(self.N, triples)
        self.net = _InductiveRGCNNet(x.shape[1], self.hidden_dim, self.M).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)

        arr = np.asarray(triples, dtype=np.int64)
        h_all = torch.tensor(arr[:, 0], dtype=torch.long, device=self.device)
        r_all = torch.tensor(arr[:, 1], dtype=torch.long, device=self.device)
        t_all = torch.tensor(arr[:, 2], dtype=torch.long, device=self.device)

        self.net.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            z = self.net.encode(x, edges)
            # 1-vs-all cross-entropy over entities (fast for compact graphs)
            logits = self.net.score_tails(z, h_all, r_all) * 6.0
            loss = F.cross_entropy(logits, t_all)
            loss.backward()
            opt.step()

        self._cache_embeddings(x, edges)
        return self

    def _cache_embeddings(self, x: torch.Tensor, edges) -> None:
        assert self.net is not None
        self.net.eval()
        with torch.no_grad():
            z = self.net.encode(x, edges)
            self._cached_z = z.detach().cpu().numpy().astype(np.float64)
            self._cached_dec = self.net.dec_rel.detach().cpu().numpy().astype(np.float64)

    def bind_new_graph(
        self,
        num_entities_new: int,
        support_triples: Sequence[Triple],
    ) -> "InductiveRGCNBaseline":
        assert self.net is not None
        out = InductiveRGCNBaseline(
            num_entities_new, self.M,
            hidden_dim=self.hidden_dim,
            epochs=self.epochs,
            lr=self.lr,
            seed=self.seed,
        )
        out.net = self.net
        x, edges = out._prepare_graph(num_entities_new, support_triples)
        out._cache_embeddings(x, edges)
        return out

    def query(self, h: int, r: int, **kwargs) -> np.ndarray:
        assert self._cached_z is not None and self._cached_dec is not None
        q = self._cached_z[int(h)] @ self._cached_dec[int(r)]
        scores = self._cached_z @ q
        scores = 1.0 / (1.0 + np.exp(-np.clip(scores * 4.0, -20.0, 20.0)))
        scores[int(h)] = 0.0
        return scores
