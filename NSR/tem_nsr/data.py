"""Datasets and synthetic cross-graph inductive benchmarks for TEM-NSR."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

Triple = Tuple[int, int, int]


def _pykeen_to_dict(dataset) -> Dict[str, Any]:
    training = dataset.training
    entities = [None] * len(training.entity_to_id)
    relations = [None] * len(training.relation_to_id)
    for name, idx in training.entity_to_id.items():
        entities[int(idx)] = str(name)
    for name, idx in training.relation_to_id.items():
        relations[int(idx)] = str(name)

    def to_triples(mapped) -> List[Triple]:
        arr = mapped.detach().cpu().numpy().astype(np.int64)
        return [(int(h), int(r), int(t)) for h, r, t in arr.tolist()]

    return {
        "entities": entities,
        "relations": relations,
        "N": len(entities),
        "M": len(relations),
        "train": to_triples(dataset.training.mapped_triples),
        "valid": to_triples(dataset.validation.mapped_triples),
        "test": to_triples(dataset.testing.mapped_triples),
    }


def load_nations() -> Dict[str, Any]:
    from pykeen.datasets import Nations

    data = _pykeen_to_dict(Nations())
    data["name"] = "Nations"
    return data


def load_kinships() -> Dict[str, Any]:
    from pykeen.datasets import Kinships

    data = _pykeen_to_dict(Kinships())
    data["name"] = "Kinships"
    return data


# ======================================================================
# Synthetic Benchmark 1: Disjoint Multi-Generation Family Trees
# ======================================================================

FAMILY_RELATIONS: List[str] = [
    "father_of",          # 0
    "mother_of",          # 1
    "parent_of",          # 2  (equivalent / implied by father_of, mother_of)
    "brother_of",         # 3
    "sister_of",          # 4
    "sibling_of",         # 5  (equivalent / implied by brother_of, sister_of)
    "spouse_of",          # 6
    "paternal_uncle_of",  # 7  (brother_of + father_of)
    "maternal_aunt_of",   # 8  (sister_of + mother_of)
    "grandfather_of",     # 9  (father_of + parent_of)
    "grandmother_of",     # 10 (mother_of + parent_of)
    "cousin_of",          # 11 (parent^-1 + sibling_of + parent_of) -> 3-hop!
    "great_grandparent",  # 12 (parent_of + parent_of + parent_of) -> 3-hop!
    "same_generation",    # 13 (shared structural generation role)
]


def _generate_single_family(
    fam_idx: int,
    rng: np.random.Generator,
    entity_offset: int,
) -> Tuple[List[str], List[Triple], Dict[str, List[Triple]]]:
    """Generate a single 4-generation family graph with clean kinship semantics.

    Structure (per family):
      Gen 0: founding couple (GF0, GM0)
      Gen 1: 3 children of Gen 0 (at least 1 male, 1 female) + spouses for 2 of them
      Gen 2: 2-3 children per married Gen-1 couple (so cousins exist!) + spouses for 2 of them
      Gen 3: 2 children per married Gen-2 couple (so great-grandparents exist!)
    """
    rel2id = {name: i for i, name in enumerate(FAMILY_RELATIONS)}
    entities: List[str] = []
    gender: Dict[int, str] = {}
    generation: Dict[int, int] = {}

    def add_person(tag: str, sex: str, gen: int) -> int:
        eid = entity_offset + len(entities)
        entities.append(f"F{fam_idx}_{tag}")
        gender[eid] = sex
        generation[eid] = gen
        return eid

    parents_of: Dict[int, Tuple[int, int]] = {}
    spouses: List[Tuple[int, int]] = []
    siblings_groups: List[List[int]] = []

    # Gen 0
    gf0 = add_person("G0_M", "M", 0)
    gm0 = add_person("G0_F", "F", 0)
    spouses.append((gf0, gm0))

    # Gen 1: 3 siblings (M, F, M/F) so both paternal_uncle and maternal_aunt always exist
    g1_sexes = ["M", "F", "M" if rng.random() < 0.5 else "F"]
    g1_kids: List[int] = []
    for k, sex in enumerate(g1_sexes):
        pid = add_person(f"G1_C{k}_{sex}", sex, 1)
        parents_of[pid] = (gf0, gm0)
        g1_kids.append(pid)
    siblings_groups.append(g1_kids)

    # Marry first two Gen-1 kids (1 male, 1 female) -> creates 2 cousin branches
    g1_couples: List[Tuple[int, int]] = []
    for k in range(2):
        kid = g1_kids[k]
        sp_sex = "F" if gender[kid] == "M" else "M"
        sp = add_person(f"G1_SP{k}_{sp_sex}", sp_sex, 1)
        spouses.append((kid, sp))
        father, mother = (kid, sp) if gender[kid] == "M" else (sp, kid)
        g1_couples.append((father, mother))

    # Gen 2: 2-3 kids per Gen-1 couple
    g2_all_kids: List[int] = []
    for b_idx, (fa, mo) in enumerate(g1_couples):
        n_kids = int(rng.integers(2, 4))
        branch_kids: List[int] = []
        for k in range(n_kids):
            sex = "M" if (k == 0 or (k > 1 and rng.random() < 0.5)) else "F"
            pid = add_person(f"G2_B{b_idx}_C{k}_{sex}", sex, 2)
            parents_of[pid] = (fa, mo)
            branch_kids.append(pid)
        siblings_groups.append(branch_kids)
        g2_all_kids.extend(branch_kids)

    # Marry first child of each Gen-2 branch to create Gen 3
    g2_couples: List[Tuple[int, int]] = []
    for b_idx, group in enumerate(siblings_groups[1:]):
        kid = group[0]
        sp_sex = "F" if gender[kid] == "M" else "M"
        sp = add_person(f"G2_B{b_idx}_SP_{sp_sex}", sp_sex, 2)
        spouses.append((kid, sp))
        father, mother = (kid, sp) if gender[kid] == "M" else (sp, kid)
        g2_couples.append((father, mother))

    # Gen 3: 2 kids per Gen-2 couple
    for b_idx, (fa, mo) in enumerate(g2_couples):
        branch_kids = []
        for k in range(2):
            sex = "M" if k == 0 else "F"
            pid = add_person(f"G3_B{b_idx}_C{k}_{sex}", sex, 3)
            parents_of[pid] = (fa, mo)
            branch_kids.append(pid)
        siblings_groups.append(branch_kids)

    triples_by_cat: Dict[str, Set[Triple]] = defaultdict(set)

    # Base atomic relations
    for child, (fa, mo) in parents_of.items():
        triples_by_cat["base_parent"].add((fa, rel2id["father_of"], child))
        triples_by_cat["base_parent"].add((mo, rel2id["mother_of"], child))
        triples_by_cat["derived_1hop"].add((fa, rel2id["parent_of"], child))
        triples_by_cat["derived_1hop"].add((mo, rel2id["parent_of"], child))

    for u, v in spouses:
        triples_by_cat["base_spouse"].add((u, rel2id["spouse_of"], v))
        triples_by_cat["base_spouse"].add((v, rel2id["spouse_of"], u))

    sibling_map: Dict[int, Set[int]] = defaultdict(set)
    for grp in siblings_groups:
        for u in grp:
            for v in grp:
                if u == v:
                    continue
                sibling_map[u].add(v)
                r_name = "brother_of" if gender[u] == "M" else "sister_of"
                triples_by_cat["base_sibling"].add((u, rel2id[r_name], v))
                triples_by_cat["derived_1hop"].add((u, rel2id["sibling_of"], v))

    # 2-hop derived relations
    for child, (fa, mo) in parents_of.items():
        for sib in sibling_map.get(fa, ()):
            if gender[sib] == "M":
                triples_by_cat["derived_2hop"].add((sib, rel2id["paternal_uncle_of"], child))
        for sib in sibling_map.get(mo, ()):
            if gender[sib] == "F":
                triples_by_cat["derived_2hop"].add((sib, rel2id["maternal_aunt_of"], child))
        for p in (fa, mo):
            if p in parents_of:
                gp_f, gp_m = parents_of[p]
                triples_by_cat["derived_2hop"].add((gp_f, rel2id["grandfather_of"], child))
                triples_by_cat["derived_2hop"].add((gp_m, rel2id["grandmother_of"], child))

    # 3-hop derived relations: cousin_of & great_grandparent
    all_children = list(parents_of.keys())
    for c1 in all_children:
        p1_set = set(parents_of[c1])
        for c2 in all_children:
            if c1 == c2 or c2 in sibling_map.get(c1, ()):
                continue
            p2_set = set(parents_of[c2])
            if any(p2 in sibling_map.get(p1, ()) for p1 in p1_set for p2 in p2_set):
                triples_by_cat["derived_3hop"].add((c1, rel2id["cousin_of"], c2))

        for p in parents_of[c1]:
            if p in parents_of:
                for gp in parents_of[p]:
                    if gp in parents_of:
                        for ggp in parents_of[gp]:
                            triples_by_cat["derived_3hop"].add(
                                (ggp, rel2id["great_grandparent"], c1)
                            )

    # Structural role relation: same_generation (within family, distinct entities)
    by_gen: Dict[int, List[int]] = defaultdict(list)
    for eid, g in generation.items():
        by_gen[g].append(eid)
    for g, members in by_gen.items():
        for u in members:
            for v in members:
                if u != v:
                    triples_by_cat["structural_role"].add((u, rel2id["same_generation"], v))

    all_triples: List[Triple] = sorted(
        set().union(*triples_by_cat.values())
    )
    cats_sorted = {k: sorted(v) for k, v in triples_by_cat.items()}
    return entities, all_triples, cats_sorted


def build_inductive_family_benchmark(
    *,
    n_train_families: int = 12,
    n_valid_families: int = 4,
    n_test_families: int = 6,
    bridge_drop_prob: float = 0.35,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build an entity-disjoint cross-graph inductive family benchmark.

    Source graph G_train has complete family facts so models learn W_RR, W_CC,
    and shared structural basis (P, {T_r}).
    Target graphs G_valid and G_test have COMPLETELY UNSEEN entities. For each
    target graph, we provide sparse support edges and evaluate on:
      - `intact_2hop`: derived 2-hop / 1-hop queries whose symbolic bridge is intact;
      - `broken_or_3hop`: queries where either the 2-hop bridge edge was dropped
        OR the target requires 3-hop / structural-role inference (cousin_of,
        great_grandparent, same_generation).
    """
    rng = np.random.default_rng(seed)

    def build_graph_pack(n_fams: int, split_tag: str, is_target: bool) -> Dict[str, Any]:
        entities: List[str] = []
        support: List[Triple] = []
        q_intact_2hop: List[Triple] = []
        q_broken_or_3hop: List[Triple] = []
        all_triples: List[Triple] = []

        for f_idx in range(n_fams):
            f_ents, f_all, cats = _generate_single_family(
                f_idx, rng, entity_offset=len(entities)
            )
            entities.extend(f_ents)
            all_triples.extend(f_all)

            if not is_target:
                support.extend(f_all)
                continue

            # Target graph: observe base_parent, base_spouse, most of base_sibling,
            # and a small fraction of derived_1hop / structural_role as anchors.
            obs_set: Set[Triple] = set()
            obs_set.update(cats["base_spouse"])

            # Keep base_parent mostly intact, drop a few non-root edges to create broken bridges
            base_parents = list(cats["base_parent"])
            dropped_parents: Set[Triple] = set()
            for tr in base_parents:
                if rng.random() < bridge_drop_prob * 0.45:
                    dropped_parents.add(tr)
                else:
                    obs_set.add(tr)

            # Drop some sibling edges to break paternal_uncle / maternal_aunt bridges
            dropped_sibs: Set[Triple] = set()
            for tr in cats["base_sibling"]:
                if rng.random() < bridge_drop_prob:
                    dropped_sibs.add(tr)
                else:
                    obs_set.add(tr)

            # Give 30% of derived_1hop (parent_of / sibling_of) as support anchors
            for tr in cats["derived_1hop"]:
                if rng.random() < 0.30:
                    obs_set.add(tr)

            # Give 20% of same_generation as sparse structural anchors; rest queried
            role_queries: List[Triple] = []
            for tr in cats["structural_role"]:
                if rng.random() < 0.20:
                    obs_set.add(tr)
                else:
                    role_queries.append(tr)

            support.extend(sorted(obs_set))

            # Build adjacency for checking whether a 2-hop symbolic path is intact
            out_by_r: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
            for h, r, t in obs_set:
                out_by_r[(h, r)].add(t)

            rel2id = {name: i for i, name in enumerate(FAMILY_RELATIONS)}
            # Check each 2-hop derived query
            for h, r, t in cats["derived_2hop"]:
                if (h, r, t) in obs_set:
                    continue
                intact = False
                if r == rel2id["paternal_uncle_of"]:
                    intact = any(
                        t in out_by_r[(x, rel2id["father_of"])]
                        for x in out_by_r[(h, rel2id["brother_of"])]
                    )
                elif r == rel2id["maternal_aunt_of"]:
                    intact = any(
                        t in out_by_r[(x, rel2id["mother_of"])]
                        for x in out_by_r[(h, rel2id["sister_of"])]
                    )
                elif r == rel2id["grandfather_of"]:
                    for r2 in (rel2id["father_of"], rel2id["mother_of"], rel2id["parent_of"]):
                        if any(t in out_by_r[(x, r2)] for x in out_by_r[(h, rel2id["father_of"])]):
                            intact = True
                            break
                elif r == rel2id["grandmother_of"]:
                    for r2 in (rel2id["father_of"], rel2id["mother_of"], rel2id["parent_of"]):
                        if any(t in out_by_r[(x, r2)] for x in out_by_r[(h, rel2id["mother_of"])]):
                            intact = True
                            break

                if intact:
                    q_intact_2hop.append((h, r, t))
                else:
                    q_broken_or_3hop.append((h, r, t))

            # 3-hop queries (cousin_of, great_grandparent) + held-out structural_role
            q_broken_or_3hop.extend(cats["derived_3hop"])
            # Subsample role_queries so they don't dominate 3-hop & broken-bridge
            if role_queries:
                rng.shuffle(role_queries)
                q_broken_or_3hop.extend(role_queries[: max(10, len(cats["derived_3hop"]))])

        return {
            "split": split_tag,
            "entities": entities,
            "relations": list(FAMILY_RELATIONS),
            "N": len(entities),
            "M": len(FAMILY_RELATIONS),
            "support": sorted(set(support)),
            "all_triples": sorted(set(all_triples)),
            "queries_intact_2hop": sorted(set(q_intact_2hop)),
            "queries_broken_or_3hop": sorted(set(q_broken_or_3hop)),
            "queries_all": sorted(set(q_intact_2hop) | set(q_broken_or_3hop)),
        }

    return {
        "name": "InductiveFamilyTree",
        "relations": list(FAMILY_RELATIONS),
        "M": len(FAMILY_RELATIONS),
        "train_graph": build_graph_pack(n_train_families, "train", is_target=False),
        "valid_graph": build_graph_pack(n_valid_families, "valid", is_target=True),
        "test_graph": build_graph_pack(n_test_families, "test", is_target=True),
    }


# ======================================================================
# Synthetic Benchmark 2: Disjoint Structural-Role Clan World (TEM Kinship)
# ======================================================================

def build_inductive_clan_benchmark(
    *,
    n_roles: int = 8,
    n_relations: int = 16,
    n_train_entities: int = 160,
    n_valid_entities: int = 80,
    n_test_entities: int = 96,
    support_ratio: float = 0.25,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build an entity-disjoint Alyawarra-like structural-clan benchmark.

    Each entity belongs to one of `n_roles` abstract structural roles (clans).
    Each relation r defines a role-to-role transition table R_r in {0,1}^{C x C},
    including explicit compositional chains R_{r_k} = R_{r_i} R_{r_j} AND
    role-specific relations that lack a single 2-hop witness when support is sparse.
    Train, Valid, and Test graphs have COMPLETELY DISJOINT entity sets.
    """
    rng = np.random.default_rng(seed)
    C = int(n_roles)
    M = int(n_relations)
    relations = [f"clan_rel_{r:02d}" for r in range(M)]

    # Build rich role-to-role transition matrices over C roles:
    # First half: structured permutation / cyclic / hierarchical role maps
    # Second half: compositional products + multi-role blocks
    role_mats: List[np.ndarray] = []
    for r in range(M):
        mat = np.zeros((C, C), dtype=np.int32)
        if r < 4:
            # Cyclic / shift role transitions (like kinship sections)
            shift = r + 1
            for c in range(C):
                mat[c, (c + shift) % C] = 1
        elif r < 8:
            # Paired moiety / marriage-class swaps + asymmetric links
            perm = rng.permutation(C)
            for c in range(C):
                mat[c, perm[c]] = 1
                if rng.random() < 0.35:
                    mat[c, perm[(c + 1) % C]] = 1
        elif r < 12:
            # Explicit 2-hop compositions of earlier role transitions
            a, b = (r - 8) % 4, (r - 7) % 4
            mat = ((role_mats[a] @ role_mats[b]) > 0).astype(np.int32)
        else:
            # 3-hop or sparse-block structural transitions
            a, b, d = (r - 12) % 4, (r - 11) % 4, (r - 10) % 4
            mat = ((role_mats[a] @ role_mats[b] @ role_mats[d]) > 0).astype(np.int32)
        role_mats.append(mat)

    def sample_world(n_ent: int, tag: str, is_target: bool) -> Dict[str, Any]:
        entities = [f"{tag}_E{i:03d}" for i in range(n_ent)]
        roles = np.array([i % C for i in range(n_ent)], dtype=np.int64)
        rng.shuffle(roles)

        all_triples: List[Triple] = []
        for r in range(M):
            mat = role_mats[r]
            for h in range(n_ent):
                rh = roles[h]
                valid_target_roles = np.where(mat[rh] > 0)[0]
                if len(valid_target_roles) == 0:
                    continue
                candidates = [
                    t for t in range(n_ent)
                    if t != h and roles[t] in valid_target_roles
                ]
                # Sample ~35% of valid role-compatible links so graph is sparse
                if not candidates:
                    continue
                n_pick = max(1, int(round(len(candidates) * 0.35)))
                picked = rng.choice(candidates, size=min(n_pick, len(candidates)), replace=False)
                for t in picked:
                    all_triples.append((int(h), int(r), int(t)))

        all_triples = sorted(set(all_triples))
        if not is_target:
            return {
                "split": tag,
                "entities": entities,
                "relations": relations,
                "roles": roles.tolist(),
                "N": n_ent,
                "M": M,
                "support": all_triples,
                "all_triples": all_triples,
                "queries_all": [],
            }

        # On unseen target world: reveal only `support_ratio` of edges (mostly base rels 0..7)
        # and hold out the rest as inductive zero-shot queries!
        support: List[Triple] = []
        queries_2hop: List[Triple] = []
        queries_sparse_role: List[Triple] = []
        for h, r, t in all_triples:
            p_obs = support_ratio * 1.4 if r < 8 else support_ratio * 0.35
            if rng.random() < p_obs:
                support.append((h, r, t))
            else:
                if 8 <= r < 12:
                    queries_2hop.append((h, r, t))
                else:
                    queries_sparse_role.append((h, r, t))

        # Keep evaluation crisp (~400 queries per split)
        rng.shuffle(queries_2hop)
        rng.shuffle(queries_sparse_role)
        q2 = queries_2hop[:200]
        qs = queries_sparse_role[:200]

        return {
            "split": tag,
            "entities": entities,
            "relations": relations,
            "roles": roles.tolist(),
            "N": n_ent,
            "M": M,
            "support": sorted(support),
            "all_triples": all_triples,
            "queries_intact_2hop": sorted(q2),
            "queries_broken_or_3hop": sorted(qs),
            "queries_all": sorted(set(q2) | set(qs)),
        }

    return {
        "name": "InductiveClanWorld",
        "relations": relations,
        "M": M,
        "n_roles": C,
        "train_graph": sample_world(n_train_entities, "train", is_target=False),
        "valid_graph": sample_world(n_valid_entities, "valid", is_target=True),
        "test_graph": sample_world(n_test_entities, "test", is_target=True),
    }
