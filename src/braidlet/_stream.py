"""Single-pass cell-level streaming into multi-tier tree sufficient statistics.

Implements the extract-and-detach Level-1 front-end for the unified braidlet v1.0
Tree-Structured Bilinear Hierarchical Mixed Model:
  - ``CellTypeTree``: flat or multi-tier cell ontology (handling mixed-depth leaves,
    HLCA/Perez trailing missing labels, same-label singleton chain contraction,
    ``on_collision="error"|"disambiguate"``, and strict antichain tier validation).
  - ``SufficientStats``: immutable sample x leaf sufficient statistics
    ``(counts, sums, sse, sum_inv_lib)`` streamed once via Chan's exact online merge.
  - ``compute_level1_variance``: exogenous depth-trend ``(a_k * mean(1/l_i) + b_k)/n``
    Level-1 sampling variance with ancestor pooled fallback for all-singleton leaves.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ._core import BackedRowView, check_finite_matrix, check_raw_counts, resolve_matrix
from ._hdprovi import resolve_mudata_view

ROOT_NAME = "__root__"
MIN_VAR_FLOOR = 1e-12
DEFAULT_MISSING_TOKENS: tuple[str, ...] = ("None", "NA", "nan", "NaN", "")
SCHEMA_VERSION = "1.0"


# Orthonormal Helmert / ILR basis ----------------------------------------------
def helmert_basis(n_children: int) -> np.ndarray:
    """Return an orthonormal ``(b, b - 1)`` Helmert matrix with ``Q^T Q = I`` and ``Q^T 1 = 0``."""
    b = int(n_children)
    if b < 2:
        raise ValueError(f"Helmert basis requires >= 2 children, got {b}")
    q = np.zeros((b, b - 1), dtype=np.float64)
    for j in range(b - 1):
        k = j + 1
        norm = np.sqrt(k * (k + 1.0))
        q[:k, j] = 1.0 / norm
        q[k, j] = -k / norm
    return q


def _is_missing_mask(series: pd.Series, missing_tokens: set[str]) -> np.ndarray:
    """Return boolean mask of cells whose label is NaN or a missing sentinel token."""
    na_mask = series.isna().to_numpy(dtype=bool)
    vals = series.astype(str).str.strip().to_numpy()
    tok_mask = np.isin(vals, list(missing_tokens)) if missing_tokens else np.zeros(len(vals), bool)
    return na_mask | tok_mask


# Multi-tier cell-type hierarchy -----------------------------------------------
@dataclass(frozen=True)
class CellTypeTree:
    """Rooted cell-type hierarchy with leaves indexed ``0..L-1`` and root at ``M-1``.

    Internal nodes are ordered strictly bottom-up so a single forward loop aggregates
    sufficient statistics from leaves to root, and a reverse loop propagates top-down.
    Every ``tier_nodes[tier]`` is guaranteed to be an exact antichain partitioning all
    leaves ``0..L-1`` exactly once.
    """

    leaf_names: np.ndarray
    node_names: np.ndarray
    tier_names: tuple[str, ...]
    tier_nodes: dict[str, np.ndarray]
    parent: np.ndarray
    children: tuple[np.ndarray, ...]
    leaf_indices: tuple[np.ndarray, ...]
    ancestors: tuple[np.ndarray, ...]
    internal_nodes: np.ndarray
    helmert: dict[int, np.ndarray]
    lca_matrix: np.ndarray

    @property
    def n_leaves(self) -> int:
        return int(len(self.leaf_names))

    @property
    def n_nodes(self) -> int:
        return int(len(self.node_names))

    @property
    def root(self) -> int:
        return self.n_nodes - 1

    @property
    def n_top_lineages(self) -> int:
        """Number of top-level branches, descending past any unary ``b=1`` root wrapper."""
        return len(self.effective_top_lineages)

    @property
    def effective_top_lineages(self) -> np.ndarray:
        """Top-level lineage node IDs after descending past any unary ``b=1`` root wrappers."""
        cur = self.root
        while len(self.children[cur]) == 1 and int(self.children[cur][0]) >= self.n_leaves:
            cur = int(self.children[cur][0])
        return self.children[cur]

    @classmethod
    def from_obs(
        cls,
        obs: pd.DataFrame,
        identity_key: str | Sequence[str],
        *,
        identity_tree: Mapping[str, str] | None = None,
        on_collision: str = "error",
        missing_tokens: Sequence[str] = DEFAULT_MISSING_TOKENS,
    ) -> tuple[CellTypeTree, np.ndarray]:
        """Build a validated ``CellTypeTree`` and per-cell leaf integer codes from ``obs``."""
        if on_collision not in ("error", "disambiguate"):
            raise ValueError(
                f"on_collision must be 'error' or 'disambiguate', got {on_collision!r}"
            )
        toks = DEFAULT_MISSING_TOKENS if missing_tokens is None else missing_tokens
        miss_set = {str(tok).strip() for tok in toks}

        if isinstance(identity_key, str):
            cols = [identity_key]
        else:
            cols = list(identity_key)
            if not cols:
                raise ValueError("identity_key sequence must be non-empty")

        for col in cols:
            if col not in obs.columns:
                raise KeyError(f"identity_key column {col!r} not found in obs")

        # Tier 0 (or single leaf column) cannot contain missing labels.
        if _is_missing_mask(obs[cols[0]], miss_set).any():
            raise ValueError(f"identity_key column {cols[0]!r} contains missing/sentinel values")

        if identity_tree is not None:
            if len(cols) != 1:
                raise ValueError("Pass either multi-column identity_key or identity_tree, not both")
            return cls._from_identity_tree_map(obs, cols[0], identity_tree)

        if len(cols) == 1:
            leaf_vals = obs[cols[0]].astype(str).str.strip().to_numpy()
            leaf_names, leaf_codes = np.unique(leaf_vals, return_inverse=True)
            leaf_names = np.asarray([str(x) for x in leaf_names], dtype=str)
            parent_map = {str(lf): ROOT_NAME for lf in leaf_names}
            tree = cls._build(
                leaf_names=leaf_names,
                parent_map=parent_map,
                tier_specs=[(cols[0], leaf_names.tolist())],
            )
            return tree, leaf_codes.astype(np.int64)

        return cls._from_multi_column_obs(obs, cols, on_collision=on_collision, miss_set=miss_set)

    @classmethod
    def _from_identity_tree_map(
        cls,
        obs: pd.DataFrame,
        leaf_col: str,
        identity_tree: Mapping[str, str],
    ) -> tuple[CellTypeTree, np.ndarray]:
        """Build a strict tree from a leaf column plus ``{child: parent}`` mapping.

        Safely handles self-parent entries (e.g. ``"NK": "NK"`` in OneK1K/Indonesia maps)
        and leaf-as-parent collisions without infinite loops or double-counting.
        """
        leaf_vals = obs[leaf_col].astype(str).str.strip().to_numpy()
        leaf_names_raw, leaf_codes = np.unique(leaf_vals, return_inverse=True)
        leaf_names = np.asarray([str(x) for x in leaf_names_raw], dtype=str)
        leaf_set = set(leaf_names.tolist())

        # Inspect raw mapping targets for all leaves to detect self-parents / leaf-as-parent.
        raw_leaf_par = {
            lf: str(identity_tree.get(lf, ROOT_NAME)).strip() for lf in leaf_names.tolist()
        }
        children_of_raw: dict[str, set[str]] = {}
        for lf, par in raw_leaf_par.items():
            if par != ROOT_NAME:
                children_of_raw.setdefault(par, set()).add(lf)
        # Also include internal->parent edges declared in identity_tree.
        for ch_k, par_v in identity_tree.items():
            ck, pv = str(ch_k).strip(), str(par_v).strip()
            if ck not in leaf_set and pv != ROOT_NAME:
                children_of_raw.setdefault(pv, set()).add(ck)

        # Any leaf name that also acts as a parent for OTHER nodes gets an internal wrapper
        # ``coarse::{name}`` so leaves strictly have zero children (preventing self-loops!).
        rename_internal: dict[str, str] = {}
        for lf in leaf_names.tolist():
            others = children_of_raw.get(lf, set()) - {lf}
            if others:
                cand = f"coarse::{lf}"
                while cand in leaf_set or cand in rename_internal.values():
                    cand = f"group::{cand}"
                rename_internal[lf] = cand

        parent_map: dict[str, str] = {}
        for lf in leaf_names.tolist():
            raw_p = raw_leaf_par[lf]
            if raw_p == ROOT_NAME:
                parent_map[lf] = ROOT_NAME
            elif raw_p == lf:
                # Lone self-parent ("NK": "NK") attaches to root; shared self-parent uses wrapper.
                parent_map[lf] = rename_internal.get(lf, ROOT_NAME)
            else:
                parent_map[lf] = rename_internal.get(raw_p, raw_p)

        # Walk upward from all referenced internal parents with explicit cycle detection.
        rev_rename = {v: k for k, v in rename_internal.items()}
        frontier = {p for p in parent_map.values() if p != ROOT_NAME}
        seen = set(leaf_names.tolist())
        while frontier:
            nxt: set[str] = set()
            for node in sorted(frontier):
                if node in seen:
                    continue
                seen.add(node)
                orig_key = rev_rename.get(node, node)
                raw_p = str(identity_tree.get(orig_key, ROOT_NAME)).strip()
                if raw_p == orig_key or raw_p == node:
                    # Wrapped leaf self-parent terminates at root; reject genuine internal cycles.
                    if node in rev_rename:
                        par = ROOT_NAME
                    else:
                        raise ValueError(f"Cycle detected in identity_tree at {node!r}")
                elif raw_p == ROOT_NAME:
                    par = ROOT_NAME
                else:
                    par = rename_internal.get(raw_p, raw_p)
                parent_map[node] = par
                if par != ROOT_NAME:
                    nxt.add(par)
            frontier = nxt

        tier_specs = _tiers_from_parent_map(leaf_names, parent_map, leaf_col)
        tree = cls._build(leaf_names=leaf_names, parent_map=parent_map, tier_specs=tier_specs)
        return tree, leaf_codes.astype(np.int64)

    @classmethod
    def _from_multi_column_obs(
        cls,
        obs: pd.DataFrame,
        cols: list[str],
        *,
        on_collision: str,
        miss_set: set[str],
    ) -> tuple[CellTypeTree, np.ndarray]:
        """Build a strict multi-tier tree from coarse->fine ``obs`` columns.

        Handles HLCA/Perez mixed-depth trailing missing values (early leaves vs partially
        refined ``parent::unspecified``), contracts same-raw-label singleton pass-throughs
        (Azimuth/schist ``NK -> NK``), and supports ``on_collision="error"|"disambiguate"``.
        """
        n_cells = len(obs)
        n_tiers = len(cols)
        miss_mat = np.column_stack([_is_missing_mask(obs[c], miss_set) for c in cols])
        raw_cols = [obs[c].astype(str).str.strip().to_numpy() for c in cols]

        # Reject interior holes (missing at tier t while non-missing at tier t' > t).
        for t in range(n_tiers - 1):
            later_present = (~miss_mat[:, t + 1 :]).any(axis=1)
            holes = miss_mat[:, t] & later_present
            if holes.any():
                raise ValueError(
                    f"Interior missing labels detected in identity_key {cols!r}: "
                    f"{int(holes.sum())} cells are missing at {cols[t]!r} but annotated deeper"
                )

        # Build canonical per-cell paths (tuple of raw labels from tier 0 to deepest non-missing).
        # Identify unique raw paths across cells in O(N) via DataFrame groupby/drop_duplicates.
        clean_cols: dict[str, np.ndarray] = {}
        for t in range(len(cols)):
            clean_cols[f"__t{t}__"] = np.where(miss_mat[:, t], "", raw_cols[t])
        path_df = pd.DataFrame(clean_cols)
        uniq_df = path_df.drop_duplicates().reset_index(drop=True)
        path_counts = (
            path_df.groupby(list(clean_cols.keys()), sort=False).size().to_dict()
            if n_cells > 0
            else {}
        )

        # Assign each cell to its unique raw path index.
        uniq_tuples = [tuple(row) for row in uniq_df.itertuples(index=False, name=None)]
        # Determine which prefixes have deeper non-empty children (partially refined parents!).
        has_deeper_child: set[tuple[str, ...]] = set()
        for tup in uniq_tuples:
            active = tuple(v for v in tup if v != "")
            for depth in range(1, len(active)):
                has_deeper_child.add(active[:depth])

        # Expand each unique tuple to its logical node path:
        # - Pure early leaf (no deeper children): terminates at its deepest non-empty tier.
        # - Partially refined parent (has deeper children AND cells stopping here):
        #   append ``f"{active[-1]}::unspecified"`` as an explicit child leaf.
        # Store each path node as (tier_idx, raw_label, path_tuple_id).
        cell_path_tuples: list[tuple[tuple[int, str], ...]] = []
        raw_tuple_to_path: dict[tuple[str, ...], tuple[tuple[int, str], ...]] = {}
        for tup in uniq_tuples:
            active = [v for v in tup if v != ""]
            prefix = tuple(active)
            nodes_on_path = [(t, active[t]) for t in range(len(active))]
            if len(active) < n_tiers and prefix in has_deeper_child:
                nodes_on_path.append((len(active), f"{active[-1]}::unspecified"))
            raw_tuple_to_path[tup] = tuple(nodes_on_path)
            cell_path_tuples.append(tuple(nodes_on_path))

        # Build prefix-tree structure keyed by full tuple-path (strict tree by construction!).
        # Track per prefix-path node: parent prefix, raw label, tier, and cell count.
        node_cells: dict[tuple[str, ...], int] = {}
        node_tier: dict[tuple[str, ...], int] = {}
        node_raw: dict[tuple[str, ...], str] = {}
        children_of_prefix: dict[tuple[str, ...], set[tuple[str, ...]]] = {(): set()}

        for raw_tup, n_path in raw_tuple_to_path.items():
            cnt = int(path_counts.get(raw_tup, 0))
            cur_pref: tuple[str, ...] = ()
            for t_idx, raw_lbl in n_path:
                nxt_pref = (*cur_pref, raw_lbl)
                children_of_prefix.setdefault(cur_pref, set()).add(nxt_pref)
                children_of_prefix.setdefault(nxt_pref, set())
                node_cells[nxt_pref] = node_cells.get(nxt_pref, 0) + cnt
                node_tier[nxt_pref] = t_idx
                node_raw[nxt_pref] = raw_lbl
                cur_pref = nxt_pref

        # Check DAG collisions: same raw label at the same tier under >= 2 distinct parents.
        label_parents_by_tier: dict[tuple[int, str], list[tuple[str, int]]] = {}
        for pref, t_idx in node_tier.items():
            if t_idx == 0:
                continue
            par_pref = pref[:-1]
            par_lbl = node_raw[par_pref]
            lbl = node_raw[pref]
            label_parents_by_tier.setdefault((t_idx, lbl), []).append((par_lbl, node_cells[pref]))

        colliding_keys: set[tuple[int, str]] = set()
        collision_reports: list[tuple[int, str, list[tuple[str, int]]]] = []
        for (t_idx, lbl), par_list in sorted(label_parents_by_tier.items()):
            distinct_pars = {p for p, _ in par_list}
            if len(distinct_pars) > 1:
                colliding_keys.add((t_idx, lbl))
                tot_c = max(sum(cnt for _, cnt in par_list), 1)
                summary = sorted(
                    [(p, cnt, cnt / tot_c) for p, cnt in par_list],
                    key=lambda x: -x[1],
                )
                collision_reports.append((t_idx, lbl, [(p, c) for p, c, _ in summary]))

        if collision_reports and on_collision == "error":
            top_lines = []
            for t_idx, lbl, plist in collision_reports[:5]:
                tot_c = max(sum(c for _, c in plist), 1)
                detail = ", ".join(f"{p}={c} ({100.0 * c / tot_c:.1f}%)" for p, c in plist[:4])
                top_lines.append(f"  - {cols[t_idx]}={lbl!r} under {cols[t_idx - 1]}: {detail}")
            raise ValueError(
                f"identity_key {cols!r} is not a strict tree ({len(collision_reports)} colliding "
                f"labels with multiple parents; pass on_collision='disambiguate' to qualify as "
                f"'parent::child'):\n" + "\n".join(top_lines)
            )

        # Contract same-raw-label singleton pass-throughs (e.g. L1="NK" -> L2="NK" -> L3="NK")
        # while preserving distinct-name singletons (Myeloid -> DC -> cDC2).
        # Map every original prefix node to its representative contracted prefix node.
        rep_of: dict[tuple[str, ...], tuple[str, ...]] = {}
        tiers_of_rep: dict[tuple[str, ...], set[int]] = {}
        parent_of_rep: dict[tuple[str, ...], tuple[str, ...] | None] = {}

        def _walk_contract(
            pref: tuple[str, ...], eff_parent: tuple[str, ...] | None, carried_tiers: set[int]
        ) -> None:
            ch_set = sorted(children_of_prefix.get(pref, set()))
            my_tiers = carried_tiers | {node_tier[pref]}
            if len(ch_set) == 1 and node_raw[ch_set[0]] == node_raw[pref]:
                # Contract pass-through into its single identically named child.
                _walk_contract(ch_set[0], eff_parent, my_tiers)
                rep_of[pref] = rep_of[ch_set[0]]
                return
            rep_of[pref] = pref
            tiers_of_rep[pref] = my_tiers
            parent_of_rep[pref] = eff_parent
            for ch in ch_set:
                _walk_contract(ch, pref, set())

        for top_pref in sorted(children_of_prefix[()]):
            _walk_contract(top_pref, None, set())

        active_reps = sorted(tiers_of_rep.keys())
        rep_children: dict[tuple[str, ...], list[tuple[str, ...]]] = {r: [] for r in active_reps}
        for r in active_reps:
            par_r = parent_of_rep[r]
            if par_r is not None:
                rep_children[par_r].append(r)

        leaf_reps = [r for r in active_reps if len(rep_children[r]) == 0]
        leaf_rep_set = set(leaf_reps)

        # Assign clean, unique human-readable names to every contracted representative node.
        # 1. Start with raw label (or parent::child if colliding under on_collision="disambiguate").
        base_name: dict[tuple[str, ...], str] = {}
        for r in active_reps:
            raw_lbl = node_raw[r]
            t_idx = node_tier[r]
            if (t_idx, raw_lbl) in colliding_keys and parent_of_rep[r] is not None:
                par_lbl = node_raw[parent_of_rep[r]]  # type: ignore[index]
                base_name[r] = f"{par_lbl}::{raw_lbl}"
            else:
                base_name[r] = raw_lbl

        # 2. Minimally qualify only if two distinct nodes still share the same base_name.
        name_counts: dict[str, int] = {}
        for nm in base_name.values():
            name_counts[nm] = name_counts.get(nm, 0) + 1

        final_name: dict[tuple[str, ...], str] = {}
        used_names: set[str] = set()
        # Give leaves first claim to unqualified names so leaf labels stay clean.
        ordered_reps = sorted(active_reps, key=lambda r: (0 if r in leaf_rep_set else 1, r))
        for r in ordered_reps:
            nm = base_name[r]
            if name_counts[nm] == 1 and nm not in used_names:
                cand = nm
            elif r in leaf_rep_set and nm not in used_names:
                cand = nm
            else:
                t_col = cols[min(tiers_of_rep[r])]
                cand = f"{t_col}::{nm}"
                if cand in used_names and parent_of_rep[r] is not None:
                    par_raw = node_raw[parent_of_rep[r]]  # type: ignore[index]
                    cand = f"{t_col}::{par_raw}::{nm}"
                suffix = 2
                while cand in used_names:
                    cand = f"{t_col}::{nm}_{suffix}"
                    suffix += 1
            final_name[r] = cand
            used_names.add(cand)

        parent_map = {
            final_name[r]: (ROOT_NAME if parent_of_rep[r] is None else final_name[parent_of_rep[r]])  # type: ignore[index]
            for r in active_reps
        }
        leaf_names_sorted = np.asarray(sorted(final_name[r] for r in leaf_reps), dtype=str)
        leaf_name_to_code = {str(nm): i for i, nm in enumerate(leaf_names_sorted)}

        # Map every cell to its final leaf code in O(N) via vectorized factorize on path_df.
        raw_tup_to_code: dict[tuple[str, ...], int] = {}
        for raw_tup, n_path in raw_tuple_to_path.items():
            full_pref = tuple(lbl for _, lbl in n_path)
            lf_rep = rep_of[full_pref]
            raw_tup_to_code[raw_tup] = leaf_name_to_code[final_name[lf_rep]]

        # Build exact tier_specs: tier t contains every node covering tier t PLUS any early leaf
        # terminating strictly before tier t (guaranteed antichain covering 100% of leaves!).
        tier_specs: list[tuple[str, list[str]]] = []
        for t in range(n_tiers):
            nodes_t: set[str] = set()
            for r in active_reps:
                r_tiers = tiers_of_rep[r]
                if t in r_tiers or (r in leaf_rep_set and max(r_tiers) < t):
                    nodes_t.add(final_name[r])
            tier_specs.append((cols[t], sorted(nodes_t)))

        # Vectorized cell-to-leaf-code mapping using path tuple merge.
        uniq_df["__code__"] = [raw_tup_to_code[tup] for tup in uniq_tuples]
        merged = path_df.merge(
            uniq_df, on=list(clean_cols.keys()), how="left", sort=False, validate="m:1"
        )
        leaf_codes = merged["__code__"].to_numpy(dtype=np.int64)

        tree = cls._build(
            leaf_names=leaf_names_sorted,
            parent_map=parent_map,
            tier_specs=tier_specs,
        )
        return tree, leaf_codes

    @classmethod
    def _build(
        cls,
        *,
        leaf_names: np.ndarray,
        parent_map: Mapping[str, str],
        tier_specs: list[tuple[str, list[str]]],
    ) -> CellTypeTree:
        leaves = [str(x) for x in leaf_names]
        leaf_set = set(leaves)

        # Verify every declared node reaches ROOT_NAME with zero cycles (no infinite loops!).
        for nm in list(parent_map.keys()):
            cur = str(nm)
            visiting: set[str] = set()
            while cur != ROOT_NAME:
                if cur in visiting:
                    raise ValueError(f"Cycle detected in cell-type hierarchy at {cur!r}")
                visiting.add(cur)
                if cur not in parent_map:
                    raise ValueError(f"Node {nm!r} references missing ancestor {cur!r}")
                cur = str(parent_map[cur])

        # Compute depth from leaves so internal nodes sort strictly bottom-up, root last.
        children_str: dict[str, list[str]] = {ROOT_NAME: []}
        for child, par in parent_map.items():
            children_str.setdefault(par, []).append(child)
            children_str.setdefault(child, [])
        for k in children_str:
            children_str[k] = sorted(children_str[k])

        for lf in leaves:
            if children_str.get(lf):
                raise ValueError(
                    f"Leaf node {lf!r} cannot also be an internal parent of {children_str[lf]}"
                )

        height: dict[str, int] = {}

        def _height(nm: str, visiting: set[str]) -> int:
            if nm in height:
                return height[nm]
            if nm in visiting:
                raise ValueError(f"Cycle detected in cell-type hierarchy at {nm!r}")
            ch = children_str.get(nm, [])
            if not ch:
                height[nm] = 0
                return 0
            visiting.add(nm)
            h = 1 + max(_height(c, visiting) for c in ch)
            visiting.remove(nm)
            height[nm] = h
            return h

        _height(ROOT_NAME, set())
        internals = sorted(
            [nm for nm in height if nm not in leaf_set and nm != ROOT_NAME],
            key=lambda nm: (height[nm], nm),
        )
        all_names = leaves + internals + [ROOT_NAME]
        idx_of = {nm: i for i, nm in enumerate(all_names)}
        m = len(all_names)

        parent = np.full(m, -1, dtype=np.int64)
        for nm in all_names[:-1]:
            par = parent_map[nm]
            if par not in idx_of:
                raise ValueError(f"Node {nm!r} references missing parent {par!r}")
            parent[idx_of[nm]] = idx_of[par]

        children_list: list[list[int]] = [[] for _ in range(m)]
        for i in range(m - 1):
            children_list[int(parent[i])].append(i)
        children = tuple(np.array(sorted(ch), dtype=np.int64) for ch in children_list)

        leaf_indices_list: list[np.ndarray] = [np.empty(0, dtype=np.int64)] * m
        for i in range(len(leaves)):
            leaf_indices_list[i] = np.array([i], dtype=np.int64)
        for i in range(len(leaves), m):
            parts = [leaf_indices_list[int(c)] for c in children[i]]
            leaf_indices_list[i] = np.sort(np.concatenate(parts)) if parts else np.empty(0, int)
        leaf_indices = tuple(leaf_indices_list)

        anc_list: list[np.ndarray] = []
        for i in range(m):
            anc: list[int] = []
            cur = int(parent[i])
            steps = 0
            while cur >= 0 and cur != m - 1:
                steps += 1
                if steps > m:
                    raise ValueError(f"Cycle detected while walking ancestors of {all_names[i]!r}")
                anc.append(cur)
                cur = int(parent[cur])
            anc_list.append(np.array(anc, dtype=np.int64))
        ancestors = tuple(anc_list)

        internal_nodes = np.array(
            [i for i in range(len(leaves), m) if len(children[i]) >= 2],
            dtype=np.int64,
        )
        helmert = {int(v): helmert_basis(len(children[v])) for v in internal_nodes}

        # Precompute exact LCA matrix across all nodes for O(1) lookup.
        path_to_root: list[list[int]] = []
        for i in range(m):
            p: list[int] = []
            cur = i
            while cur >= 0:
                p.append(cur)
                cur = int(parent[cur])
            path_to_root.append(p[::-1])
        lca = np.full((m, m), m - 1, dtype=np.int64)
        for i in range(m):
            pi = path_to_root[i]
            for j in range(i, m):
                pj = path_to_root[j]
                common = m - 1
                for a, b in zip(pi, pj, strict=False):
                    if a == b:
                        common = a
                    else:
                        break
                lca[i, j] = common
                lca[j, i] = common

        tier_names = tuple(t_name for t_name, _ in tier_specs)
        tier_nodes = {
            t_name: np.array([idx_of[nm] for nm in nms if nm in idx_of], dtype=np.int64)
            for t_name, nms in tier_specs
        }

        # Hard invariant: every tier must be an exact antichain partitioning all leaves 0..L-1!
        l_n = len(leaves)
        for t_name, nds in tier_nodes.items():
            cov = np.zeros(l_n, dtype=np.int64)
            for nd in nds:
                cov[leaf_indices[int(nd)]] += 1
            if not np.all(cov == 1):
                bad_dup = [leaves[i] for i in np.flatnonzero(cov > 1)[:3]]
                bad_miss = [leaves[i] for i in np.flatnonzero(cov == 0)[:3]]
                raise ValueError(
                    f"Tier {t_name!r} is not an exact leaf partition "
                    f"(double-counted={bad_dup}, uncovered={bad_miss})"
                )

        return cls(
            leaf_names=np.asarray(leaves, dtype=str),
            node_names=np.asarray(all_names, dtype=str),
            tier_names=tier_names,
            tier_nodes=tier_nodes,
            parent=parent,
            children=children,
            leaf_indices=leaf_indices,
            ancestors=ancestors,
            internal_nodes=internal_nodes,
            helmert=helmert,
            lca_matrix=lca,
        )

    def path_edges(self, node: int, ancestor: int | None = None) -> list[tuple[int, int]]:
        """Return ``[(parent, child_slot), ...]`` walking down from ``ancestor`` to ``node``."""
        stop = self.root if ancestor is None else int(ancestor)
        edges: list[tuple[int, int]] = []
        cur = int(node)
        while cur != stop:
            par = int(self.parent[cur])
            if par < 0:
                raise ValueError(f"Node {stop} is not an ancestor of {node}")
            slot = int(np.flatnonzero(self.children[par] == cur)[0])
            edges.append((par, slot))
            cur = par
        edges.reverse()
        return edges

    def roll_up(
        self,
        counts: np.ndarray,
        sums: np.ndarray,
        sse: np.ndarray,
        sum_inv_lib: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Aggregate leaf sufficient stats bottom-up via exact parallel-axis identity.

        Inputs have leaf axis ``L``; outputs have full node axis ``M`` (leaves ``0..L-1``,
        internal nodes ``L..M-2``, root ``M-1``).
        """
        s_n, l_n = counts.shape
        if l_n != self.n_leaves:
            raise ValueError(f"Expected {self.n_leaves} leaves, got {l_n}")
        r_n = sums.shape[2]
        m = self.n_nodes

        n_all = np.zeros((s_n, m), dtype=np.int64)
        t_all = np.zeros((s_n, m, r_n), dtype=np.float64)
        q_all = np.zeros((s_n, m, r_n), dtype=np.float64)
        n_all[:, :l_n] = counts
        t_all[:, :l_n, :] = sums
        q_all[:, :l_n, :] = sse

        inv_all: np.ndarray | None = None
        if sum_inv_lib is not None:
            inv_all = np.zeros((s_n, m), dtype=np.float64)
            inv_all[:, :l_n] = sum_inv_lib

        for v in range(l_n, m):
            ch = self.children[v]
            if len(ch) == 0:
                continue
            n_ch = n_all[:, ch]  # (S, b)
            t_ch = t_all[:, ch, :]  # (S, b, R)
            q_ch = q_all[:, ch, :]  # (S, b, R)
            n_v = n_ch.sum(axis=1)  # (S,)
            t_v = t_ch.sum(axis=1)  # (S, R)
            n_all[:, v] = n_v
            t_all[:, v, :] = t_v

            pos_v = n_v > 0
            mean_v = np.zeros((s_n, r_n), dtype=np.float64)
            np.divide(t_v, n_v[:, None], out=mean_v, where=pos_v[:, None])

            # Exact parallel-axis SSE_v = sum_c [ SSE_c + n_c * (mean_c - mean_v)^2 ]
            pos_c = n_ch > 0
            mean_ch = np.zeros_like(t_ch)
            np.divide(t_ch, n_ch[:, :, None], out=mean_ch, where=pos_c[:, :, None])
            diff = np.where(pos_c[:, :, None], mean_ch - mean_v[:, None, :], 0.0)
            q_all[:, v, :] = q_ch.sum(axis=1) + np.einsum("sb,sbr->sr", n_ch, diff * diff)

            if inv_all is not None:
                inv_all[:, v] = inv_all[:, ch].sum(axis=1)

        return n_all, t_all, q_all, inv_all

    def to_dict(self) -> dict:
        parent_map = {
            str(self.node_names[i]): str(self.node_names[int(self.parent[i])])
            for i in range(self.n_nodes - 1)
        }
        tier_specs = [
            [t_name, [str(self.node_names[int(i)]) for i in self.tier_nodes[t_name]]]
            for t_name in self.tier_names
        ]
        return {
            "leaf_names": self.leaf_names.tolist(),
            "parent_map": parent_map,
            "tier_specs": tier_specs,
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> CellTypeTree:
        return cls._build(
            leaf_names=np.asarray(payload["leaf_names"], dtype=str),
            parent_map=payload["parent_map"],
            tier_specs=[(t, list(nms)) for t, nms in payload["tier_specs"]],
        )


def _tiers_from_parent_map(
    leaf_names: np.ndarray, parent_map: Mapping[str, str], leaf_col: str
) -> list[tuple[str, list[str]]]:
    """Infer exact root-depth ``1..D`` antichain tier specs from a ``{child: parent}`` map.

    Every tier ``d`` consists of all nodes at depth ``d`` from root UNION all leaves whose
    depth is ``< d``, guaranteeing an exact leaf partition at every tier on mixed-depth trees.
    """
    leaf_set = {str(x) for x in leaf_names}
    depth: dict[str, int] = {ROOT_NAME: 0}

    def _get_depth(nm: str, visiting: set[str]) -> int:
        if nm in depth:
            return depth[nm]
        if nm in visiting:
            raise ValueError(f"Cycle detected in identity_tree at {nm!r}")
        if nm not in parent_map:
            raise ValueError(f"Node {nm!r} missing from parent_map")
        visiting.add(nm)
        d_val = 1 + _get_depth(str(parent_map[nm]), visiting)
        visiting.remove(nm)
        depth[nm] = d_val
        return d_val

    all_nodes = sorted(set(parent_map.keys()) | leaf_set)
    for nm in all_nodes:
        _get_depth(nm, set())

    max_d = max((depth[nm] for nm in all_nodes), default=1)
    if max_d <= 1:
        return [(leaf_col, sorted(leaf_set))]

    specs: list[tuple[str, list[str]]] = []
    for d in range(1, max_d + 1):
        nodes_d = sorted(
            nm for nm in all_nodes if depth[nm] == d or (nm in leaf_set and depth[nm] < d)
        )
        if d == max_d:
            t_name = leaf_col
        elif max_d == 2:
            t_name = "coarse"
        else:
            t_name = f"level_{d}"
        specs.append((t_name, nodes_d))
    return specs


# Exogenous Level-1 sampling variance (Clash 3 Resolution + B4 Guard) ----------
def compute_level1_variance(
    counts: np.ndarray,
    sse: np.ndarray,
    sum_inv_lib: np.ndarray | None = None,
    *,
    normalized: bool = False,
    min_donors_trend: int = 5,
    min_df_trend: int = 10,
    tree: CellTypeTree | None = None,
    sums: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exogenous depth-trend Level-1 variance ``v_{sv,r} = (a*mean(1/l) + b)/n``.

    Uses exact closed-form 2-variable ``(n - 1)``-weighted NNLS across samples with
    ``n >= 2``, collapsing to pooled ``sigma_hat^2 / n`` whenever ``normalized=True``,
    support is sparse, or depth is flat. When a leaf has ``counts <= 1`` everywhere
    (``tot_df == 0``), or when all ``n >= 2`` samples have zero within-sample SSE while
    donor means still vary across samples (e.g., nonzero singletons), inherits pooled cell
    variance from the lowest informative ancestor (or cross-node median) rather than
    ``1e-12``, preventing ``prec=1e12`` explosion on noisy singletons while keeping truly
    constant-zero leaves unaffected by active siblings.
    """
    s_n, m_n = counts.shape
    r_n = sse.shape[2]
    a_mat = np.zeros((m_n, r_n), dtype=np.float64)
    b_mat = np.full((m_n, r_n), np.nan, dtype=np.float64)
    v_mat = np.full((s_n, m_n, r_n), np.inf, dtype=np.float64)
    has_df = np.zeros(m_n, dtype=bool)
    needs_fallback = np.zeros((m_n, r_n), dtype=bool)

    has_depth = (not normalized) and (sum_inv_lib is not None)
    mean_inv = np.zeros((s_n, m_n), dtype=np.float64)
    if has_depth:
        pos_n = counts > 0
        np.divide(sum_inv_lib, counts, out=mean_inv, where=pos_n)

    for v in range(m_n):
        n_v = counts[:, v]
        gt1 = n_v >= 2
        w_df = np.maximum(n_v[gt1] - 1, 0).astype(np.float64)
        tot_df = float(w_df.sum())
        if tot_df <= 0.0:
            continue
        has_df[v] = True
        n_gt1 = int(gt1.sum())
        x_v = mean_inv[gt1, v] if has_depth else np.zeros(n_gt1, dtype=np.float64)
        depth_varies = has_depth and n_gt1 >= min_donors_trend and tot_df >= min_df_trend
        if depth_varies:
            x_bar = float((w_df @ x_v) / tot_df)
            x_var = float((w_df @ ((x_v - x_bar) ** 2)) / tot_df)
            depth_varies = x_var > 1e-12 * max(x_bar * x_bar, 1.0)

        pos_v = n_v >= 1
        n_pos_v = int(pos_v.sum())
        for r in range(r_n):
            y_v = sse[gt1, v, r] / w_df
            pooled = float((w_df @ y_v) / tot_df)
            if pooled <= MIN_VAR_FLOOR and sums is not None and n_pos_v >= 2:
                means_v = sums[pos_v, v, r] / n_v[pos_v]
                if np.isfinite(means_v).all() and float(np.ptp(means_v)) > 1e-12:
                    needs_fallback[v, r] = True
            if not depth_varies:
                a_hat = 0.0
                b_hat = max(pooled, MIN_VAR_FLOOR)
            else:
                a_hat, b_hat = _weighted_nnls_2var(w_df, x_v, y_v, pooled)
            a_mat[v, r] = a_hat
            b_mat[v, r] = b_hat

    # Resolve all-singleton nodes (tot_df == 0) via ancestor pooled variance fallback (B4).
    if (~has_df).any():
        # Compute cross-node fallback per feature from nodes with tot_df > 0.
        fallback_b = np.full(r_n, MIN_VAR_FLOOR, dtype=np.float64)
        if has_df.any():
            for r in range(r_n):
                vals_r = b_mat[has_df, r]
                fin_r = vals_r[np.isfinite(vals_r) & (vals_r > 0.0)]
                if len(fin_r) > 0:
                    fallback_b[r] = float(np.median(fin_r))
        for v in np.flatnonzero(~has_df):
            inherited = False
            if tree is not None and m_n == tree.n_nodes:
                cur = int(tree.parent[v])
                while cur >= 0:
                    if has_df[cur]:
                        a_mat[v, :] = a_mat[cur, :]
                        b_mat[v, :] = b_mat[cur, :]
                        inherited = True
                        break
                    cur = int(tree.parent[cur])
            if not inherited:
                a_mat[v, :] = 0.0
                b_mat[v, :] = fallback_b

    # Resolve nonzero-singleton trap: nodes with sse == 0 on n >= 2 samples whose donor
    # means still vary across samples inherit informative ancestor/cross-node cell variance.
    if needs_fallback.any():
        for r in range(r_n):
            bad_v = np.flatnonzero(needs_fallback[:, r])
            if len(bad_v) == 0:
                continue
            good_mask = (
                has_df
                & (~needs_fallback[:, r])
                & np.isfinite(b_mat[:, r])
                & (b_mat[:, r] > MIN_VAR_FLOOR)
            )
            fb_r = float(np.median(b_mat[good_mask, r])) if good_mask.any() else MIN_VAR_FLOOR
            for v in bad_v:
                inherited = False
                if tree is not None and m_n == tree.n_nodes:
                    cur = int(tree.parent[v])
                    while cur >= 0:
                        if good_mask[cur]:
                            a_mat[v, r] = a_mat[cur, r]
                            b_mat[v, r] = b_mat[cur, r]
                            inherited = True
                            break
                        cur = int(tree.parent[cur])
                if not inherited:
                    a_mat[v, r] = 0.0
                    b_mat[v, r] = fb_r

    for v in range(m_n):
        n_v = counts[:, v]
        pos = n_v >= 1
        if not pos.any():
            continue
        for r in range(r_n):
            a_hat = float(a_mat[v, r])
            b_hat = max(float(b_mat[v, r]), MIN_VAR_FLOOR)
            b_mat[v, r] = b_hat
            if has_depth and a_hat > 0.0:
                cell_var = np.maximum(a_hat * mean_inv[pos, v] + b_hat, MIN_VAR_FLOOR)
            else:
                cell_var = np.full(int(pos.sum()), b_hat, dtype=np.float64)
            v_mat[pos, v, r] = cell_var / n_v[pos]

    return v_mat, a_mat, b_mat


def _weighted_nnls_2var(
    w: np.ndarray, x: np.ndarray, y: np.ndarray, pooled_y: float
) -> tuple[float, float]:
    """Exact closed-form 2-variable weighted NNLS minimizing ``sum w_i (y_i - a x_i - b)^2``."""
    sw = float(w.sum())
    sx = float(w @ x)
    sy = float(w @ y)
    sxx = float(w @ (x * x))
    sxy = float(w @ (x * y))
    det = sw * sxx - sx * sx

    candidates: list[tuple[float, float]] = [(0.0, max(pooled_y, 0.0))]
    if sxx > 1e-18:
        candidates.append((max(sxy / sxx, 0.0), 0.0))
    if det > 1e-18:
        a_u = (sw * sxy - sx * sy) / det
        b_u = (sxx * sy - sx * sxy) / det
        if a_u >= 0.0 and b_u >= 0.0:
            candidates.append((a_u, b_u))

    best_a, best_b = 0.0, max(pooled_y, MIN_VAR_FLOOR)
    best_obj = np.inf
    for a_c, b_c in candidates:
        res = y - (a_c * x + b_c)
        obj = float(w @ (res * res))
        if obj < best_obj:
            best_obj = obj
            best_a, best_b = a_c, b_c
    if best_a == 0.0 and best_b < MIN_VAR_FLOOR:
        best_b = MIN_VAR_FLOOR
    return float(best_a), float(best_b)


# Immutable extract-and-detach sufficient statistics ---------------------------
@dataclass(frozen=True)
class SufficientStats:
    """Immutable sample x leaf sufficient statistics detached from ``AnnData``."""

    tree: CellTypeTree
    sample_ids: np.ndarray
    donor_ids: np.ndarray
    sample_obs: pd.DataFrame
    feature_names: np.ndarray
    counts: np.ndarray  # (S, L) int64
    sums: np.ndarray  # (S, L, R) float64
    sse: np.ndarray  # (S, L, R) float64
    sum_inv_lib: np.ndarray | None  # (S, L) float64 or None
    normalized: bool = False
    diagnostics: dict = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(len(self.sample_ids))

    @property
    def n_donors(self) -> int:
        return int(len(np.unique(self.donor_ids)))

    @property
    def is_longitudinal(self) -> bool:
        return self.n_donors < self.n_samples

    @property
    def n_features(self) -> int:
        return int(len(self.feature_names))

    def roll_up(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Return full-tree ``(counts, sums, sse, sum_inv_lib)`` across all ``M`` nodes."""
        return self.tree.roll_up(self.counts, self.sums, self.sse, self.sum_inv_lib)

    def node_means(self, node_counts: np.ndarray, node_sums: np.ndarray) -> np.ndarray:
        """Return ``(S, M, R)`` observed sample-node means (``NaN`` where ``n == 0``)."""
        out = np.full(node_sums.shape, np.nan, dtype=np.float64)
        pos = node_counts > 0
        np.divide(node_sums, node_counts[:, :, None], out=out, where=pos[:, :, None])
        return out

    def subset_samples(self, mask: np.ndarray) -> SufficientStats:
        """Return a detached copy restricted to ``mask`` samples."""
        keep = np.asarray(mask, dtype=bool)
        if keep.shape != (self.n_samples,):
            raise ValueError("Sample mask shape mismatch")
        return SufficientStats(
            tree=self.tree,
            sample_ids=self.sample_ids[keep].copy(),
            donor_ids=self.donor_ids[keep].copy(),
            sample_obs=self.sample_obs.iloc[keep].copy(),
            feature_names=self.feature_names.copy(),
            counts=self.counts[keep].copy(),
            sums=self.sums[keep].copy(),
            sse=self.sse[keep].copy(),
            sum_inv_lib=None if self.sum_inv_lib is None else self.sum_inv_lib[keep].copy(),
            normalized=self.normalized,
            diagnostics=dict(self.diagnostics),
        )

    def save(self, out_dir: str | Path) -> Path:
        """Persist sufficient statistics & manifest to ``out_dir`` (zero ``.h5ad`` dependency)."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "sample_ids": np.asarray([str(x) for x in self.sample_ids], dtype=str),
            "donor_ids": np.asarray([str(x) for x in self.donor_ids], dtype=str),
            "feature_names": np.asarray([str(x) for x in self.feature_names], dtype=str),
            "counts": self.counts,
            "sums": self.sums,
            "sse": self.sse,
            "normalized": np.array([self.normalized], dtype=bool),
        }
        if self.sum_inv_lib is not None:
            arrays["sum_inv_lib"] = self.sum_inv_lib
        np.savez_compressed(out / "sufficient_stats.npz", **arrays)
        self.sample_obs.to_csv(out / "sample_obs.csv", index=True)
        (out / "tree.json").write_text(
            json.dumps(self.tree.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        (out / "stream_diagnostics.json").write_text(
            json.dumps(self.diagnostics, indent=2, default=str) + "\n", encoding="utf-8"
        )
        obs_dtypes = {
            str(col): (
                "float64"
                if pd.api.types.is_float_dtype(self.sample_obs[col])
                else (
                    "int64"
                    if pd.api.types.is_integer_dtype(self.sample_obs[col])
                    else ("bool" if pd.api.types.is_bool_dtype(self.sample_obs[col]) else "str")
                )
            )
            for col in self.sample_obs.columns
        }
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "n_samples": self.n_samples,
            "n_donors": self.n_donors,
            "n_leaves": self.tree.n_leaves,
            "n_features": self.n_features,
            "sample_obs_dtypes": obs_dtypes,
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, in_dir: str | Path) -> SufficientStats:
        """Reload persisted ``SufficientStats`` offline, preserving string IDs like ``'001'``."""
        src = Path(in_dir)
        tree = CellTypeTree.from_dict(json.loads((src / "tree.json").read_text(encoding="utf-8")))
        manifest_path = src / "manifest.json"
        obs_dtypes: dict[str, str] = {}
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            obs_dtypes = manifest.get("sample_obs_dtypes", {})

        # Preserve exact string index (e.g. "001") and string metadata columns (B10).
        col_dtypes: dict[int | str, object] = {0: str}
        for col, dt in obs_dtypes.items():
            if dt == "str":
                col_dtypes[col] = str
        sample_obs = pd.read_csv(src / "sample_obs.csv", index_col=0, dtype=col_dtypes)
        sample_obs.index = sample_obs.index.astype(str)
        diag = json.loads((src / "stream_diagnostics.json").read_text(encoding="utf-8"))
        with np.load(src / "sufficient_stats.npz", allow_pickle=False) as z:
            sample_ids = np.asarray([str(x) for x in z["sample_ids"]], dtype=str)
            donor_ids = np.asarray([str(x) for x in z["donor_ids"]], dtype=str)
            feature_names = np.asarray([str(x) for x in z["feature_names"]], dtype=str)
            counts = z["counts"].astype(np.int64)
            sums = z["sums"].astype(np.float64)
            sse = z["sse"].astype(np.float64)
            sum_inv_lib = z["sum_inv_lib"].astype(np.float64) if "sum_inv_lib" in z else None
            normalized = bool(z["normalized"][0])
        return cls(
            tree=tree,
            sample_ids=sample_ids,
            donor_ids=donor_ids,
            sample_obs=sample_obs.reindex(sample_ids),
            feature_names=feature_names,
            counts=counts,
            sums=sums,
            sse=sse,
            sum_inv_lib=sum_inv_lib,
            normalized=normalized,
            diagnostics=diag,
        )


# Chan's exact single-pass online merge ----------------------------------------
def _merge_chunk_into_stats(
    counts: np.ndarray,
    means: np.ndarray,
    sse: np.ndarray,
    sum_inv_lib: np.ndarray | None,
    *,
    flat_idx: np.ndarray,
    scores: np.ndarray,
    inv_lib: np.ndarray | None,
    n_slots: int,
) -> None:
    """Exact Chan parallel-batch merge of one cell chunk into ``(counts, means, sse)``."""
    n_b = np.bincount(flat_idx, minlength=n_slots).astype(np.int64)
    active = n_b > 0
    if not active.any():
        return
    r_n = scores.shape[1]

    # Shift chunk scores by chunk column mean for floating-point stability.
    shift = scores.mean(axis=0)
    shifted = scores - shift[None, :]
    mean_b = np.zeros((n_slots, r_n), dtype=np.float64)
    sse_b = np.zeros((n_slots, r_n), dtype=np.float64)
    for r in range(r_n):
        xr = shifted[:, r]
        s_b = np.bincount(flat_idx, weights=xr, minlength=n_slots)
        m_b_s = np.zeros(n_slots, dtype=np.float64)
        np.divide(s_b, n_b, out=m_b_s, where=active)
        resid = xr - m_b_s[flat_idx]
        sse_b[:, r] = np.bincount(flat_idx, weights=resid * resid, minlength=n_slots)
        mean_b[active, r] = m_b_s[active] + shift[r]

    n_a = counts.copy()
    n_new = n_a + n_b
    both = (n_a > 0) & active
    only_b = (n_a == 0) & active

    if only_b.any():
        means[only_b] = mean_b[only_b]
        sse[only_b] = sse_b[only_b]
    if both.any():
        na_f = n_a[both].astype(np.float64)[:, None]
        nb_f = n_b[both].astype(np.float64)[:, None]
        nt_f = n_new[both].astype(np.float64)[:, None]
        delta = mean_b[both] - means[both]
        means[both] = means[both] + delta * (nb_f / nt_f)
        sse[both] = sse[both] + sse_b[both] + (delta * delta) * (na_f * nb_f / nt_f)

    counts[:] = n_new
    if sum_inv_lib is not None and inv_lib is not None:
        sum_inv_lib[:] += np.bincount(flat_idx, weights=inv_lib, minlength=n_slots)


def _auto_sample_constant_cols(
    obs: pd.DataFrame,
    sample_col_vals: np.ndarray,
    exclude: set[str],
) -> list[str]:
    """Identify all ``obs`` columns that are constant within every sample (allowing NaN)."""
    const_cols: list[str] = []
    # Precompute sample group index once for fast vectorized constancy checks.
    _, inv = np.unique(sample_col_vals, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    inv_s = inv[order]
    # First index of each sample group in sorted order:
    first_pos = np.empty(len(inv_s), dtype=np.int64)
    starts = np.concatenate(([0], np.flatnonzero(inv_s[1:] != inv_s[:-1]) + 1))
    counts_g = np.diff(np.concatenate((starts, [len(inv_s)])))
    first_pos[:] = np.repeat(starts, counts_g)

    for col in obs.columns:
        if col in exclude:
            continue
        ser = obs[col]
        if isinstance(ser.dtype, pd.CategoricalDtype):
            codes = ser.cat.codes.to_numpy()[order]
            if np.all(codes == codes[first_pos]):
                const_cols.append(col)
        else:
            vals = ser.to_numpy()[order]
            first_vals = vals[first_pos]
            # Handle NaN == NaN cleanly for both float and object columns.
            na_v = pd.isna(vals)
            na_f = pd.isna(first_vals)
            same = (na_v & na_f) | ((~na_v) & (~na_f) & (vals == first_vals))
            if bool(np.all(same)):
                const_cols.append(col)
    return const_cols


def _extract_sample_obs(
    obs: pd.DataFrame,
    sample_col_vals: np.ndarray,
    donor_col_vals: np.ndarray,
    sample_ids: np.ndarray,
    meta_cols: str | Sequence[str],
    *,
    exclude_auto: set[str] | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Validate sample-constancy of donor ID and metadata columns (sample-consistent NaN ok)."""
    df_tmp = pd.DataFrame({"__sample__": sample_col_vals, "__donor__": donor_col_vals})
    if df_tmp.groupby("__sample__")["__donor__"].nunique().max() > 1:
        raise ValueError("Each sample_key must map to a single biological donor_key")
    donor_by_sample = np.asarray(
        [
            str(x)
            for x in df_tmp.drop_duplicates("__sample__")
            .set_index("__sample__")["__donor__"]
            .reindex(sample_ids)
        ],
        dtype=str,
    )

    if isinstance(meta_cols, str):
        if meta_cols == "auto":
            cols_keep = _auto_sample_constant_cols(obs, sample_col_vals, exclude_auto or set())
        else:
            meta_cols = [meta_cols]
            cols_keep = []
    else:
        cols_keep = []

    if not (isinstance(meta_cols, str) and meta_cols == "auto"):
        for col in dict.fromkeys(meta_cols):
            if col not in obs.columns:
                raise KeyError(f"Metadata column {col!r} not found in obs")
            nunq = obs.groupby(sample_col_vals, observed=True)[col].nunique(dropna=False)
            if int(nunq.max()) > 1:
                raise ValueError(
                    f"Metadata column {col!r} varies within a sample; must be constant"
                )
            cols_keep.append(col)

    if cols_keep:
        sub = obs[cols_keep].copy()
        for col in cols_keep:
            if isinstance(sub[col].dtype, pd.CategoricalDtype):
                sub[col] = sub[col].cat.remove_unused_categories()
        sub["__sample__"] = sample_col_vals
        sample_obs = sub.drop_duplicates("__sample__").set_index("__sample__").reindex(sample_ids)
    else:
        sample_obs = pd.DataFrame(index=pd.Index(sample_ids, name="__sample__"))
    sample_obs.index.name = "sample_id"
    return donor_by_sample, sample_obs


# High-level constructors ------------------------------------------------------
def stream_from_scores(
    scores: np.ndarray,
    obs: pd.DataFrame,
    donor_key: str,
    identity_key: str | Sequence[str],
    *,
    sample_key: str | None = None,
    meta_cols: str | Sequence[str] = (),
    feature_names: Sequence[str] | None = None,
    identity_tree: Mapping[str, str] | None = None,
    on_collision: str = "error",
    missing_tokens: Sequence[str] = DEFAULT_MISSING_TOKENS,
    size_factors: np.ndarray | None = None,
    normalized: bool = True,
    chunk_size: int = 16_384,
) -> SufficientStats:
    """Stream a cell-by-feature score matrix into detached ``SufficientStats``."""
    arr = scores.toarray() if sparse.issparse(scores) else np.asarray(scores, dtype=np.float64)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_cells, r_n = arr.shape
    if len(obs) != n_cells:
        raise ValueError(f"scores rows ({n_cells}) != obs rows ({len(obs)})")
    if not np.isfinite(arr).all():
        raise ValueError("scores contains NaN or infinite values")

    if donor_key not in obs.columns or obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} missing or contains NaNs")
    donor_vals = obs[donor_key].astype(str).to_numpy()
    if sample_key is None:
        sample_vals = donor_vals
    else:
        if sample_key not in obs.columns or obs[sample_key].isna().any():
            raise ValueError(f"sample_key {sample_key!r} missing or contains NaNs")
        sample_vals = obs[sample_key].astype(str).to_numpy()

    tree, leaf_codes = CellTypeTree.from_obs(
        obs,
        identity_key,
        identity_tree=identity_tree,
        on_collision=on_collision,
        missing_tokens=missing_tokens,
    )
    sample_ids_raw, sample_codes = np.unique(sample_vals, return_inverse=True)
    sample_ids = np.asarray([str(x) for x in sample_ids_raw], dtype=str)
    id_cols = {identity_key} if isinstance(identity_key, str) else set(identity_key)
    donor_ids, sample_obs = _extract_sample_obs(
        obs, sample_vals, donor_vals, sample_ids, meta_cols, exclude_auto=id_cols
    )

    s_n, l_n = len(sample_ids), tree.n_leaves
    n_slots = s_n * l_n
    counts = np.zeros(n_slots, dtype=np.int64)
    means = np.zeros((n_slots, r_n), dtype=np.float64)
    sse = np.zeros((n_slots, r_n), dtype=np.float64)
    inv_all: np.ndarray | None = None
    inv_cells: np.ndarray | None = None
    if size_factors is not None:
        sf = np.asarray(size_factors, dtype=np.float64)
        if sf.shape != (n_cells,) or not np.isfinite(sf).all() or (sf <= 0).any():
            raise ValueError("size_factors must be finite positive floats matching n_cells")
        inv_cells = 1.0 / sf
        inv_all = np.zeros(n_slots, dtype=np.float64)

    for start in range(0, n_cells, chunk_size):
        stop = min(start + chunk_size, n_cells)
        flat = sample_codes[start:stop] * l_n + leaf_codes[start:stop]
        _merge_chunk_into_stats(
            counts,
            means,
            sse,
            inv_all,
            flat_idx=flat,
            scores=arr[start:stop],
            inv_lib=None if inv_cells is None else inv_cells[start:stop],
            n_slots=n_slots,
        )

    counts_2d = counts.reshape(s_n, l_n)
    means_3d = means.reshape(s_n, l_n, r_n)
    sums_3d = means_3d * counts_2d[:, :, None]
    sse_3d = sse.reshape(s_n, l_n, r_n)
    inv_2d = None if inv_all is None else inv_all.reshape(s_n, l_n)

    f_names = (
        np.array([f"P{i + 1}" for i in range(r_n)], dtype=str)
        if feature_names is None
        else np.asarray([str(x) for x in feature_names], dtype=str)
    )
    return SufficientStats(
        tree=tree,
        sample_ids=sample_ids,
        donor_ids=donor_ids,
        sample_obs=sample_obs,
        feature_names=f_names,
        counts=counts_2d,
        sums=sums_3d,
        sse=sse_3d,
        sum_inv_lib=inv_2d,
        normalized=normalized,
        diagnostics={"source": "scores", "n_cells": int(n_cells)},
    )


def stream_from_anndata(
    adata,
    donor_key: str,
    identity_key: str | Sequence[str],
    *,
    gene_sets: Mapping[str, Sequence[str]] | None = None,
    scores_obsm: str | None = None,
    scores_obs: str | Sequence[str] | None = None,
    programmes=None,
    sample_key: str | None = None,
    meta_cols: str | Sequence[str] = "auto",
    identity_tree: Mapping[str, str] | None = None,
    on_collision: str = "error",
    missing_tokens: Sequence[str] = DEFAULT_MISSING_TOKENS,
    layer: str | None = None,
    use_raw: bool = False,
    gene_symbol_col: str | None = None,
    size_factors: str = "library",
    normalized: bool = False,
    modality: str = "rna",
    chunk_size: int = 8_192,
) -> SufficientStats:
    """Single-pass streaming of in-RAM or ``backed='r'`` AnnData into ``SufficientStats``.

    Detaches immediately from ``adata`` upon return. Supports curated ``gene_sets``,
    frozen ``DonorProgrammes``, ``scores_obsm`` (1D/2D/sparse/DataFrame), ``scores_obs``,
    and duck-typed ``MuData`` (selecting ``modality``).
    """
    adata = resolve_mudata_view(adata, modality=modality)
    obs = adata.obs
    if scores_obsm is not None:
        if scores_obsm not in adata.obsm:
            raise KeyError(f"scores_obsm {scores_obsm!r} not found in adata.obsm")
        mat = adata.obsm[scores_obsm]
        if isinstance(mat, pd.DataFrame):
            f_names = mat.columns.astype(str).tolist()
            arr = mat.to_numpy(dtype=np.float64)
        elif sparse.issparse(mat):
            arr = mat.toarray().astype(np.float64)
            f_names = [f"{scores_obsm}_{i + 1}" for i in range(arr.shape[1])]
        else:
            arr = np.asarray(mat, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            f_names = [f"{scores_obsm}_{i + 1}" for i in range(arr.shape[1])]
        return stream_from_scores(
            arr,
            obs,
            donor_key,
            identity_key,
            sample_key=sample_key,
            meta_cols=meta_cols,
            feature_names=f_names,
            identity_tree=identity_tree,
            on_collision=on_collision,
            missing_tokens=missing_tokens,
            normalized=True,
            chunk_size=chunk_size,
        )

    if scores_obs is not None:
        s_cols = [scores_obs] if isinstance(scores_obs, str) else list(scores_obs)
        missing_c = [c for c in s_cols if c not in obs.columns]
        if missing_c:
            raise KeyError(f"scores_obs columns not found in adata.obs: {missing_c}")
        arr = obs[s_cols].to_numpy(dtype=np.float64)
        return stream_from_scores(
            arr,
            obs,
            donor_key,
            identity_key,
            sample_key=sample_key,
            meta_cols=meta_cols,
            feature_names=s_cols,
            identity_tree=identity_tree,
            on_collision=on_collision,
            missing_tokens=missing_tokens,
            normalized=True,
            chunk_size=chunk_size,
        )

    if gene_sets is None and programmes is None:
        raise ValueError("Provide one of gene_sets, programmes, scores_obsm, or scores_obs")

    x_mat, var_names = resolve_matrix(
        adata, layer=layer, use_raw=use_raw, gene_symbol_col=gene_symbol_col
    )
    if normalized:
        check_finite_matrix(x_mat)
    else:
        try:
            check_raw_counts(x_mat)
        except ValueError as err:
            hints = []
            if layer is None and "counts" in getattr(adata, "layers", {}):
                hints.append("layer='counts'")
            if not use_raw and getattr(adata, "raw", None) is not None:
                hints.append("use_raw=True")
            hint_s = f" (try {', '.join(hints)} or normalized=True)" if hints else ""
            raise ValueError(f"{err}{hint_s}") from err

    if donor_key not in obs.columns or obs[donor_key].isna().any():
        raise ValueError(f"donor_key {donor_key!r} missing or contains NaNs")
    donor_vals = obs[donor_key].astype(str).to_numpy()
    sample_vals = donor_vals if sample_key is None else obs[sample_key].astype(str).to_numpy()
    if sample_key is not None and obs[sample_key].isna().any():
        raise ValueError(f"sample_key {sample_key!r} contains NaNs")

    tree, leaf_codes = CellTypeTree.from_obs(
        obs,
        identity_key,
        identity_tree=identity_tree,
        on_collision=on_collision,
        missing_tokens=missing_tokens,
    )
    sample_ids_raw, sample_codes = np.unique(sample_vals, return_inverse=True)
    sample_ids = np.asarray([str(x) for x in sample_ids_raw], dtype=str)
    id_cols = {identity_key} if isinstance(identity_key, str) else set(identity_key)
    donor_ids, sample_obs = _extract_sample_obs(
        obs, sample_vals, donor_vals, sample_ids, meta_cols, exclude_auto=id_cols
    )

    n_cells = int(x_mat.shape[0])
    var_arr = np.asarray([str(g) for g in var_names], dtype=str)
    lookup = {g: i for i, g in enumerate(var_arr)}
    gene_match_diag: dict[str, dict[str, int | float]] = {}

    # Build feature projection W: (n_sel_genes, R) + optional center offset.
    if programmes is not None:
        prog_genes = [str(g) for g in programmes.genes]
        w_raw = np.asarray(programmes.weights, dtype=np.float64)
        custom_fn = getattr(programmes, "feature_names", None)
        if custom_fn is not None and len(custom_fn) == w_raw.shape[0]:
            f_names = np.asarray([str(x) for x in custom_fn], dtype=str)
        else:
            f_names = np.array([f"P{i + 1}" for i in range(w_raw.shape[0])], dtype=str)
        allow_missing = bool(getattr(programmes, "allow_missing_genes", False))

        if allow_missing:
            present_mask = np.array([g in lookup for g in prog_genes], dtype=bool)
            upper_lookup = {g.upper() for g in var_arr}
            partial_progs: list[tuple[str, int, int]] = []
            for r_i, p_nm in enumerate(f_names.tolist()):
                nz = w_raw[r_i] > 0.0
                req_genes = [prog_genes[j] for j in np.flatnonzero(nz)]
                n_req = len(req_genes)
                n_matched = int((nz & present_mask).sum())
                gene_match_diag[str(p_nm)] = {
                    "matched": n_matched,
                    "requested": n_req,
                    "match_frac": n_matched / max(n_req, 1),
                }
                if n_matched == 0:
                    case_hits = sum(1 for g in req_genes if g.upper() in upper_lookup)
                    hint = ""
                    if case_hits > 0:
                        hint = (
                            " (found case-insensitive matches: check human UPPER vs mouse "
                            "TitleCase)"
                        )
                    elif any(g.startswith("ENS") for g in var_arr[:20]):
                        hint = " (var_names look like Ensembl IDs: pass gene_symbol_col=...)"
                    raise ValueError(
                        f"Weighted programme {p_nm!r} has no genes present in AnnData{hint}"
                    )
                if n_matched < n_req:
                    partial_progs.append((str(p_nm), n_matched, n_req))
            if partial_progs:
                min_frac = min(m / max(q, 1) for _, m, q in partial_progs)
                warnings.warn(
                    f"{len(partial_progs)}/{len(f_names)} weighted programmes had partial gene "
                    f"overlap in AnnData (min matched fraction={min_frac:.2f}); weights were "
                    "renormalized over present genes (inspect diagnostics['gene_set_match']).",
                    UserWarning,
                    stacklevel=2,
                )
            sel_cols = np.array(
                [lookup[g] for g, ok in zip(prog_genes, present_mask, strict=True) if ok],
                dtype=np.int64,
            )
            w_sub = w_raw[:, present_mask].copy()
            row_sums = w_sub.sum(axis=1)
            w_sub /= np.maximum(row_sums[:, None], 1e-12)
            w_mat = w_sub.T
            offset = None
        else:
            missing = [g for g in prog_genes if g not in lookup]
            if missing:
                raise KeyError(f"Programme genes missing from AnnData: {missing[:5]}")
            sel_cols = np.array([lookup[g] for g in prog_genes], dtype=np.int64)
            w_mat = w_raw.T
            offset = (
                None
                if getattr(programmes, "center", None) is None
                else (np.asarray(programmes.center, dtype=np.float64) @ w_mat)
            )
        med_total = getattr(programmes, "median_total", None)
    else:
        assert gene_sets is not None
        sel_genes: list[str] = []
        set_names: list[str] = []
        set_gene_lists: list[list[str]] = []
        upper_lookup = {g.upper() for g in var_arr}
        for s_nm, g_list in gene_sets.items():
            uniq_in = list(dict.fromkeys(str(g) for g in g_list))
            matched = [g for g in uniq_in if g in lookup]
            gene_match_diag[str(s_nm)] = {
                "matched": len(matched),
                "requested": len(uniq_in),
                "match_frac": len(matched) / max(len(uniq_in), 1),
            }
            if not matched:
                case_hits = sum(1 for g in uniq_in if g.upper() in upper_lookup)
                hint = ""
                if case_hits > 0:
                    hint = " (found case-insensitive matches: check human UPPER vs mouse TitleCase)"
                elif any(g.startswith("ENS") for g in var_arr[:20]):
                    hint = " (var_names look like Ensembl IDs: pass gene_symbol_col=...)"
                raise ValueError(f"Gene set {s_nm!r} has no genes present in AnnData{hint}")
            set_names.append(str(s_nm))
            set_gene_lists.append(matched)
            sel_genes.extend(matched)
        uniq_sel = list(dict.fromkeys(sel_genes))
        sel_idx_map = {g: i for i, g in enumerate(uniq_sel)}
        sel_cols = np.array([lookup[g] for g in uniq_sel], dtype=np.int64)
        w_mat = np.zeros((len(uniq_sel), len(set_names)), dtype=np.float64)
        for r_i, g_list in enumerate(set_gene_lists):
            wt = 1.0 / len(g_list)
            for g in g_list:
                w_mat[sel_idx_map[g], r_i] = wt
        offset = None
        f_names = np.asarray(set_names, dtype=str)
        med_total = None

    # Compute library totals once in O(chunk) RAM; drop & warn zero-total cells (B10).
    sf_cells: np.ndarray | None = None
    keep_cell = np.ones(n_cells, dtype=bool)
    n_zero_total = 0
    if not normalized:
        totals = np.empty(n_cells, dtype=np.float64)
        for start in range(0, n_cells, chunk_size):
            stop = min(start + chunk_size, n_cells)
            blk = x_mat[start:stop]
            totals[start:stop] = (
                np.asarray(blk.sum(axis=1)).ravel()
                if sparse.issparse(blk)
                else np.asarray(blk, dtype=np.float64).sum(axis=1)
            )
        keep_cell = totals > 0.0
        n_zero_total = int((~keep_cell).sum())
        if n_zero_total > 0:
            warnings.warn(
                f"Dropping {n_zero_total} cells with zero total counts during streaming.",
                UserWarning,
                stacklevel=2,
            )
        if not keep_cell.any():
            raise ValueError("All cells have zero total counts")
        if med_total is None:
            med_total = float(np.median(totals[keep_cell]))
        sf_cells = np.where(keep_cell, totals / max(med_total, 1e-12), 1.0)
        if size_factors == "scran":
            from .donor import _backed_pooled_size_factors

            # Pool scran on coarsest multi-node tier with larger chunks so rare fine leaves
            # don't collapse to library-size fallback (B10).
            coarse_nodes = tree.tier_nodes[tree.tier_names[0]]
            leaf_to_coarse = np.zeros(tree.n_leaves, dtype=np.int64)
            for ci, nd in enumerate(coarse_nodes):
                leaf_to_coarse[tree.leaf_indices[int(nd)]] = ci
            scran_groups = leaf_to_coarse[leaf_codes]
            # Align programmes.reference strictly by gene name when present.
            prog_ref = None
            if programmes is not None and getattr(programmes, "reference", None) is not None:
                ref_arr = np.asarray(programmes.reference, dtype=np.float64)
                ref_genes = getattr(programmes, "reference_genes", None)
                if ref_genes is not None and len(ref_genes) == len(ref_arr):
                    if list(ref_genes) == var_arr.tolist():
                        prog_ref = ref_arr
                elif len(ref_arr) == len(var_arr):
                    prog_ref = ref_arr
            sf_cells, _, _ = _backed_pooled_size_factors(
                x_mat,
                scran_groups,
                chunk_size=max(chunk_size, 32_768),
                ref=prog_ref,
                med=med_total,
            )
        elif size_factors != "library":
            raise ValueError(f"size_factors must be 'library' or 'scran', got {size_factors!r}")

    s_n, l_n, r_n = len(sample_ids), tree.n_leaves, len(f_names)
    n_slots = s_n * l_n
    counts = np.zeros(n_slots, dtype=np.int64)
    means = np.zeros((n_slots, r_n), dtype=np.float64)
    sse = np.zeros((n_slots, r_n), dtype=np.float64)
    inv_all = None if normalized else np.zeros(n_slots, dtype=np.float64)

    is_backed = isinstance(x_mat, BackedRowView) or (
        not sparse.issparse(x_mat) and not isinstance(x_mat, np.ndarray)
    )
    for start in range(0, n_cells, chunk_size):
        stop = min(start + chunk_size, n_cells)
        keep_blk = keep_cell[start:stop]
        if not keep_blk.any():
            continue
        blk = x_mat[start:stop]
        if is_backed and not sparse.issparse(blk):
            blk = sparse.csr_matrix(blk)
        if not keep_blk.all():
            blk = blk[keep_blk]
        sf_blk = None if sf_cells is None else sf_cells[start:stop][keep_blk]

        if sparse.issparse(blk):
            sub = blk[:, sel_cols].tocsr().astype(np.float64)
            if not normalized:
                assert sf_blk is not None
                inv_sf = 1.0 / sf_blk
                sub = sparse.diags(inv_sf) @ sub
                sub.data = np.log1p(sub.data)
            sc = np.asarray(sub @ w_mat, dtype=np.float64)
        else:
            sub_d = np.asarray(blk[:, sel_cols], dtype=np.float64)
            if not normalized:
                assert sf_blk is not None
                sub_d = np.log1p(sub_d / sf_blk[:, None])
            sc = sub_d @ w_mat
        if offset is not None:
            sc = sc - offset[None, :]

        flat = sample_codes[start:stop][keep_blk] * l_n + leaf_codes[start:stop][keep_blk]
        inv_c = None if (normalized or sf_blk is None) else (1.0 / sf_blk)
        _merge_chunk_into_stats(
            counts,
            means,
            sse,
            inv_all,
            flat_idx=flat,
            scores=sc,
            inv_lib=inv_c,
            n_slots=n_slots,
        )

    counts_2d = counts.reshape(s_n, l_n)
    means_3d = means.reshape(s_n, l_n, r_n)
    sums_3d = means_3d * counts_2d[:, :, None]
    sse_3d = sse.reshape(s_n, l_n, r_n)
    inv_2d = None if inv_all is None else inv_all.reshape(s_n, l_n)

    return SufficientStats(
        tree=tree,
        sample_ids=sample_ids,
        donor_ids=donor_ids,
        sample_obs=sample_obs,
        feature_names=f_names,
        counts=counts_2d,
        sums=sums_3d,
        sse=sse_3d,
        sum_inv_lib=inv_2d,
        normalized=normalized,
        diagnostics={
            "source": "anndata",
            "n_cells": int(n_cells - n_zero_total),
            "n_zero_total_dropped": int(n_zero_total),
            "size_factors": "none" if normalized else size_factors,
            "is_backed": bool(is_backed),
            "gene_set_match": gene_match_diag,
        },
    )
