"""Chunked threshold-free 4-mode annotation QC audit for braidlet v1.0.

Implements the unanimous 6-panelist specifications from ``eschr_schist_panel_verdict.md``
and ``v1_hierarchical_and_blindspots_audit.md``:
  - ``annotation_audit``: 16k-row chunked streaming (<29 MiB at 1.25M cells) supporting
    4 input modes (leaf ``probs_obsm`` with DataFrame column alignment, per-tier scalar
    ``conf_obs_keys``, per-level ``tier_probs_obsm`` with coherence check, and zero-diag
    ``connectivities_obsp`` 1-step SpMM). Computes ESCHR top-2 margin ``u_i``, schist
    D-tier chain-rule entropy, active-edge dual exposure+batch drift (donor-clustered
    ``_lmm_gls`` / ``_ols``), static & differential analytical leakage bounds, within-leaf
    margin-activity gradient, and advisory unconfounded frontier ``F_qc``.
  - ``annotate_telescoping_qc``: Non-destructive bleed fragility guard on ``telescoping()``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse
from scipy import stats as sps

from ._core import bh_fdr
from ._gls import _design, _lmm_gls, _ols, _resolve_exposure
from ._stream import CellTypeTree

AUDIT_CHUNK_SIZE = 16_384
ACTIVE_EDGE_MIN = 0.01


@dataclass
class AnnotationAuditResult:
    """Structured multi-tier annotation audit output (all hard-tree estimators untouched)."""

    nodes: pd.DataFrame
    edges: pd.DataFrame
    tiers: pd.DataFrame
    recommended_frontier: pd.DataFrame
    margin_gradients: pd.DataFrame | None = None
    diagnostics: dict = field(default_factory=dict)


# Helper: 1-pass chunked iterator over probabilities / confidences -------------
def _align_prob_columns(
    mat, target_names: np.ndarray, *, label: str
) -> tuple[np.ndarray | None, bool]:
    """Return column permutation aligning ``mat`` to ``target_names``, or None if aligned."""
    if isinstance(mat, pd.DataFrame):
        cols = [str(c) for c in mat.columns]
        col_map = {c: i for i, c in enumerate(cols)}
        missing = [str(nm) for nm in target_names if str(nm) not in col_map]
        if missing:
            raise KeyError(
                f"{label} DataFrame missing {len(missing)} expected columns (e.g. {missing[:5]})"
            )
        perm = np.array([col_map[str(nm)] for nm in target_names], dtype=np.int64)
        return perm, True
    if mat.shape[1] != len(target_names):
        raise ValueError(
            f"{label} has {mat.shape[1]} columns, expected {len(target_names)} matching tree labels"
        )
    return None, False


def _encode_obs_key(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted string IDs and int64 codes without expanding Categorical to N strings."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = series.cat.codes.to_numpy(dtype=np.int64, copy=False)
        cats = np.asarray([str(x) for x in series.cat.categories], dtype=str)
        if len(codes) == 0 or (codes >= 0).all():
            present = np.unique(codes)
            present_str = cats[present]
            if len(np.unique(present_str)) == len(present_str):
                order = np.argsort(present_str, kind="mergesort")
                ids = present_str[order]
                remap = np.full(len(cats), -1, dtype=np.int64)
                remap[present[order]] = np.arange(len(ids), dtype=np.int64)
                return ids, remap[codes]
    vals = series.astype(str).to_numpy()
    raw_ids, inv = np.unique(vals, return_inverse=True)
    return np.asarray([str(x) for x in raw_ids], dtype=str), inv.astype(np.int64, copy=False)


def _donor_clustered_test(
    y_s: np.ndarray,
    ok_s: np.ndarray,
    x_des: np.ndarray | None,
    donor_ids: np.ndarray,
    *,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Run covariate-adjusted donor-clustered _lmm_gls (if U < S) or _ols on 1D vector."""
    if x_des is None or int(ok_s.sum()) < 4:
        return float("nan"), float("nan")
    y_use = np.where(ok_s, y_s, np.nan)[:, None]
    w_use = None if weights is None else np.where(ok_s, np.maximum(weights, 1e-12), np.nan)[:, None]
    is_long = len(np.unique(donor_ids[ok_s])) < int(ok_s.sum())
    if is_long:
        b1, se, _, dof = _lmm_gls(x_des, y_use, donor_ids, w=w_use, need_se=True)
    else:
        b1, se, _, dof = _ols(x_des, y_use, w=w_use, need_se=True)
    bv, sv, dfv = float(b1[0]), float(se[0]), float(dof[0])
    if not (np.isfinite(bv) and np.isfinite(sv) and sv > 0.0 and np.isfinite(dfv) and dfv > 0.0):
        return bv, float("nan")
    pv = float(2.0 * sps.t.sf(abs(bv / sv), df=max(dfv, 1.0)))
    return bv, pv


def _batch_omnibus_test(
    y_s: np.ndarray,
    ok_s: np.ndarray,
    batch_vals: np.ndarray | None,
    base_x: np.ndarray | None,
    donor_ids: np.ndarray,
) -> tuple[float, float, float]:
    """Nested omnibus F-test of batch effect given exposure+covariates (donor-collapsed if U<S)."""
    if batch_vals is None or int(ok_s.sum()) < 5:
        return float("nan"), float("nan"), float("nan")

    # Collapse repeated visits to donor means when longitudinal so F-test never pseudoreplicates.
    idx_ok = np.flatnonzero(ok_s)
    d_ok = donor_ids[idx_ok]
    b_ok = batch_vals[idx_ok]
    y_ok = y_s[idx_ok]
    uniq_d, inv_d = np.unique(d_ok, return_inverse=True)
    if len(uniq_d) < len(idx_ok):
        cnt_d = np.bincount(inv_d)
        y_u = np.bincount(inv_d, weights=y_ok) / np.maximum(cnt_d, 1)
        # Check if any donor spans multiple batches before collapsing to donor level.
        multi_batch = sum(1 for u in range(len(uniq_d)) if len(np.unique(b_ok[inv_d == u])) > 1)
        if multi_batch > 0:
            warnings.warn(
                f"Batch omnibus test collapsed {multi_batch} longitudinal donor(s) spanning "
                "multiple batches to their first observed batch; interpret batch_drift_flag "
                "cautiously for within-donor batch transitions.",
                UserWarning,
                stacklevel=3,
            )
        # First batch & base_x average per donor
        first_idx = np.array([int(np.flatnonzero(inv_d == u)[0]) for u in range(len(uniq_d))])
        b_u = b_ok[first_idx]
        x0_u = (
            np.ones((len(uniq_d), 1), dtype=np.float64)
            if base_x is None
            else np.column_stack(
                [
                    np.bincount(inv_d, weights=base_x[idx_ok, c]) / np.maximum(cnt_d, 1)
                    for c in range(base_x.shape[1])
                ]
            )
        )
    else:
        y_u = y_ok
        b_u = b_ok
        x0_u = (
            np.ones((len(idx_ok), 1), dtype=np.float64) if base_x is None else base_x[idx_ok].copy()
        )

    uniq_b = np.unique(b_u)
    if len(uniq_b) < 2:
        return float("nan"), float("nan"), float("nan")

    dum = pd.get_dummies(pd.Series(b_u).astype(str), drop_first=True).to_numpy(dtype=np.float64)
    x_full = np.hstack([x0_u, dum])
    r0 = int(np.linalg.matrix_rank(x0_u))
    r1 = int(np.linalg.matrix_rank(x_full))
    df_num = r1 - r0
    df_den = len(y_u) - r1
    if df_num <= 0 or df_den <= 1:
        return float("nan"), float("nan"), float("nan")

    coef0, *_ = np.linalg.lstsq(x0_u, y_u, rcond=None)
    coef1, *_ = np.linalg.lstsq(x_full, y_u, rcond=None)
    rss0 = float(np.sum((y_u - x0_u @ coef0) ** 2))
    rss1 = float(np.sum((y_u - x_full @ coef1) ** 2))
    tss = float(np.sum((y_u - y_u.mean()) ** 2))
    f_stat = max(((rss0 - rss1) / df_num) / max(rss1 / df_den, 1e-15), 0.0)
    p_val = float(sps.f.sf(f_stat, df_num, df_den))
    r2_inc = float(max(rss0 - rss1, 0.0) / max(tss, 1e-15))
    # Range across fitted batch effects (reference-invariant even under partial nesting).
    if r1 == r0 + dum.shape[1]:
        b_eff = np.concatenate([[0.0], coef1[-dum.shape[1] :]])
        b_range = float(np.ptp(b_eff))
    else:
        inc_pred = (x_full @ coef1) - (x0_u @ coef0)
        b_means = [float(np.mean(inc_pred[b_u == bv])) for bv in uniq_b]
        b_range = float(np.ptp(b_means))
    return b_range, r2_inc, p_val


def _cramers_v(a: np.ndarray, b: np.ndarray) -> float:
    """Bias-free Cramér's V association between two discrete vectors."""
    ct = pd.crosstab(pd.Series(a).astype(str), pd.Series(b).astype(str))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    n = float(ct.to_numpy().sum())
    if n <= 0:
        return 0.0
    chi2 = float(sps.chi2_contingency(ct, correction=False)[0])
    k = min(ct.shape) - 1
    return float(np.sqrt(max(chi2 / (n * max(k, 1)), 0.0)))


# Chunked 4-Mode Threshold-Free Annotation Audit (B9 / Spec 3) -----------------
def annotation_audit(
    obs: pd.DataFrame,
    tree: CellTypeTree,
    leaf_codes: np.ndarray,
    donor_key: str,
    *,
    probs=None,
    conf_obs_keys: Mapping[str, str] | None = None,
    tier_probs_obsm: Mapping[str, np.ndarray | pd.DataFrame] | None = None,
    connectivities: sparse.spmatrix | None = None,
    cell_scores: np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    node_means_ref: np.ndarray | None = None,
    sample_key: str | None = None,
    exposure_key: str | None = None,
    reference: str | None = None,
    contrast_groups: tuple[str, str] | None = None,
    batch_key: str | None = None,
    covariate_keys: Sequence[str] = (),
    chunk_size: int = AUDIT_CHUNK_SIZE,
) -> AnnotationAuditResult:
    """Streamed (<20 MiB at 1.25M cells), 4-mode, threshold-free multi-tier annotation audit.

    Supports:
      - Mode A: Leaf ``probs`` matrix/DataFrame ``(N, L)`` (or 1D leaf confidence array).
      - Mode B: Per-tier scalar confidence columns ``conf_obs_keys={tier_name: obs_col}``.
      - Mode C: Per-tier probability matrices ``tier_probs_obsm={tier_name: mat}`` (e.g. schist).
      - Mode D: Graph-only ``connectivities`` CSR (zero-diagonal 1-step SpMM ``D^-1 W Z``).
    """
    n_cells = len(obs)
    l_n = tree.n_leaves
    m_n = tree.n_nodes
    lc = np.asarray(leaf_codes, dtype=np.int64)
    if len(lc) != n_cells:
        raise ValueError("leaf_codes length must match obs rows")

    s_key = donor_key if sample_key is None else sample_key
    sample_ids, s_code = _encode_obs_key(obs[s_key])
    s_n = len(sample_ids)

    # Map sample -> biological donor ID and sample-level covariates/exposure/batch in O(N) time.
    first_cell_s = np.empty(s_n, dtype=np.int64)
    first_cell_s[s_code[::-1]] = np.arange(n_cells - 1, -1, -1, dtype=np.int64)
    donor_by_s = (
        sample_ids
        if sample_key is None
        else obs[donor_key].iloc[first_cell_s].astype(str).to_numpy()
    )

    # Build exposure design matrix cleanly (respecting keep_mask & NaNs!).
    x_exp = None
    x_base_for_batch = None
    keep_s = np.ones(s_n, dtype=bool)
    cov_cols = [c for c in covariate_keys if c in obs.columns and c != batch_key]
    exp_meta_diag: dict = {}

    if exposure_key is not None and exposure_key in obs.columns:
        exp_raw_s = obs[exposure_key].iloc[first_cell_s].to_numpy()
        valid_e = ~pd.isna(exp_raw_s)
        keep_s &= valid_e
        if int(keep_s.sum()) >= 4:
            s_sub = sample_ids[keep_s]
            exp_ser = pd.Series(exp_raw_s[keep_s], index=s_sub)
            km2, e_vec, is_cont, ref_l, alt_l = _resolve_exposure(
                s_sub, exp_ser, reference=reference, contrast_groups=contrast_groups
            )
            full_idx = np.flatnonzero(keep_s)
            keep_s = np.zeros(s_n, dtype=bool)
            keep_s[full_idx[km2]] = True
            cov_all = list(cov_cols)
            if batch_key is not None and batch_key in obs.columns:
                cov_all.append(batch_key)
            if cov_all:
                cdf_check = obs[cov_all].iloc[first_cell_s[keep_s]]
                ok_c = ~cdf_check.isna().any(axis=1).to_numpy()
                if not ok_c.all():
                    n_drop_c = int((~ok_c).sum())
                    warnings.warn(
                        f"annotation_audit dropped {n_drop_c} sample(s) with missing values in "
                        f"covariates/batch {cov_all} instead of discarding covariates.",
                        UserWarning,
                        stacklevel=2,
                    )
                    keep_idx = np.flatnonzero(keep_s)
                    keep_s = np.zeros(s_n, dtype=bool)
                    keep_s[keep_idx[ok_c]] = True
                    e_vec = e_vec[ok_c]
            if int(keep_s.sum()) >= 4:
                s_use = sample_ids[keep_s]
                cov_df = None
                if cov_all:
                    cov_df = obs[cov_all].iloc[first_cell_s[keep_s]].copy()
                    cov_df.index = s_use
                x_sub, _ = _design(e_vec, cov_df, s_use)
                x_exp = np.full((s_n, x_sub.shape[1]), np.nan, dtype=np.float64)
                x_exp[keep_s] = x_sub
                # Base design without batch for nested batch F-test:
                cov_nobatch = None
                if cov_cols:
                    cov_nobatch = obs[cov_cols].iloc[first_cell_s[keep_s]].copy()
                    cov_nobatch.index = s_use
                x_nb_sub, _ = _design(e_vec, cov_nobatch, s_use)
                x_base_for_batch = np.full((s_n, x_nb_sub.shape[1]), np.nan, dtype=np.float64)
                x_base_for_batch[keep_s] = x_nb_sub
                exp_meta_diag = {
                    "exposure_type": "continuous" if is_cont else "binary",
                    "ref": ref_l,
                    "alt": alt_l,
                }

    batch_s = None
    if batch_key is not None and batch_key in obs.columns:
        b_raw = obs[batch_key].iloc[first_cell_s]
        b_na = b_raw.isna().to_numpy()
        if b_na[keep_s].any():
            n_drop_b = int(b_na[keep_s].sum())
            warnings.warn(
                f"annotation_audit excluded {n_drop_b} sample(s) with missing batch_key="
                f"{batch_key!r} from batch drift tests.",
                UserWarning,
                stacklevel=2,
            )
            keep_s &= ~b_na
        if int(keep_s.sum()) >= 5:
            batch_s = b_raw.astype(str).to_numpy()
            if (
                exposure_key is not None
                and exposure_key in obs.columns
                and exp_meta_diag.get("exposure_type") == "binary"
            ):
                exp_vals_k = obs[exposure_key].iloc[first_cell_s[keep_s]].to_numpy()
                cv = _cramers_v(batch_s[keep_s], exp_vals_k)
                exp_meta_diag["batch_exposure_cramers_v"] = round(cv, 4)
                exp_meta_diag["batch_exposure_collinear"] = bool(cv > 0.5)

    # Determine input mode(s).
    mode_used = "unknown"
    calibrated_probs = True
    prob_perm: np.ndarray | None = None
    w_raw_csr: sparse.csr_matrix | None = None

    if probs is not None:
        if getattr(probs, "ndim", 2) == 1:
            mode_used = "leaf_scalar_conf"
        else:
            mode_used = "leaf_probs"
            prob_perm, _ = _align_prob_columns(probs, tree.leaf_names, label="probs")
    elif tier_probs_obsm is not None:
        mode_used = "tier_probs_obsm"
    elif connectivities is not None:
        mode_used = "connectivities_spmm"
        calibrated_probs = False
        w_raw_csr = (
            connectivities if sparse.isspmatrix_csr(connectivities) else connectivities.tocsr()
        )
    elif conf_obs_keys is not None:
        mode_used = "conf_obs_keys"
    else:
        raise ValueError("Provide one of probs, conf_obs_keys, tier_probs_obsm, or connectivities")

    # Precompute leaf -> node membership matrix M_node: (M-1, L) for fast per-tier roll-up.
    node_to_leaves = [tree.leaf_indices[v] for v in range(m_n - 1)]
    leaf_to_tier_node: dict[str, np.ndarray] = {}
    for t_nm in tree.tier_names:
        arr = np.empty(l_n, dtype=np.int64)
        for slot, nd in enumerate(tree.tier_nodes[t_nm]):
            arr[tree.leaf_indices[int(nd)]] = slot
        leaf_to_tier_node[t_nm] = arr

    # Streamed accumulators (tiny: O(S * M) + O(L * L) + optional O(S * active_edges)):
    cnt_sv = np.zeros((s_n, m_n - 1), dtype=np.int64)
    sum_conf_sv = np.zeros((s_n, m_n - 1), dtype=np.float64)
    sum_conf2_sv = np.zeros((s_n, m_n - 1), dtype=np.float64)
    sum_margin_sv = np.zeros((s_n, m_n - 1), dtype=np.float64)
    sum_ent_tier = {t_nm: 0.0 for t_nm in tree.tier_names}
    cnt_ent_tier = {t_nm: 0 for t_nm in tree.tier_names}

    # Leaf-level transitions S_{a->b} = sum_{i in a} q_{i, b} (global L x L) and
    # per-sample transitions when S*L*L*8 <= 32 MiB (else 2-pass active edges).
    trans_global = np.zeros((l_n, l_n), dtype=np.float64)
    first_tier_of_node: dict[int, int] = {}
    for ti, tn in enumerate(tree.tier_names):
        for nd in tree.tier_nodes[tn]:
            first_tier_of_node.setdefault(int(nd), ti)
    store_full_s_trans = (s_n * l_n * l_n * 8) <= 32 * 1024 * 1024
    trans_s = (
        np.zeros((s_n, l_n, l_n), dtype=np.float64)
        if (store_full_s_trans and mode_used in ("leaf_probs", "connectivities_spmm"))
        else None
    )

    # Optional within-leaf margin-activity Chan covariance accumulators (S, L, R):
    has_scores = cell_scores is not None
    r_n = 0
    if has_scores:
        sc_arr = np.asarray(cell_scores, dtype=np.float64)
        if sc_arr.ndim == 1:
            sc_arr = sc_arr[:, None]
        r_n = sc_arr.shape[1]
        n_sl = np.zeros((s_n, l_n), dtype=np.int64)
        sum_u_sl = np.zeros((s_n, l_n), dtype=np.float64)
        sum_u2_sl = np.zeros((s_n, l_n), dtype=np.float64)
        sum_y_sl = np.zeros((s_n, l_n, r_n), dtype=np.float64)
        sum_uy_sl = np.zeros((s_n, l_n, r_n), dtype=np.float64)
    else:
        sc_arr = None

    # Precompute tier-level alignment for Mode C (tier_probs_obsm):
    tier_c_perms: dict[str, np.ndarray | None] = {}
    coherence_l1_sum = 0.0
    coherence_n = 0
    if mode_used == "tier_probs_obsm":
        assert tier_probs_obsm is not None
        for t_nm in tree.tier_names:
            if t_nm in tier_probs_obsm:
                t_node_names = tree.node_names[tree.tier_nodes[t_nm]]
                p_c, _ = _align_prob_columns(
                    tier_probs_obsm[t_nm], t_node_names, label=f"tier_probs_obsm[{t_nm!r}]"
                )
                tier_c_perms[t_nm] = p_c

    # Single-pass chunked streaming over 16k rows ------------------------------
    def _extract_q_chunk(start: int, stop: int) -> np.ndarray | None:
        if mode_used == "leaf_probs":
            raw = (
                probs.iloc[start:stop].to_numpy(dtype=np.float64)
                if isinstance(probs, pd.DataFrame)
                else np.asarray(probs[start:stop], dtype=np.float64)
            )
            if prob_perm is not None:
                raw = raw[:, prob_perm]
            q_c = np.clip(raw, 0.0, 1.0)
            rs = q_c.sum(axis=1, keepdims=True)
            return np.divide(q_c, rs, out=np.zeros_like(q_c), where=rs > 0.0)
        if mode_used == "connectivities_spmm":
            assert w_raw_csr is not None
            blk_n = stop - start
            indptr = w_raw_csr.indptr[start : stop + 1]
            p0, p1 = int(indptr[0]), int(indptr[-1])
            q_blk = np.zeros((blk_n, l_n), dtype=np.float64)
            if p1 > p0:
                cols = w_raw_csr.indices[p0:p1]
                vals = np.asarray(w_raw_csr.data[p0:p1], dtype=np.float64)
                row_counts = np.diff(indptr)
                rows_local = np.repeat(np.arange(blk_n, dtype=np.int64), row_counts)
                keep = (cols != (rows_local + start)) & (vals != 0.0)
                if keep.any():
                    np.add.at(q_blk, (rows_local[keep], lc[cols[keep]]), vals[keep])
                    rs = q_blk.sum(axis=1, keepdims=True)
                    q_blk = np.divide(q_blk, rs, out=np.zeros_like(q_blk), where=rs > 0.0)
            return q_blk
        return None

    # Precompute leaf -> ancestor node indices for O(depth) accumulation per cell.
    leaf_anc_inc = [np.concatenate([[lf], tree.ancestors[lf]]) for lf in range(l_n)]

    for start in range(0, n_cells, chunk_size):
        stop = min(start + chunk_size, n_cells)
        s_blk = s_code[start:stop]
        lc_blk = lc[start:stop]
        blk_n = stop - start

        if mode_used in ("leaf_probs", "connectivities_spmm"):
            q_blk = _extract_q_chunk(start, stop)
            assert q_blk is not None
            row_ok = q_blk.sum(axis=1) > 1e-12  # drops isolated zero-degree cells in kNN mode

            # Leaf-level transitions S_{a->b}
            for a in range(l_n):
                ma = row_ok & (lc_blk == a)
                if not ma.any():
                    continue
                trans_global[a] += q_blk[ma].sum(axis=0)
                if trans_s is not None:
                    np.add.at(trans_s[:, a, :], s_blk[ma], q_blk[ma])

            # Per-tier probability roll-up, entropy H(T_t | i), and ESCHR top-2 margin u_i^(t)!
            u_leaf = np.zeros(blk_n, dtype=np.float64)
            for t_idx, t_nm in enumerate(tree.tier_names):
                t_nds = tree.tier_nodes[t_nm]
                k_t = len(t_nds)
                if k_t == l_n and np.array_equal(t_nds, np.arange(l_n)):
                    p_t = q_blk
                else:
                    p_t = np.zeros((blk_n, k_t), dtype=np.float64)
                    for slot, nd in enumerate(t_nds):
                        p_t[:, slot] = q_blk[:, node_to_leaves[int(nd)]].sum(axis=1)

                # Tier entropy H(T_t | i)
                if row_ok.any():
                    p_ok = p_t[row_ok]
                    ent_cells = -np.sum(
                        np.where(p_ok > 1e-12, p_ok * np.log(np.maximum(p_ok, 1e-12)), 0.0),
                        axis=1,
                    )
                    sum_ent_tier[t_nm] += float(ent_cells.sum())
                    cnt_ent_tier[t_nm] += int(row_ok.sum())

                # ESCHR top-2 margin u_i = 1 - (p_(1) - p_(2))
                if k_t >= 2:
                    top2 = np.partition(p_t, k_t - 2, axis=1)[:, -2:]
                    margin_t = 1.0 - np.abs(top2[:, 1] - top2[:, 0])
                else:
                    margin_t = np.zeros(blk_n, dtype=np.float64)
                if t_idx == len(tree.tier_names) - 1:
                    u_leaf = margin_t

                slot_of_cell = leaf_to_tier_node[t_nm][lc_blk]
                p_assigned = p_t[np.arange(blk_n), slot_of_cell]
                for slot, nd in enumerate(t_nds):
                    nd_i = int(nd)
                    m_nd = row_ok & (slot_of_cell == slot)
                    if not m_nd.any():
                        continue
                    # Avoid double-counting carried-forward early leaves across tiers.
                    if first_tier_of_node.get(nd_i, t_idx) != t_idx:
                        continue
                    sb = s_blk[m_nd]
                    pa = p_assigned[m_nd]
                    mg = margin_t[m_nd]
                    np.add.at(cnt_sv[:, nd_i], sb, 1)
                    np.add.at(sum_conf_sv[:, nd_i], sb, pa)
                    np.add.at(sum_conf2_sv[:, nd_i], sb, pa * pa)
                    np.add.at(sum_margin_sv[:, nd_i], sb, mg)

            # Within-leaf (u_i, y_ir) sums for threshold-free margin-activity gradient:
            if has_scores and sc_arr is not None:
                y_blk = sc_arr[start:stop]
                ok_idx = np.flatnonzero(row_ok)
                if len(ok_idx) > 0:
                    s_o = s_blk[ok_idx]
                    l_o = lc_blk[ok_idx]
                    u_o = u_leaf[ok_idx]
                    y_o = y_blk[ok_idx]
                    np.add.at(n_sl, (s_o, l_o), 1)
                    np.add.at(sum_u_sl, (s_o, l_o), u_o)
                    np.add.at(sum_u2_sl, (s_o, l_o), u_o * u_o)
                    np.add.at(sum_y_sl, (s_o, l_o), y_o)
                    np.add.at(sum_uy_sl, (s_o, l_o), u_o[:, None] * y_o)

        elif mode_used == "leaf_scalar_conf":
            c_blk = np.clip(np.asarray(probs[start:stop], dtype=np.float64), 0.0, 1.0)
            u_blk = 1.0 - c_blk
            for lf in range(l_n):
                ml = lc_blk == lf
                if not ml.any():
                    continue
                sb = s_blk[ml]
                cv = c_blk[ml]
                uv = u_blk[ml]
                for nd_i in leaf_anc_inc[lf]:
                    np.add.at(cnt_sv[:, int(nd_i)], sb, 1)
                    np.add.at(sum_conf_sv[:, int(nd_i)], sb, cv)
                    np.add.at(sum_conf2_sv[:, int(nd_i)], sb, cv * cv)
                    np.add.at(sum_margin_sv[:, int(nd_i)], sb, uv)
            if has_scores and sc_arr is not None:
                y_blk = sc_arr[start:stop]
                np.add.at(n_sl, (s_blk, lc_blk), 1)
                np.add.at(sum_u_sl, (s_blk, lc_blk), u_blk)
                np.add.at(sum_u2_sl, (s_blk, lc_blk), u_blk * u_blk)
                np.add.at(sum_y_sl, (s_blk, lc_blk), y_blk)
                np.add.at(sum_uy_sl, (s_blk, lc_blk), u_blk[:, None] * y_blk)

        elif mode_used == "conf_obs_keys":
            assert conf_obs_keys is not None
            for t_idx, t_nm in enumerate(tree.tier_names):
                col = conf_obs_keys.get(t_nm)
                if col is None or col not in obs.columns:
                    continue
                c_blk = np.clip(obs[col].iloc[start:stop].to_numpy(dtype=np.float64), 0.0, 1.0)
                u_blk = 1.0 - c_blk
                t_nds = tree.tier_nodes[t_nm]
                slot_of_cell = leaf_to_tier_node[t_nm][lc_blk]
                for slot, nd in enumerate(t_nds):
                    nd_i = int(nd)
                    if first_tier_of_node.get(nd_i, t_idx) != t_idx:
                        continue
                    m_nd = (slot_of_cell == slot) & np.isfinite(c_blk)
                    if not m_nd.any():
                        continue
                    sb = s_blk[m_nd]
                    cv = c_blk[m_nd]
                    np.add.at(cnt_sv[:, nd_i], sb, 1)
                    np.add.at(sum_conf_sv[:, nd_i], sb, cv)
                    np.add.at(sum_conf2_sv[:, nd_i], sb, cv * cv)
                    np.add.at(sum_margin_sv[:, nd_i], sb, u_blk[m_nd])
                if t_idx == len(tree.tier_names) - 1 and has_scores and sc_arr is not None:
                    ok_f = np.isfinite(u_blk)
                    y_blk = sc_arr[start:stop]
                    np.add.at(n_sl, (s_blk[ok_f], lc_blk[ok_f]), 1)
                    np.add.at(sum_u_sl, (s_blk[ok_f], lc_blk[ok_f]), u_blk[ok_f])
                    np.add.at(sum_u2_sl, (s_blk[ok_f], lc_blk[ok_f]), u_blk[ok_f] ** 2)
                    np.add.at(sum_y_sl, (s_blk[ok_f], lc_blk[ok_f]), y_blk[ok_f])
                    np.add.at(
                        sum_uy_sl, (s_blk[ok_f], lc_blk[ok_f]), u_blk[ok_f, None] * y_blk[ok_f]
                    )

        elif mode_used == "tier_probs_obsm":
            assert tier_probs_obsm is not None
            tier_p_cur: dict[str, np.ndarray] = {}
            for t_idx, t_nm in enumerate(tree.tier_names):
                if t_nm not in tier_probs_obsm:
                    continue
                mat = tier_probs_obsm[t_nm]
                raw = (
                    mat.iloc[start:stop].to_numpy(dtype=np.float64)
                    if isinstance(mat, pd.DataFrame)
                    else np.asarray(mat[start:stop], dtype=np.float64)
                )
                perm = tier_c_perms.get(t_nm)
                if perm is not None:
                    raw = raw[:, perm]
                p_t = np.clip(raw, 0.0, 1.0)
                rs = p_t.sum(axis=1, keepdims=True)
                p_t = np.divide(p_t, rs, out=np.zeros_like(p_t), where=rs > 0.0)
                tier_p_cur[t_nm] = p_t
                t_nds = tree.tier_nodes[t_nm]
                k_t = len(t_nds)
                ent_c = -np.sum(
                    np.where(p_t > 1e-12, p_t * np.log(np.maximum(p_t, 1e-12)), 0.0), axis=1
                )
                sum_ent_tier[t_nm] += float(ent_c.sum())
                cnt_ent_tier[t_nm] += blk_n
                if k_t >= 2:
                    top2 = np.partition(p_t, k_t - 2, axis=1)[:, -2:]
                    margin_t = 1.0 - np.abs(top2[:, 1] - top2[:, 0])
                else:
                    margin_t = np.zeros(blk_n, dtype=np.float64)
                slot_of_cell = leaf_to_tier_node[t_nm][lc_blk]
                p_ass = p_t[np.arange(blk_n), slot_of_cell]
                for slot, nd in enumerate(t_nds):
                    nd_i = int(nd)
                    if first_tier_of_node.get(nd_i, t_idx) != t_idx:
                        continue
                    m_nd = slot_of_cell == slot
                    if not m_nd.any():
                        continue
                    sb = s_blk[m_nd]
                    np.add.at(cnt_sv[:, nd_i], sb, 1)
                    np.add.at(sum_conf_sv[:, nd_i], sb, p_ass[m_nd])
                    np.add.at(sum_conf2_sv[:, nd_i], sb, p_ass[m_nd] ** 2)
                    np.add.at(sum_margin_sv[:, nd_i], sb, margin_t[m_nd])
            # Cross-tier marginal coherence check |p_P^(t) - sum_{c in P} p_c^(t')|
            present_tiers = [t for t in tree.tier_names if t in tier_p_cur]
            for ti in range(len(present_tiers) - 1):
                t_par, t_ch = present_tiers[ti], present_tiers[ti + 1]
                p_par = tier_p_cur[t_par]
                p_ch = tier_p_cur[t_ch]
                ch_nds = tree.tier_nodes[t_ch]
                ch_slot_map = {int(nd): sl for sl, nd in enumerate(ch_nds)}
                for slot_p, nd_p in enumerate(tree.tier_nodes[t_par]):
                    lf_p = set(tree.leaf_indices[int(nd_p)].tolist())
                    sub_slots = [
                        sl
                        for nd_c, sl in ch_slot_map.items()
                        if set(tree.leaf_indices[nd_c].tolist()).issubset(lf_p)
                    ]
                    if sub_slots:
                        diff = np.abs(p_par[:, slot_p] - p_ch[:, sub_slots].sum(axis=1))
                        coherence_l1_sum += float(diff.sum())
                        coherence_n += blk_n

    # Optional 2nd pass for active edges when S*L*L > 32 MiB -------------------
    active_leaf_edges: list[tuple[int, int]] = []
    if mode_used in ("leaf_probs", "connectivities_spmm"):
        n_leaf_tot = trans_global.sum(axis=1)
        m_global = np.divide(
            trans_global,
            np.maximum(n_leaf_tot[:, None], 1.0),
            out=np.zeros_like(trans_global),
            where=n_leaf_tot[:, None] > 0.0,
        )
        for j in range(l_n):
            for k in range(l_n):
                if j != k and m_global[j, k] >= ACTIVE_EDGE_MIN:
                    active_leaf_edges.append((j, k))

        if trans_s is None and active_leaf_edges:
            edge_s_sum = np.zeros((s_n, len(active_leaf_edges)), dtype=np.float64)
            by_src: dict[int, list[tuple[int, int]]] = {}
            for ei, (j, k) in enumerate(active_leaf_edges):
                by_src.setdefault(j, []).append((ei, k))
            for start in range(0, n_cells, chunk_size):
                stop = min(start + chunk_size, n_cells)
                q_blk = _extract_q_chunk(start, stop)
                assert q_blk is not None
                s_blk = s_code[start:stop]
                lc_blk = lc[start:stop]
                for j, dst_list in by_src.items():
                    mj = lc_blk == j
                    if not mj.any():
                        continue
                    sb = s_blk[mj]
                    qb = q_blk[mj]
                    for ei, k in dst_list:
                        np.add.at(edge_s_sum[:, ei], sb, qb[:, k])
        else:
            edge_s_sum = None
    else:
        m_global = np.zeros((l_n, l_n), dtype=np.float64)
        edge_s_sum = None

    # 1. Per-node table (confidence, certainty, margin, exposure & batch drift) -
    node_rows = []
    for v in range(m_n - 1):
        n_sv = cnt_sv[:, v]
        n_tot_v = int(n_sv.sum())
        if n_tot_v == 0:
            continue
        ok_v = (n_sv >= 1) & keep_s
        conf_s = np.divide(
            sum_conf_sv[:, v], np.maximum(n_sv, 1), out=np.zeros(s_n), where=n_sv > 0
        )
        marg_s = np.divide(
            sum_margin_sv[:, v], np.maximum(n_sv, 1), out=np.zeros(s_n), where=n_sv > 0
        )
        mean_conf = float(sum_conf_sv[:, v].sum() / n_tot_v)
        cert_v = float(sum_conf2_sv[:, v].sum() / max(float(sum_conf_sv[:, v].sum()), 1e-12))
        mean_marg = float(sum_margin_sv[:, v].sum() / n_tot_v)

        exp_shift, exp_p = _donor_clustered_test(conf_s, ok_v, x_exp, donor_by_s)
        marg_shift, marg_p = _donor_clustered_test(marg_s, ok_v, x_exp, donor_by_s)
        b_rng, b_r2, b_p = _batch_omnibus_test(conf_s, ok_v, batch_s, x_base_for_batch, donor_by_s)
        node_rows.append(
            {
                "node": str(tree.node_names[v]),
                "parent": str(tree.node_names[int(tree.parent[v])]),
                "is_leaf": v < l_n,
                "n_cells": n_tot_v,
                "mean_confidence": mean_conf,
                "certainty": cert_v,
                "mean_margin": mean_marg,
                "exposure_conf_shift": exp_shift,
                "exposure_conf_p": exp_p,
                "exposure_margin_shift": marg_shift,
                "exposure_margin_p": marg_p,
                "batch_conf_range": b_rng,
                "batch_conf_r2": b_r2,
                "batch_conf_p": b_p,
            }
        )
    nodes_df = pd.DataFrame(node_rows)
    if not nodes_df.empty:
        nodes_df["exposure_conf_fdr"] = bh_fdr(nodes_df["exposure_conf_p"].to_numpy())
        nodes_df["exposure_margin_fdr"] = bh_fdr(nodes_df["exposure_margin_p"].to_numpy())
        nodes_df["batch_conf_fdr"] = bh_fdr(nodes_df["batch_conf_p"].to_numpy())
        nodes_df["differential_drop_flag"] = (nodes_df["exposure_conf_fdr"] < 0.05) & (
            nodes_df["exposure_conf_shift"].abs() >= 0.05
        )
        nodes_df["batch_drift_flag"] = (nodes_df["batch_conf_fdr"] < 0.05) & (
            nodes_df["batch_conf_range"] >= 0.05
        )

    # 2. Pairwise active-edge directed bleed & analytical leakage bounds --------
    edge_rows = []
    if active_leaf_edges:
        for ei, (j, k) in enumerate(active_leaf_edges):
            n_sj = cnt_sv[:, j]
            ok_j = (n_sj >= 1) & keep_s
            if trans_s is not None:
                m_s_jk = np.divide(
                    trans_s[:, j, k], np.maximum(n_sj, 1), out=np.zeros(s_n), where=n_sj > 0
                )
            else:
                assert edge_s_sum is not None
                m_s_jk = np.divide(
                    edge_s_sum[:, ei], np.maximum(n_sj, 1), out=np.zeros(s_n), where=n_sj > 0
                )
            d_bleed, p_bleed = _donor_clustered_test(m_s_jk, ok_j, x_exp, donor_by_s)
            _, _, p_batch_b = _batch_omnibus_test(
                m_s_jk, ok_j, batch_s, x_base_for_batch, donor_by_s
            )
            static_bound = float("nan")
            diff_bound = float("nan")
            if node_means_ref is not None and node_means_ref.shape[0] >= l_n:
                diff_mu = float(np.nanmax(np.abs(node_means_ref[k] - node_means_ref[j])))
                static_bound = float(m_global[j, k] * diff_mu)
                if np.isfinite(d_bleed):
                    diff_bound = float(abs(d_bleed) * diff_mu)
            edge_rows.append(
                {
                    "source": str(tree.leaf_names[j]),
                    "target": str(tree.leaf_names[k]),
                    "same_parent": int(tree.parent[j]) == int(tree.parent[k]),
                    "parent_lca": str(tree.node_names[int(tree.lca_matrix[j, k])]),
                    "mean_bleed": float(m_global[j, k]),
                    "exposure_bleed_shift": d_bleed,
                    "exposure_bleed_p": p_bleed,
                    "batch_bleed_p": p_batch_b,
                    "max_static_leakage_bound": static_bound,
                    "max_diff_leakage_bound": diff_bound,
                }
            )
    edges_cols = [
        "source",
        "target",
        "same_parent",
        "parent_lca",
        "mean_bleed",
        "exposure_bleed_shift",
        "exposure_bleed_p",
        "batch_bleed_p",
        "max_static_leakage_bound",
        "max_diff_leakage_bound",
        "exposure_bleed_fdr",
        "batch_bleed_fdr",
        "bleed_flag",
    ]
    edges_df = pd.DataFrame(edge_rows)
    if not edges_df.empty:
        edges_df["exposure_bleed_fdr"] = bh_fdr(edges_df["exposure_bleed_p"].to_numpy())
        edges_df["batch_bleed_fdr"] = bh_fdr(edges_df["batch_bleed_p"].to_numpy())
        edges_df["bleed_flag"] = (edges_df["exposure_bleed_fdr"] < 0.05) & (
            edges_df["exposure_bleed_shift"].abs() >= 0.03
        )
    else:
        edges_df = pd.DataFrame(columns=edges_cols)

    # 3. D-tier chain-rule entropy summary table -------------------------------
    tier_rows = []
    prev_h = 0.0
    for ti, t_nm in enumerate(tree.tier_names):
        h_val = (
            float(sum_ent_tier[t_nm] / cnt_ent_tier[t_nm])
            if cnt_ent_tier[t_nm] > 0
            else float("nan")
        )
        dh = h_val - prev_h if (ti > 0 and np.isfinite(h_val) and np.isfinite(prev_h)) else h_val
        tier_rows.append(
            {
                "tier": t_nm,
                "n_nodes": int(len(tree.tier_nodes[t_nm])),
                "mean_entropy": h_val,
                "delta_entropy_from_parent": dh,
            }
        )
        if np.isfinite(h_val):
            prev_h = h_val
    tiers_df = pd.DataFrame(tier_rows)

    # 4. Within-leaf threshold-free margin-activity gradient -------------------
    grad_df = None
    if has_scores and r_n > 0:
        f_nms = (
            [f"P{r + 1}" for r in range(r_n)]
            if feature_names is None
            else [str(x) for x in feature_names]
        )
        g_rows = []
        for lf in range(l_n):
            n_v = n_sl[:, lf]
            ok_n = n_v >= 5
            u_bar = np.divide(sum_u_sl[:, lf], np.maximum(n_v, 1), out=np.zeros(s_n), where=ok_n)
            var_u = (
                np.divide(sum_u2_sl[:, lf], np.maximum(n_v, 1), out=np.zeros(s_n), where=ok_n)
                - u_bar * u_bar
            )
            ok_g = ok_n & (var_u > 1e-8)
            w_g = n_v * np.maximum(var_u, 0.0)
            for r_i, fn in enumerate(f_nms):
                y_bar = np.divide(
                    sum_y_sl[:, lf, r_i], np.maximum(n_v, 1), out=np.zeros(s_n), where=ok_g
                )
                cov_uy = (
                    np.divide(
                        sum_uy_sl[:, lf, r_i], np.maximum(n_v, 1), out=np.zeros(s_n), where=ok_g
                    )
                    - u_bar * y_bar
                )
                slope_s = np.divide(
                    cov_uy, np.maximum(var_u, 1e-12), out=np.full(s_n, np.nan), where=ok_g
                )
                mean_slope = (
                    float(np.average(slope_s[ok_g], weights=w_g[ok_g]))
                    if ok_g.any() and w_g[ok_g].sum() > 0
                    else float("nan")
                )
                d_sl, p_sl = _donor_clustered_test(
                    slope_s, ok_g & keep_s, x_exp, donor_by_s, weights=w_g
                )
                g_rows.append(
                    {
                        "node": str(tree.leaf_names[lf]),
                        "feature": fn,
                        "n_samples_valid": int(ok_g.sum()),
                        "mean_margin_slope": mean_slope,
                        "exposure_slope_shift": d_sl,
                        "exposure_slope_p": p_sl,
                    }
                )
        grad_df = pd.DataFrame(g_rows)
        if not grad_df.empty:
            grad_df["exposure_slope_fdr"] = bh_fdr(grad_df["exposure_slope_p"].to_numpy())
            grad_df["margin_grad_flag"] = grad_df["exposure_slope_fdr"] < 0.05

    # 5. Advisory unconfounded frontier F_qc (top-down walk; never mutates model)
    node_flag_map: dict[str, bool] = {}
    node_reason_map: dict[str, str] = {}
    if not nodes_df.empty:
        for row in nodes_df.itertuples(index=False):
            reasons = []
            if bool(row.differential_drop_flag):
                reasons.append("exposure_conf_drop")
            if bool(row.batch_drift_flag):
                reasons.append("batch_conf_drift")
            node_flag_map[str(row.node)] = bool(reasons)
            node_reason_map[str(row.node)] = ",".join(reasons)

    bleed_parents: set[str] = set()
    if not edges_df.empty and "bleed_flag" in edges_df.columns:
        for row in edges_df[edges_df["bleed_flag"]].itertuples(index=False):
            bleed_parents.add(str(row.parent_lca))

    rec_rows = []

    def _walk_qc(nd: int) -> None:
        ch = tree.children[nd]
        nm = str(tree.node_names[nd])
        if len(ch) == 0:
            rec_rows.append(
                {
                    "recommended_node": nm,
                    "qc_rollup_reason": node_reason_map.get(nm, "clean"),
                    "parent_still_confounded": bool(node_flag_map.get(nm, False)),
                }
            )
            return
        ch_flagged = any(node_flag_map.get(str(tree.node_names[int(c)]), False) for c in ch)
        sib_bleed = nm in bleed_parents
        if nd != tree.root and (ch_flagged or sib_bleed):
            reasons = []
            if ch_flagged:
                reasons.append("child_conf_drift")
            if sib_bleed:
                reasons.append("sibling_bleed")
            rec_rows.append(
                {
                    "recommended_node": nm,
                    "qc_rollup_reason": ",".join(reasons),
                    "parent_still_confounded": bool(node_flag_map.get(nm, False)),
                }
            )
        else:
            for c in ch:
                _walk_qc(int(c))

    _walk_qc(tree.root)
    rec_df = pd.DataFrame(rec_rows)

    coherence_mean = float(coherence_l1_sum / coherence_n) if coherence_n > 0 else float("nan")
    if np.isfinite(coherence_mean) and coherence_mean > 0.05:
        warnings.warn(
            f"tier_probs_obsm cross-tier marginal coherence L1 error = {coherence_mean:.3f} > 0.05",
            UserWarning,
            stacklevel=2,
        )

    return AnnotationAuditResult(
        nodes=nodes_df,
        edges=edges_df,
        tiers=tiers_df,
        recommended_frontier=rec_df,
        margin_gradients=grad_df,
        diagnostics={
            "mode": mode_used,
            "calibrated_probs": calibrated_probs,
            "n_cells": int(n_cells),
            "n_samples": int(s_n),
            "n_active_edges": int(len(active_leaf_edges)),
            "marginal_coherence_l1": coherence_mean,
            **exp_meta_diag,
        },
    )


def annotate_telescoping_qc(
    telescoping_df: pd.DataFrame,
    celltypes_df: pd.DataFrame,
    audit: AnnotationAuditResult,
) -> pd.DataFrame:
    """Attach non-destructive bleed fragility diagnostics to a ``telescoping()`` DataFrame."""
    out = telescoping_df.copy()
    if out.empty:
        return out
    edges = audit.edges
    grads = audit.margin_gradients

    # Build lookup of leaf baseline means & ref conditional weights from celltypes_df
    ct_map: dict[tuple[str, str], tuple[float, float]] = {}
    for r in celltypes_df.itertuples(index=False):
        ct_map[(str(r.node), str(r.feature))] = (float(r.q_ref), float(r.activity_ref))

    bounds, ratios, statuses = [], [], []
    for row in out.itertuples(index=False):
        par = str(row.parent)
        feat = str(row.feature)
        q_par = ct_map.get((par, feat), (1.0, 0.0))[0]
        sib_edges = (
            edges[(edges["parent_lca"] == par) & (edges["same_parent"])]
            if not edges.empty
            else pd.DataFrame()
        )
        sig_bleed = bool(sib_edges["bleed_flag"].any()) if not sib_edges.empty else False
        b_turn = 0.0
        if not sib_edges.empty and q_par > 1e-12:
            for e in sib_edges.itertuples(index=False):
                qj, mj = ct_map.get((str(e.source), feat), (0.0, np.nan))
                _, mk = ct_map.get((str(e.target), feat), (0.0, np.nan))
                db = float(e.exposure_bleed_shift)
                if np.isfinite(mj) and np.isfinite(mk) and np.isfinite(db):
                    b_turn += (qj / q_par) * abs(db) * abs(mk - mj)
        turn_abs = max(abs(float(row.sublineage_turnover_shift)), 1e-12)
        rho = b_turn / turn_abs
        grad_flag = False
        if grads is not None and not grads.empty:
            ch_nodes = set(
                celltypes_df.loc[celltypes_df["parent"] == par, "node"].astype(str).tolist()
            )
            sub_g = grads[(grads["feature"] == feat) & (grads["node"].isin(ch_nodes))]
            grad_flag = bool(sub_g["margin_grad_flag"].any())
        if sig_bleed and (rho >= 0.25 or grad_flag):
            status = "artifact_risk"
        elif sig_bleed:
            status = "caution_bleed"
        else:
            status = "clean"
        bounds.append(b_turn)
        ratios.append(rho)
        statuses.append(status)

    out["bleed_turnover_bound"] = bounds
    out["bleed_fragility_ratio"] = ratios
    out["telescoping_qc_status"] = statuses
    return out
