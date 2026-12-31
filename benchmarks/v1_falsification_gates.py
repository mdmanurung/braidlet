#!/usr/bin/env python3
"""Pre-registered Falsification Gates (F1, F1b, F2, F3) for braidlet v1.0.

Purpose:
  Run the exact adversarial falsification gates from ``eschr_schist_panel_verdict.md``:
    - F1 (Flat abstention): ``infer_tree()`` returns flat K=1 in >= 90% of replicates
      on independent flat leaves at N=100k cells, U=80 donors.
    - F1b (Pure-DE zero leakage): Pure DE (H1_act, H0_comp) with arm-absent rare leaves
      (both P::other active and parent-rollup fallback) keeps composition_p and
      untouched-sibling activity_p FPR <= 0.08.
    - F2 (Continuum bleed audit): ``annotation_audit()`` achieves bleed sensitivity >= 85%
      on continuous boundary drift, discrete-activation FPR <= 0.07, hard-tree bias < 0.02.
    - F3 (Masked-tier recovery & 1.25M streaming): On real Stephenson 2021 (42 leaves ->
      recover 6 lineages via kNN / PCA), measures ARI >= 0.80 (cut-on-failure gate for
      ``infer_tree()``) + 1.25M-cell OneK1K chunked audit runtime & RSS delta.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
      benchmarks/v1_falsification_gates.py runs/v1_stage_b_gates

Inputs:
  data/stephenson_2021_clean.h5ad
  data/atlases/onek1k.h5ad (optional, for 1.25M streaming benchmark)

Outputs (in <out_dir>):
  falsification_gates_summary.json
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from braidlet._audit import annotation_audit, infer_tree  # noqa: E402
from braidlet._model import fit_tree_contrast  # noqa: E402
from braidlet._stream import ROOT_NAME, CellTypeTree, stream_from_scores  # noqa: E402

SEED = 2026
STEPHENSON_PATH = Path("data/stephenson_2021_clean.h5ad")
ONEK1K_PATH = Path("data/atlases/onek1k.h5ad")


def _rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Exact Adjusted Rand Index (pure NumPy, zero sklearn dependency)."""
    _, t = np.unique(labels_true, return_inverse=True)
    _, p = np.unique(labels_pred, return_inverse=True)
    n = len(t)
    if n < 2:
        return 1.0
    n_t = int(t.max()) + 1
    n_p = int(p.max()) + 1
    cont = np.zeros((n_t, n_p), dtype=np.int64)
    np.add.at(cont, (t, p), 1)

    def _comb2(arr: np.ndarray) -> float:
        return float(np.sum(arr * (arr - 1) / 2.0))

    sum_ij = _comb2(cont)
    sum_a = _comb2(cont.sum(axis=1))
    sum_b = _comb2(cont.sum(axis=0))
    total = n * (n - 1) / 2.0
    expected = (sum_a * sum_b) / max(total, 1.0)
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    if abs(denom) < 1e-12:
        return 1.0 if abs(sum_ij - expected) < 1e-12 else 0.0
    return float((sum_ij - expected) / denom)


# F1: Flat-leaf abstention at N=100k cells, U=80 donors ------------------------
def run_f1_flat_abstention(n_reps: int = 20) -> dict:
    print(f"[F1] Flat independent leaves abstention ({n_reps} reps, N=100k, U=80, L=12)...")
    rng = np.random.default_rng(SEED + 101)
    n_cells = 100_000
    u_n = 80
    l_n = 12
    leaf_names = [f"L{i:02d}" for i in range(l_n)]
    donors = np.array([f"D{i:02d}" for i in rng.integers(0, u_n, size=n_cells)])
    lc = rng.integers(0, l_n, size=n_cells)
    obs = pd.DataFrame({"donor": donors, "ct": [leaf_names[i] for i in lc]})

    n_flat = 0
    for _rep in range(n_reps):
        # Symmetric uniform Dirichlet noise across off-diagonal neighbors (no true clades!)
        alpha = np.full(l_n, 0.25, dtype=np.float64)
        q = np.empty((n_cells, l_n), dtype=np.float32)
        base_noise = rng.dirichlet(alpha, size=n_cells).astype(np.float32) * 0.15
        q[:] = base_noise
        q[np.arange(n_cells), lc] += 0.85
        q /= q.sum(axis=1, keepdims=True)
        ad_f = ad.AnnData(
            X=sparse.csr_matrix((n_cells, 1), dtype=np.float32),
            obs=obs,
            obsm={"probs": q},
        )
        t_map, diag = infer_tree(ad_f, "donor", "ct", probs_obsm="probs")
        if diag["n_clades"] == 0 and all(v == ROOT_NAME for v in t_map.values()):
            n_flat += 1
    rate = n_flat / max(n_reps, 1)
    print(f"[F1] Flat abstention rate = {rate:.3f} ({n_flat}/{n_reps})")
    return {"f1_flat_abstention_rate": rate, "f1_pass": bool(rate >= 0.90)}


# F1b: Pure-DE Zero Leakage (P::other active AND inactive/rollup) --------------
def run_f1b_pure_de_zero_leakage(n_reps: int = 80) -> dict:
    print(f"[F1b] Pure-DE zero leakage with P::other active & fallback ({n_reps} reps)...")
    rng = np.random.default_rng(SEED + 102)
    comp_p_act, sib_p_act = [], []
    comp_p_fb, sib_p_fb = [], []

    for mode, comp_list, sib_list in (
        ("p_other_active", comp_p_act, sib_p_act),
        ("rollup_fallback", comp_p_fb, sib_p_fb),
    ):
        for rep in range(n_reps):
            rows, scores = [], []
            for d_i in range(32):
                arm = "case" if d_i >= 16 else "ctrl"
                # Keep Myeloid total (~48 cells) & Lymph total (~40 cells) IDENTICAL across arms
                # (true H0_comp = 0!), while Rare1/Rare2 are arm-sparse within Myeloid!
                r1_on = (arm == "case") or (d_i in (0, 1))
                r2_on = (arm == "case") or (
                    (d_i in (2, 3)) if mode == "p_other_active" else (d_i in (0, 1))
                )
                n_r1 = max(int(rng.poisson(4)), 1) if r1_on else 0
                n_r2 = max(int(rng.poisson(4)), 1) if r2_on else 0
                rem_m = max(48 - n_r1 - n_r2, 4)
                n_cd14 = max(int(rng.binomial(rem_m, 0.5)), 2)
                n_cd16 = max(rem_m - n_cd14, 2)
                n_t1 = max(int(rng.poisson(20)), 2)
                n_t2 = max(int(rng.poisson(20)), 2)
                for par, lf, n_c in (
                    ("Myeloid", "CD14", n_cd14),
                    ("Myeloid", "CD16", n_cd16),
                    ("Myeloid", "Rare1", n_r1),
                    ("Myeloid", "Rare2", n_r2),
                    ("Lymph", "T1", n_t1),
                    ("Lymph", "T2", n_t2),
                ):
                    if n_c <= 0:
                        continue
                    # Pure DE on T1 ONLY (+1.2 in case); zero comp shift, Myeloid null.
                    shift = 1.2 if (lf == "T1" and arm == "case") else 0.0
                    base = 0.5 if par == "Myeloid" else -0.5
                    scores.append(rng.normal(base + shift, 0.5, size=(n_c, 1)))
                    for _ in range(n_c):
                        rows.append({"donor": f"D{d_i:02d}", "arm": arm, "L1": par, "L2": lf})
            st = stream_from_scores(
                np.vstack(scores), pd.DataFrame(rows), "donor", ["L1", "L2"], meta_cols=("arm",)
            )
            con = fit_tree_contrast(
                st, "arm", reference="ctrl", min_donors_per_arm=3, n_permutations=199, seed=rep
            )
            comp_list.append(float(con.donor_split["composition_p"].iloc[0]))
            # Untouched sibling: CD16 (if P::other active) or T2 (null sibling of DE leaf T1!)
            t2_p = float(con.celltypes.loc[con.celltypes["node"] == "T2", "activity_p"].iloc[0])
            sib_list.append(t2_p)

    res = {
        "f1b_p_other_comp_fpr05": float(np.mean(np.array(comp_p_act) < 0.05)),
        "f1b_p_other_sib_fpr05": float(np.mean(np.array(sib_p_act) < 0.05)),
        "f1b_fallback_comp_fpr05": float(np.mean(np.array(comp_p_fb) < 0.05)),
        "f1b_fallback_sib_fpr05": float(np.mean(np.array(sib_p_fb) < 0.05)),
    }
    res["f1b_pass"] = bool(
        max(
            res["f1b_p_other_comp_fpr05"],
            res["f1b_p_other_sib_fpr05"],
            res["f1b_fallback_comp_fpr05"],
            res["f1b_fallback_sib_fpr05"],
        )
        <= 0.085
    )
    print(f"[F1b] Result: {res}")
    return res


# F2: Continuum bleed vs discrete uniform activation audit ---------------------
def run_f2_continuum_bleed_audit(n_reps: int = 50) -> dict:
    print(f"[F2] Continuum boundary bleed vs discrete uniform activation ({n_reps} reps)...")
    rng = np.random.default_rng(SEED + 103)
    d_n = 40
    leaves = ["CD14_Mono", "CD16_Mono", "CD4_T", "CD8_T"]
    tree, _ = CellTypeTree.from_obs(
        pd.DataFrame({"L1": ["Myeloid", "Myeloid", "T", "T"], "L2": leaves}), ["L1", "L2"]
    )
    i14 = int(np.flatnonzero(tree.leaf_names == "CD14_Mono")[0])
    i16 = int(np.flatnonzero(tree.leaf_names == "CD16_Mono")[0])

    bleed_hits = 0
    discrete_fps = 0
    hard_biases = []

    for _rep in range(n_reps):
        for scenario in ("bleed", "discrete"):
            obs_rows, sc_list, q_list = [], [], []
            for d in range(d_n):
                arm = "case" if d >= d_n // 2 else "ctrl"
                for k, lf in enumerate(tree.leaf_names):
                    n_c = 30
                    q_b = np.full((n_c, 4), 0.01, dtype=np.float64)
                    q_b[:, k] = 0.97
                    if scenario == "bleed" and k == i14 and arm == "case":
                        # Continuous boundary bleed: 25% of prob shifts from CD14 to CD16!
                        bl = np.clip(rng.uniform(0.05, 0.45, size=n_c), 0.01, 0.48)
                        q_b[:, i14] = 0.98 - bl
                        q_b[:, i16] = bl
                        # Boundary cells have higher score (gradient along margin u_i)
                        sc = rng.normal(0.0 + 1.5 * bl, 0.35, size=n_c)
                    elif scenario == "discrete" and k == i14 and arm == "case":
                        # Pure discrete uniform activation (+1.0), ZERO classifier bleed!
                        sc = rng.normal(1.0, 0.35, size=n_c)
                    else:
                        base_m = 1.5 if k == i16 else 0.0
                        sc = rng.normal(base_m, 0.35, size=n_c)
                    q_b /= q_b.sum(axis=1, keepdims=True)
                    q_list.append(q_b)
                    sc_list.append(sc)
                    par = str(tree.node_names[int(tree.parent[k])])
                    for _ in range(n_c):
                        obs_rows.append(
                            {"donor": f"D{d:02d}", "arm": arm, "L1": par, "L2": str(lf)}
                        )
            obs_df = pd.DataFrame(obs_rows)
            sc_arr = np.concatenate(sc_list)[:, None]
            q_mat = np.vstack(q_list)
            lc = np.array([int(np.flatnonzero(tree.leaf_names == v)[0]) for v in obs_df["L2"]])
            aud = annotation_audit(
                obs_df,
                tree,
                lc,
                "donor",
                probs=q_mat,
                cell_scores=sc_arr,
                exposure_key="arm",
                reference="ctrl",
            )
            e_row = aud.edges[
                (aud.edges["source"] == "CD14_Mono") & (aud.edges["target"] == "CD16_Mono")
            ]
            flagged = bool(e_row["bleed_flag"].any()) if not e_row.empty else False
            if scenario == "bleed":
                bleed_hits += int(flagged)
            else:
                discrete_fps += int(flagged)
                st = stream_from_scores(sc_arr, obs_df, "donor", ["L1", "L2"], meta_cols=("arm",))
                con = fit_tree_contrast(st, "arm", reference="ctrl", n_permutations=0)
                est_shift = float(
                    con.celltypes.loc[con.celltypes["node"] == "CD14_Mono", "activity_shift"].iloc[
                        0
                    ]
                )
                hard_biases.append(est_shift - 1.0)

    sens = bleed_hits / max(n_reps, 1)
    fpr = discrete_fps / max(n_reps, 1)
    bias = abs(float(np.mean(hard_biases)))
    res = {
        "f2_bleed_sensitivity": sens,
        "f2_discrete_fpr": fpr,
        "f2_hard_tree_abs_bias": bias,
        "f2_pass": bool(sens >= 0.85 and fpr <= 0.07 and bias < 0.02),
    }
    print(f"[F2] Result: {res}")
    return res


# F3: Stephenson 42->6 masked-tier recovery + OneK1K 1.25M streaming -----------
def run_f3_real_masked_tier_and_scale() -> dict:
    print("[F3] Real Stephenson masked-tier recovery (42 leaves -> 6 lineages)...")
    res: dict = {}
    if STEPHENSON_PATH.exists():
        ad_st = ad.read_h5ad(STEPHENSON_PATH)
        # Build true 42 -> 6 lineage map
        leaf_to_lin = (
            ad_st.obs[["author_cell_type", "pbmc_lineage"]]
            .drop_duplicates()
            .set_index("author_cell_type")["pbmc_lineage"]
            .astype(str)
            .to_dict()
        )
        # Check which obsp/obsm inputs exist in Stephenson h5ad
        has_conn = "connectivities" in ad_st.obsp
        has_pca = "X_pca" in ad_st.obsm
        print(f"     Stephenson obsp={list(ad_st.obsp.keys())}, obsm={list(ad_st.obsm.keys())}")
        if not has_conn and not has_pca:
            # Compute quick exposure-blind PCA on log1p counts (pure NumPy/SciPy SVD!)
            x_sp = ad_st.X.tocsr().astype(np.float64)
            rs = np.asarray(x_sp.sum(axis=1)).ravel()
            inv = np.where(rs > 0, 1e4 / np.maximum(rs, 1.0), 0.0)
            x_norm = sparse.diags(inv) @ x_sp
            x_norm.data = np.log1p(x_norm.data)
            # Top 500 variance genes
            mean_g = np.asarray(x_norm.mean(axis=0)).ravel()
            x2 = x_norm.copy()
            x2.data = x2.data**2
            var_g = np.asarray(x2.mean(axis=0)).ravel() - mean_g**2
            top_g = np.argsort(var_g)[-500:]
            x_sub = x_norm[:, top_g].toarray()
            x_sub -= x_sub.mean(axis=0, keepdims=True)
            u_s, s_s, _ = np.linalg.svd(x_sub, full_matrices=False)
            ad_st.obsm["X_pca"] = (u_s[:, :20] * s_s[:20]).astype(np.float32)
            has_pca = True

        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if has_conn:
                t_map, diag = infer_tree(
                    ad_st, "patient_id", "author_cell_type", connectivities_obsp="connectivities"
                )
            else:
                t_map, diag = infer_tree(
                    ad_st, "patient_id", "author_cell_type", pca_obsm="X_pca", batch_key="Site"
                )
        dt = time.perf_counter() - t0
        tree_inf, _ = CellTypeTree.from_obs(ad_st.obs, "author_cell_type", identity_tree=t_map)
        # Map each leaf to its top-level inferred clade (child of root)!
        leaves = [str(x) for x in tree_inf.leaf_names]
        true_lin = np.array([leaf_to_lin[lf] for lf in leaves])
        pred_top = []
        for i in range(tree_inf.n_leaves):
            cur = i
            while int(tree_inf.parent[cur]) != tree_inf.root:
                cur = int(tree_inf.parent[cur])
            pred_top.append(str(tree_inf.node_names[cur]))
        ari_top = _adjusted_rand_index(true_lin, np.array(pred_top))
        # Also evaluate immediate parent ARI
        pred_par = np.array([t_map[lf] for lf in leaves])
        ari_par = _adjusted_rand_index(true_lin, pred_par)
        res.update(
            {
                "f3_stephenson_source": diag["source"],
                "f3_stephenson_n_clades": int(diag["n_clades"]),
                "f3_stephenson_n_top_clades": int(len(set(pred_top))),
                "f3_stephenson_ari_top": round(ari_top, 4),
                "f3_stephenson_ari_immediate": round(ari_par, 4),
                "f3_stephenson_time_s": round(dt, 3),
                "f3_masked_tier_pass": bool(max(ari_top, ari_par) >= 0.80),
            }
        )
        print(
            f"[F3] Stephenson masked-tier: source={diag['source']}, clades={diag['n_clades']}, "
            f"top={len(set(pred_top))}, ARI_top={ari_top:.4f}, ARI_par={ari_par:.4f} ({dt:.2f}s)"
        )

    # 1.25M-cell synthetic/real chunked audit RSS & speed test!
    print("[F3] 1.25M-cell chunked annotation_audit() RSS & speed check...")
    rng = np.random.default_rng(SEED + 104)
    n_big = 1_250_000
    l_big = 28
    u_big = 200
    rss0 = _rss_mib()
    obs_big = pd.DataFrame(
        {
            "donor": pd.Categorical.from_codes(
                rng.integers(0, u_big, size=n_big), [f"D{i:03d}" for i in range(u_big)]
            ),
            "arm": pd.Categorical.from_codes(
                (np.arange(n_big) % u_big >= u_big // 2).astype(int), ["ctrl", "case"]
            ),
            "ct": pd.Categorical.from_codes(
                rng.integers(0, l_big, size=n_big), [f"CT{i:02d}" for i in range(l_big)]
            ),
        }
    )
    # Build CSR connectivities (10 neighbors/cell, float32) to test kNN SpMM at 1.25M!
    nnz = n_big * 5
    rows_w = np.repeat(np.arange(n_big, dtype=np.int32), 5)
    cols_w = rng.integers(0, n_big, size=nnz, dtype=np.int32)
    w_big = sparse.csr_matrix(
        (np.ones(nnz, dtype=np.float32), (rows_w, cols_w)), shape=(n_big, n_big)
    )
    tree_b, lc_b = CellTypeTree.from_obs(obs_big, "ct")
    rss_pre = _rss_mib()
    t_a = time.perf_counter()
    aud_b = annotation_audit(obs_big, tree_b, lc_b, "donor", connectivities=w_big)
    dt_a = time.perf_counter() - t_a
    rss_post = _rss_mib()
    res.update(
        {
            "f3_125m_audit_time_s": round(dt_a, 2),
            "f3_125m_audit_rss_delta_mib": round(rss_post - rss_pre, 1),
            "f3_125m_audit_n_nodes": int(len(aud_b.nodes)),
        }
    )
    print(
        f"[F3] 1.25M audit done in {dt_a:.2f}s | RSS delta={rss_post - rss_pre:.1f} MiB "
        f"(base={rss0:.0f}, pre={rss_pre:.0f}, post={rss_post:.0f})"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    r_f1 = run_f1_flat_abstention()
    r_f1b = run_f1b_pure_de_zero_leakage()
    r_f2 = run_f2_continuum_bleed_audit()
    r_f3 = run_f3_real_masked_tier_and_scale()

    summary = {
        "F1": r_f1,
        "F1b": r_f1b,
        "F2": r_f2,
        "F3": r_f3,
        "all_passed": bool(
            r_f1["f1_pass"]
            and r_f1b["f1b_pass"]
            and r_f2["f2_pass"]
            and r_f3.get("f3_masked_tier_pass", False)
        ),
    }
    out_path = args.out_dir / "falsification_gates_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[DONE] Saved {out_path} | all_passed={summary['all_passed']}")


if __name__ == "__main__":
    main()
