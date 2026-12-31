#!/usr/bin/env python3
"""Pre-registered Falsification Gates (F1b, F2, F3_scale) for braidlet v1.0.0.

Purpose:
  Run the surviving pre-registered adversarial falsification gates from
  ``eschr_schist_panel_verdict.md`` on braidlet v1.0.0 (``infer_tree()`` was cut
  on failure per pre-registered gate F3: Stephenson 42->6 ARI = 0.733 < 0.80):
    - F1b (Pure-DE zero leakage): Pure DE (H1_act, H0_comp) with arm-absent rare leaves
      (both P::other active and parent-rollup fallback) keeps composition_p and
      untouched-sibling activity_p FPR <= 0.085 across 160 replicates.
    - F2 (Continuum bleed audit): ``annotation_audit()`` achieves bleed sensitivity >= 85%
      on continuous boundary drift, discrete-activation FPR <= 0.07, hard-tree bias < 0.02.
    - F3_scale (1.25M streaming audit): Chunked kNN ``annotation_audit()`` on 1.25M cells
      completes in < 30s with < 200 MiB RSS delta.

Run:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
      benchmarks/v1_falsification_gates.py runs/v1_stage_b

Outputs (in <out_dir>):
  falsification_gates_summary.json
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from braidlet._audit import annotation_audit  # noqa: E402
from braidlet._model import fit_tree_contrast  # noqa: E402
from braidlet._stream import CellTypeTree, stream_from_scores  # noqa: E402

SEED = 2026


def _rss_mib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


# F1b: Pure-DE Zero Leakage (P::other active AND inactive/rollup) --------------
def run_f1b_pure_de_zero_leakage(n_reps: int = 160) -> dict:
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
            t2_p = float(con.celltypes.loc[con.celltypes["node"] == "T2", "activity_p"].iloc[0])
            sib_list.append(t2_p)

    res = {
        "n_reps": int(n_reps),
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
    parents = ["Myeloid", "Myeloid", "T_cell", "T_cell"]

    bleed_hits = 0
    discrete_fps = 0
    hard_biases = []

    for scenario in ("bleed", "discrete"):
        for _rep in range(n_reps):
            rows, q_rows, sc_rows = [], [], []
            for d_i in range(d_n):
                arm = "case" if d_i >= d_n // 2 else "ctrl"
                for k_i, (par, lf) in enumerate(zip(parents, leaves, strict=True)):
                    n_c = 25
                    if scenario == "bleed" and k_i == 0:
                        # Exposure-differential continuum bleed from CD14_Mono -> CD16_Mono
                        bleed_p = 0.28 if arm == "case" else 0.04
                        q = np.zeros((n_c, 4), dtype=np.float64)
                        q[:, 0] = 1.0 - bleed_p - 0.02
                        q[:, 1] = bleed_p
                        q[:, 2] = 0.01
                        q[:, 3] = 0.01
                        sc = rng.normal(1.0 + (0.6 if arm == "case" else 0.0), 0.35, size=(n_c, 1))
                    elif scenario == "discrete" and k_i == 0:
                        # Clean discrete activation (+1.0) with arm-invariant tight uncertainty
                        q = np.zeros((n_c, 4), dtype=np.float64)
                        q[:, 0] = 0.94
                        q[:, 1] = 0.04
                        q[:, 2] = 0.01
                        q[:, 3] = 0.01
                        sc = rng.normal(1.0 + (1.0 if arm == "case" else 0.0), 0.35, size=(n_c, 1))
                    else:
                        q = np.full((n_c, 4), 0.02 / 3.0, dtype=np.float64)
                        q[:, k_i] = 0.98
                        sc = rng.normal(-0.5 if par == "T_cell" else 0.2, 0.35, size=(n_c, 1))
                    q_rows.append(q)
                    sc_rows.append(sc)
                    for _ in range(n_c):
                        rows.append({"donor": f"D{d_i:02d}", "arm": arm, "L1": par, "L2": lf})

            obs_df = pd.DataFrame(rows)
            tree, lc = CellTypeTree.from_obs(obs_df, ["L1", "L2"])
            q_mat = np.vstack(q_rows)
            # Align q_mat columns to tree.leaf_names
            col_order = [leaves.index(str(nm)) for nm in tree.leaf_names]
            q_mat = q_mat[:, col_order]
            sc_arr = np.vstack(sc_rows)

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


# F3_scale: 1.25M-cell chunked kNN audit streaming RSS & speed check -----------
def run_f3_million_cell_audit_scale() -> dict:
    print("[F3_scale] 1.25M-cell chunked annotation_audit() RSS & speed check...")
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
    rss_delta = round(rss_post - rss_pre, 1)
    res = {
        "f3_125m_audit_time_s": round(dt_a, 2),
        "f3_125m_audit_rss_delta_mib": rss_delta,
        "f3_125m_audit_n_nodes": int(len(aud_b.nodes)),
        "f3_scale_pass": bool(dt_a < 30.0 and rss_delta < 200.0 and len(aud_b.nodes) == l_big),
    }
    print(
        f"[F3_scale] 1.25M audit done in {dt_a:.2f}s | RSS delta={rss_delta:.1f} MiB "
        f"(base={rss0:.0f}, pre={rss_pre:.0f}, post={rss_post:.0f})"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    r_f1b = run_f1b_pure_de_zero_leakage()
    r_f2 = run_f2_continuum_bleed_audit()
    r_f3s = run_f3_million_cell_audit_scale()

    summary = {
        "braidlet_version": "1.0.0",
        "infer_tree_status": "cut_on_failure_per_F3 (Stephenson 42->6 ARI=0.733 < 0.80)",
        "F1b": r_f1b,
        "F2": r_f2,
        "F3_scale": r_f3s,
        "all_passed": bool(r_f1b["f1b_pass"] and r_f2["f2_pass"] and r_f3s["f3_scale_pass"]),
    }
    out_path = args.out_dir / "falsification_gates_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[DONE] Saved {out_path} | all_passed={summary['all_passed']}")


if __name__ == "__main__":
    main()
