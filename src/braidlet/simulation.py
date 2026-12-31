"""Synthetic single-cell count fixtures with known donor-by-identity activity."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

SCENARIOS = (
    "composition_only",
    "activity_only",
    "amplify",
    "buffer",
    "rare",
    "continuous",
    "confounded",
    "aliased",
    "two_group",
    "longitudinal",
    "hierarchical",
)


def _donor_design(scenario, donors, cells):
    d = np.arange(donors)
    major = d % 2
    sign = 1 - 2 * ((d // 2) % 2)
    batch = (d // 4) % 2
    minor = round(cells / 5)
    counts = np.full((donors, 3), minor, dtype=int)
    stratum = np.full(donors, "all", dtype=object)

    if scenario == "activity_only":
        counts[:, :2] = cells // 3
        counts[:, 2] = cells - 2 * (cells // 3)
    elif scenario == "two_group":
        # First half control, second half case; case has higher identity-A fraction
        # and higher P1 activity across all identities.
        is_case = d >= (donors // 2)
        stratum = np.where(is_case, "case", "control")
        batch = d % 2
        for i in range(donors):
            if is_case[i]:
                counts[i] = [
                    round(cells * 0.55),
                    round(cells * 0.25),
                    cells - round(cells * 0.55) - round(cells * 0.25),
                ]
            else:
                counts[i] = [
                    round(cells * 0.25),
                    round(cells * 0.45),
                    cells - round(cells * 0.25) - round(cells * 0.45),
                ]
    elif scenario == "longitudinal":
        # Paired Pre/Post visits from n_subjects = ceil(donors / 2) independent donors,
        # with strong donor-level random intercept + consistent Post - Pre shift.
        n_subj = max(1, (donors + 1) // 2)
        subj_id = d % n_subj
        is_post = d >= n_subj
        stratum = np.where(is_post, "Post", "Pre")
        batch = subj_id % 2
        for i in range(donors):
            if is_post[i]:
                counts[i] = [
                    round(cells * 0.50),
                    round(cells * 0.30),
                    cells - round(cells * 0.50) - round(cells * 0.30),
                ]
            else:
                counts[i] = [
                    round(cells * 0.30),
                    round(cells * 0.40),
                    cells - round(cells * 0.30) - round(cells * 0.40),
                ]
    else:
        if scenario == "rare":
            counts[:, 2] = np.choose((d // 4) % 4, [0, 1, max(2, cells // 30), minor])
        counts[d, major] = cells - minor - counts[:, 2]

    means = np.full((donors, 3, 2), 0.9)
    if scenario in ("composition_only", "rare", "aliased"):
        means[:] = [[1.50, 0.45], [0.60, 1.15], [0.40, 0.75]]
        if scenario == "aliased":
            means[:, :, 0] = [1.50, 0.00, 0.00]
    elif scenario == "activity_only":
        means[:, :, 0] += 0.4 * sign[:, None]
        means[:, :, 1] += 0.3 * (2 * major[:, None] - 1)
    elif scenario in ("amplify", "buffer"):
        which = major if scenario == "amplify" else 1 - major
        means[d, which, 0] += 0.4 * sign
        means[:, :, 1] += 0.3 * sign[:, None]
    elif scenario == "continuous":
        mean_position = (np.arange(3)[None, :] + (major[:, None] + 1) / 3) / 3
        means[:, :, 0] = 0.2 + 1.4 * mean_position
        means[:, :, 1] = 1.5 - 1.2 * mean_position
    elif scenario == "confounded":
        batch = 1 - major
    elif scenario == "two_group":
        is_case = stratum == "case"
        # Identity-dependent baseline (drives composition effect) + case shift (activity effect).
        means[:] = [[1.6, 0.7], [0.8, 1.3], [0.5, 0.9]]
        means[is_case, :, 0] += 0.7
        means[is_case, :, 1] += 0.2 * (2 * batch[is_case, None] - 1)
        means[~is_case, :, 1] += 0.2 * (2 * batch[~is_case, None] - 1)
        # Small within-group pairing variation.
        means[:, 0, 0] += 0.25 * sign
    elif scenario == "longitudinal":
        n_subj = max(1, (donors + 1) // 2)
        subj_id = d % n_subj
        is_post = stratum == "Post"
        # Strong subject baseline offset (random intercept) + clean paired Post shift.
        subj_offset = np.linspace(-0.45, 0.45, n_subj)[subj_id]
        means[:] = [[1.4, 0.7], [0.8, 1.2], [0.6, 0.9]]
        means[:, :, 0] += subj_offset[:, None]
        means[is_post, :, 0] += 0.65
        means[:, :, 1] += 0.25 * (2 * batch[:, None] - 1)
    return counts, means, batch, stratum


def _counts(rng, weights, scores, scale=None):
    markers = np.zeros((3, 120))
    for k in range(3):
        markers[k, k * 18 : (k + 1) * 18] = rng.uniform(4.0, 8.0, 18)
    loadings = np.zeros((2, 120))
    loadings[0, 54:70] = rng.uniform(2.0, 4.0, 16)
    loadings[1, 66:82] = rng.uniform(2.0, 4.0, 16)
    background = rng.uniform(0.08, 0.55, 120)
    order = rng.permutation(120)
    library = rng.lognormal(-(0.3**2) / 2, 0.3, (len(weights), 1))
    rates = library * (background + weights @ markers + scores @ loadings)
    rates = rates[:, order]
    if scale is not None:
        rates = rates * scale
    counts = rng.poisson(rates).astype(np.int32)
    return sparse.csr_matrix(counts), loadings[:, order], markers[:, order]


def simulate(scenario="amplify", *, n_donors=40, cells_per_donor=120, seed=0) -> AnnData:
    """Generate a synthetic ``AnnData`` fixture with three identities and two programmes.

    Parameters
    ----------
    scenario
        Named generative regime. One of ``"composition_only"``, ``"activity_only"``,
        ``"amplify"``, ``"buffer"``, ``"rare"``, ``"continuous"``, ``"confounded"``,
        ``"aliased"``, ``"two_group"``, or ``"longitudinal"``.
    n_donors
        Number of donors (or total samples for ``"longitudinal"``; default ``40``).
    cells_per_donor
        Mean cells sampled per donor (default ``120``).
    seed
        Random seed for reproducible synthetic count generation.

    Returns
    -------
    anndata.AnnData
        Simulated count matrix with ``donor``, ``identity``, ``batch``, ``stratum``
        (and ``sample`` for ``"longitudinal"``) columns in ``obs``, ground-truth cell
        scores in ``obsm`` (``true_scores``, ``expected_scores``, ``biological_means``),
        and ``scenario``, ``true_loadings``, and ``identity_markers`` in ``uns``.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}. Choose from {SCENARIOS}")
    if not isinstance(n_donors, Integral) or n_donors < 2:
        raise ValueError("n_donors must be an integer >= 2")
    if not isinstance(cells_per_donor, Integral) or cells_per_donor < 10:
        raise ValueError("cells_per_donor must be an integer >= 10")
    if scenario == "hierarchical":
        return _simulate_hierarchical(n_donors=n_donors, cells_per_donor=cells_per_donor, seed=seed)
    rng = np.random.default_rng(seed)
    counts, means, batch, stratum = _donor_design(scenario, n_donors, cells_per_donor)
    d, k = np.divmod(np.repeat(np.arange(counts.size), counts.ravel()), 3)
    biological = means[d, k]
    expected = biological.copy()
    if scenario == "confounded":
        expected[:, 0] += 0.8 * (batch[d] == 1) * (k == 0)
    position = (k + 0.5) / 3
    weights = np.eye(3)[k]
    cell_means = expected
    if scenario == "continuous":
        offset = rng.uniform(size=len(d)) ** 2
        position = (k + np.where(d % 2 == 0, offset, 1 - offset)) / 3
        location = np.clip(3 * position - 0.5, 0, 2)
        weights = np.maximum(1 - np.abs(location[:, None] - np.arange(3)), 0)
        cell_means = np.column_stack([0.2 + 1.4 * position, 1.5 - 1.2 * position])
    scores = rng.gamma(2.0, 0.5, size=expected.shape) * cell_means
    if scenario == "aliased":
        scores[:, 0] = expected[:, 0]
    x, loadings, markers = _counts(rng, weights, scores)
    if scenario == "longitudinal":
        n_subj = max(1, (n_donors + 1) // 2)
        sample_codes = [
            f"D{i % n_subj:03d}_{'Post' if i >= n_subj else 'Pre'}" for i in range(n_donors)
        ]
        donor_codes = [f"D{i:03d}" for i in range(n_subj)]
        obs = pd.DataFrame(
            {
                "sample": pd.Categorical.from_codes(d, sample_codes),
                "donor": pd.Categorical.from_codes(d % n_subj, donor_codes),
                "identity": pd.Categorical.from_codes(k, ["A", "B", "C"]),
                "batch": pd.Categorical.from_codes(batch[d], ["B0", "B1"]),
                "stratum": pd.Categorical(stratum[d]),
                "position": position,
            },
            index=[f"cell_{i}" for i in range(len(d))],
        )
    else:
        obs = pd.DataFrame(
            {
                "donor": pd.Categorical.from_codes(d, [f"D{i:03d}" for i in range(n_donors)]),
                "identity": pd.Categorical.from_codes(k, ["A", "B", "C"]),
                "batch": pd.Categorical.from_codes(batch[d], ["B0", "B1"]),
                "stratum": pd.Categorical(stratum[d]),
                "position": position,
            },
            index=[f"cell_{i}" for i in range(len(d))],
        )
    adata = AnnData(
        x,
        obs=obs,
        var=pd.DataFrame(index=[f"gene_{g:03d}" for g in range(x.shape[1])]),
        obsm={
            "true_scores": scores,
            "expected_scores": expected,
            "biological_means": biological,
        },
        uns={
            "scenario": scenario,
            "true_loadings": loadings,
            "identity_markers": markers,
            "seed": int(seed),
        },
    )
    return adata[rng.permutation(len(d))].copy()


def _simulate_hierarchical(
    *, n_donors: int = 40, cells_per_donor: int = 180, seed: int = 0
) -> AnnData:
    """Two-tier 3-lineage -> 6-subtype NB count fixture (turnover vs intrinsic + global ISG)."""
    rng = np.random.default_rng(seed)
    tree_defs = [
        ("Myeloid", "CD14_Mono"),
        ("Myeloid", "CD16_Mono"),
        ("CD8_T", "CD8_Naive"),
        ("CD8_T", "CD8_Eff"),
        ("B_lineage", "B_Naive"),
        ("B_lineage", "Plasmablast"),
    ]
    base_p_ctrl = np.array([0.24, 0.16, 0.18, 0.12, 0.22, 0.08], dtype=np.float64)
    base_p_case = np.array([0.24, 0.16, 0.07, 0.23, 0.16, 0.14], dtype=np.float64)
    # P1 = Global pan-lineage activation (+0.8 across all 6 leaves in case)
    # P2 = Cytotoxic: high in CD8_Eff (1.8) vs CD8_Naive (0.2) -> CD8_T shift is turnover!
    #                 plus intrinsic +0.6 in Myeloid leaves in case.
    base_m = np.array(
        [
            [0.6, 0.4],
            [0.6, 0.4],
            [0.5, 0.2],
            [0.5, 1.8],
            [0.5, 0.3],
            [0.7, 0.5],
        ],
        dtype=np.float64,
    )
    obs_rows, scores_all, weights_all = [], [], []
    for d_i in range(n_donors):
        is_case = d_i >= n_donors // 2
        arm = "case" if is_case else "control"
        batch = f"B{d_i % 2}"
        p_d = rng.dirichlet((base_p_case if is_case else base_p_ctrl) * 40.0)
        cnt_d = rng.multinomial(cells_per_donor, p_d)
        xi_d = float(rng.normal(0.0, 0.35))
        for k_i, (lin, sub) in enumerate(tree_defs):
            nc = int(cnt_d[k_i])
            if nc == 0:
                continue
            mu = base_m[k_i].copy()
            mu[0] += xi_d + (0.75 if is_case else 0.0)
            if is_case and lin == "Myeloid":
                mu[1] += 0.65
            mu = np.maximum(mu, 0.05)
            sc = rng.gamma(2.5, 0.4, size=(nc, 2)) * mu[None, :]
            scores_all.append(sc)
            w_k = np.zeros((nc, 3), dtype=np.float64)
            w_k[:, k_i // 2] = 1.0
            weights_all.append(w_k)
            for _ in range(nc):
                obs_rows.append(
                    {
                        "donor": f"D{d_i:03d}",
                        "lineage": lin,
                        "identity": sub,
                        "batch": batch,
                        "stratum": arm,
                    }
                )
    obs_df = pd.DataFrame(obs_rows)
    scores_mat = np.vstack(scores_all)
    w_mat = np.vstack(weights_all)
    x_sp, loadings, markers = _counts(rng, w_mat, scores_mat)
    obs_df.index = [f"cell_{i}" for i in range(len(obs_df))]
    for col in ("donor", "lineage", "identity", "batch", "stratum"):
        obs_df[col] = pd.Categorical(obs_df[col])
    ad_h = AnnData(
        x_sp,
        obs=obs_df,
        var=pd.DataFrame(index=[f"gene_{g:03d}" for g in range(x_sp.shape[1])]),
        obsm={"true_scores": scores_mat},
        uns={
            "scenario": "hierarchical",
            "true_loadings": loadings,
            "identity_markers": markers,
            "seed": int(seed),
        },
    )
    return ad_h[rng.permutation(len(obs_df))].copy()
