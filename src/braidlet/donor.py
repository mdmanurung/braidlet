"""Donor-level gene screen, gene panel and programme discovery.

Workflow:
1. ``donor_moments`` streams cells once and stores, per donor and identity, the
   cell count and the sum and sum of squares of scran-normalised log expression
   ``log1p(count / s)``, plus a cell sample for within-donor gene covariances.
2. ``gene_screen`` decomposes every gene's donor variance with the corrected
   estimator and computes ``donor_signal = activity / within``.
3. ``select_genes`` selects the top ``n_genes`` by donor signal, excluding
   species-aware technical gene families (human, mouse, auto-detected, or none).
4. ``discover`` factorises the noise-corrected covariance of donor means within
   identities and applies Kaiser varimax rotation.
5. ``choose_rank`` selects the rank maximising median split-half reproduced
   programmes across independent donor halves.
6. ``discover_programmes`` runs the full workflow with cross-fitted scoring and
   reports per-programme cross-fit vs full-fit correlation.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment

from ._core import eb_blup_means, eb_dirichlet_props


def _screen_fraction_cov(counts: np.ndarray) -> np.ndarray:
    c = np.asarray(counts, dtype=np.float64)
    n = c.sum(axis=1)
    p = c / np.maximum(n[:, None], 1.0)
    cov = np.einsum("dk,kl->dkl", p, np.eye(p.shape[1])) - np.einsum("dk,dl->dkl", p, p)
    return cov / np.maximum(n - 1.0, 1.0)[:, None, None]


def _screen_decompose(
    p: np.ndarray,
    m: np.ndarray,
    noise: np.ndarray,
    *,
    fraction_cov: np.ndarray,
    posterior: bool = False,
) -> pd.DataFrame:
    d_n = len(p)
    w = np.full(d_n, 1.0 / d_n, dtype=np.float64)
    p_bar = w @ p
    pc = p - p_bar
    cov_p = (pc * w[:, None]).T @ pc
    m0 = m - m[0, 0]
    m_bar = np.einsum("d,dkj->kj", w, m0)
    mc = m0 - m_bar
    y = np.einsum("dk,dkj->dj", p, m0)
    yc = y - w @ y
    observed = w @ (yc * yc)
    composition = w @ ((pc @ m_bar) ** 2)
    activity = w @ (np.einsum("k,dkj->dj", p_bar, mc) ** 2)
    interaction = np.einsum("d,dkj,kl,dlj->j", w, mc, cov_p, mc, optimize=True)

    sgn = 1.0 if posterior else -1.0
    cent = w - w * w
    kt = np.einsum("d,dkj->kj", cent, noise)
    mean_n = np.einsum("d,dkj->kj", w * w, noise)
    ks = np.einsum("d,dkl->kl", cent, fraction_cov)
    pbar_cov = np.einsum("d,dkl->kl", w * w, fraction_cov)
    sd = np.einsum("dkk->dk", fraction_cov)

    obs_b = cent @ (
        np.einsum("dk,dkj->dj", p * p, noise)
        + np.einsum("dkj,dkl,dlj->dj", m0, fraction_cov, m0, optimize=True)
        + sgn * np.einsum("dk,dkj->dj", sd, noise)
    )
    comp_b = (
        cov_p.diagonal() @ mean_n
        + np.einsum("kj,kl,lj->j", m_bar, ks, m_bar, optimize=True)
        + sgn * (ks.diagonal() @ mean_n)
    )
    act_b = (
        cent @ np.einsum("k,dkj->dj", p_bar * p_bar, noise)
        + np.einsum("d,dkj,dlj,kl->j", w, mc, mc, pbar_cov, optimize=True)
        + sgn * (pbar_cov.diagonal() @ kt)
    )
    int_b = (
        cov_p.diagonal() @ kt
        + np.einsum("d,dkj,kl,dlj->j", w, mc, ks, mc, optimize=True)
        + sgn * (ks.diagonal() @ kt)
    )
    obs = observed + sgn * obs_b
    comp = composition + sgn * comp_b
    act = activity + sgn * act_b
    inter = interaction + sgn * int_b
    return pd.DataFrame(
        {
            "observed": obs,
            "composition": comp,
            "activity": act,
            "interaction": inter,
            "delta": obs - (comp + act + inter),
        }
    )


TECHNICAL_HUMAN = {
    "ribosomal": r"^(RP[SL]\d+[A-Z]?\d*|RPLP[0-2]|RPSA)$",
    "mitochondrial": r"^MT-",
    "haemoglobin": r"^HB[ABDEGMQZ]\d?$",
    "nuclear_lncrna": r"^(MALAT1|NEAT1)$",
    "sex": r"^(XIST|TSIX|RPS4Y1|RPS4Y2|DDX3Y|UTY|KDM5D|EIF1AY|USP9Y|ZFY|TXLNGY|NLGN4Y)$",
    "immediate_early": r"^(FOS|FOSB|JUN|JUNB|JUND|EGR[1-3]|IER[2-5]|DUSP1|NR4A[1-3]|ZFP36|"
    r"ATF3|KLF[246]|HSPA1[AB]|HSPA8|HSP90AA1|DNAJB1|PPP1R15A|CD69)$",
}

TECHNICAL_MOUSE = {
    "ribosomal": r"^(Rp[sl]\d+[a-z]?\d*|Rplp[0-2]|Rpsa)$",
    "mitochondrial": r"^mt-",
    "haemoglobin": r"^Hb[abdegmqz](-[a-z]{1,2}\d?)?\d?$",
    "nuclear_lncrna": r"^(Malat1|Neat1)$",
    "sex": r"^(Xist|Tsix|Ddx3y|Uty|Kdm5d|Eif2s3y|Zfy[12]|Kdm6a)$",
    "immediate_early": r"^(Fos|Fosb|Jun|Junb|Jund|Egr[1-3]|Ier[2-5]|Dusp1|Nr4a[1-3]|Zfp36|"
    r"Atf3|Klf[246]|Hspa1[ab]|Hspa8|Hsp90aa1|Dnajb1|Ppp1r15a|Cd69)$",
}

EXCLUDE = ("ribosomal", "mitochondrial", "haemoglobin", "nuclear_lncrna", "sex")


def _detect_species(genes: np.ndarray) -> str:
    """Detect mouse vs human gene-symbol casing heuristically."""
    if len(genes) == 0:
        return "human"
    mt_mouse = sum(bool(re.match(r"^mt-", g)) for g in genes)
    mt_human = sum(bool(re.match(r"^MT-", g)) for g in genes)
    if mt_mouse > mt_human:
        return "mouse"
    if mt_human > mt_mouse:
        return "human"
    # Fall back to casing of non-Ensembl symbols.
    alpha = [g for g in genes if re.match(r"^[A-Za-z][A-Za-z0-9-]+$", g)]
    if not alpha:
        return "human"
    title_case = sum(g[0].isupper() and any(c.islower() for c in g[1:]) for g in alpha)
    upper_case = sum(g.isupper() for g in alpha)
    return "mouse" if title_case > upper_case else "human"


def technical_genes(genes, *, species: str = "auto") -> np.ndarray:
    """Technical gene family of each gene name (empty string when none).

    species: ``"auto"``, ``"human"``, ``"mouse"``, or ``"none"``.
    """
    if species not in ("auto", "human", "mouse", "none"):
        raise ValueError("species must be 'auto', 'human', 'mouse', or 'none'")
    genes = np.asarray(genes).astype(str)
    out = np.full(len(genes), "", dtype=object)
    if species == "none" or len(genes) == 0:
        return out
    resolved = _detect_species(genes) if species == "auto" else species
    patterns = TECHNICAL_MOUSE if resolved == "mouse" else TECHNICAL_HUMAN
    for name, pattern in patterns.items():
        rx = re.compile(pattern)
        hit = np.array([bool(rx.match(g)) for g in genes], dtype=bool) & (out == "")
        out[hit] = name
    return out


def library_size_factors(
    x, *, chunk_size: int = 8192, median_total: float | None = None
) -> tuple[np.ndarray, float]:
    """Fast library-size scaling factors (supports sparse, dense, and backed h5ad)."""
    n = x.shape[0]
    totals = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        blk = sparse.csr_matrix(x[start : start + chunk_size])
        totals[start : start + chunk_size] = np.asarray(blk.sum(axis=1)).ravel()
    pos = totals[totals > 0]
    if len(pos) == 0:
        raise ValueError("All cells have zero counts")
    med = float(median_total) if median_total is not None else float(np.median(pos))
    sf = np.where(totals > 0, totals / med, 1.0)
    return sf, med


def _scran_log(block, size):
    """log1p(count / s) for a CSR count block and per-cell size factors s."""
    block = sparse.csr_matrix(block, dtype=np.float64, copy=True)
    block = sparse.csr_matrix(sparse.diags(1.0 / np.asarray(size, dtype=float)) @ block)
    block.data = np.log1p(block.data)
    return block


def _full_reference(x):
    totals = np.asarray(x.sum(axis=1)).ravel()
    return np.asarray(x.sum(axis=0)).ravel() / max(float(totals.sum()), 1.0)


def count_reference(blocks, valid=None):
    """Global gene shares sum(x)/sum(total) and the median cell total, one pass."""
    gene_sum = None
    totals_all = []
    for rows, block in blocks:
        block = sparse.csr_matrix(block)
        if valid is not None:
            block = block[valid[np.asarray(rows)]]
        tot = np.asarray(block.sum(axis=1)).ravel()
        g = np.asarray(block.sum(axis=0)).ravel()
        gene_sum = g if gene_sum is None else gene_sum + g
        totals_all.append(tot)
    totals_all = np.concatenate(totals_all)
    return gene_sum / totals_all.sum(), float(np.median(totals_all[totals_all > 0]))


def _top_eigh(cov: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic top-k symmetric eigendecomposition (exact ARPACK eigsh with eigh fallback)."""
    cov_sym = 0.5 * (cov + cov.T)
    g = cov_sym.shape[0]
    k_eff = min(max(int(k), 1), g)
    values, vectors = None, None
    if g > 256 and k_eff < g // 4:
        from scipy.sparse.linalg import ArpackError, eigsh

        v0 = np.linspace(1.0, 2.0, g, dtype=np.float64)
        max_it = min(200, max(60, 15 * k_eff))
        try:
            values, vectors = eigsh(cov_sym, k=k_eff, which="LA", v0=v0, tol=1e-7, maxiter=max_it)
        except (ArpackError, RuntimeError, ValueError):
            values, vectors = None, None
    if values is None:
        values, vectors = np.linalg.eigh(cov_sym)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    # Canonicalise eigenvector signs by largest-magnitude entry for cross-platform determinism.
    if vectors.size > 0:
        lead_idx = np.abs(vectors).argmax(axis=0)
        signs = np.sign(vectors[lead_idx, np.arange(vectors.shape[1])])
        signs[signs == 0] = 1.0
        vectors = vectors * signs[None, :]
    return values, vectors


def pooled_size_factors(
    block,
    groups,
    reference,
    median_total,
    *,
    max_chunk=3000,
    sizes=(21, 41, 61, 81, 101),
    min_mean=0.1,
    max_genes=2000,
    seed=0,
):
    """Deconvolution size factors (Lun, Bach and Marioni 2016) with exact FFT circulant solver."""
    block = sparse.csr_matrix(block, dtype=np.float64)
    totals = np.asarray(block.sum(axis=1)).ravel()
    out = np.where(totals > 0, totals / median_total, 1.0)
    rng = np.random.default_rng(seed)
    ref_global = reference * median_total
    max_sz = max(sizes)
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        idx = idx[totals[idx] > 0]
        rng.shuffle(idx)
        n_chunks = int(np.ceil(len(idx) / max_chunk))
        for chunk in np.array_split(idx, max(n_chunks, 1)):
            n = len(chunk)
            if n < 2 * min(sizes):
                continue
            x = block[chunk]
            lib = totals[chunk]
            norm = sparse.diags(1.0 / lib) @ x
            pseudo = np.asarray(norm.mean(axis=0)).ravel() * lib.mean()
            genes = np.flatnonzero(pseudo >= min_mean)
            if len(genes) < 50:
                continue
            if len(genes) > max_genes:
                genes = genes[np.argsort(-pseudo[genes])[:max_genes]]
            order = np.argsort(lib)
            ring = np.concatenate([order[::2], order[1::2][::-1]])
            y = norm[ring][:, genes].toarray()
            pad = min(max_sz, n)
            y_ext = np.vstack([y, y[:pad]])
            cum = np.empty((len(y_ext) + 1, len(genes)), dtype=np.float64)
            cum[0] = 0.0
            np.cumsum(y_ext, axis=0, out=cum[1:])
            inv_pseudo = 1.0 / pseudo[genes]

            # Exact normal equations (sum_s C_s^T C_s + w^2 I) theta = sum_s C_s^T b_s + w^2 prior
            # solved in O(n log n) via 1D FFT because every ring-window block C_s is circulant.
            w2 = 1e-6
            prior = lib[ring] / lib.mean() / n
            denom = np.full(n // 2 + 1, w2, dtype=np.float64)
            num = np.fft.rfft(w2 * prior)
            for size in sizes:
                if size >= n:
                    continue
                pool = (cum[size : size + n] - cum[:n]) * inv_pseudo
                est = np.median(pool, axis=1)
                ker = np.zeros(n, dtype=np.float64)
                ker[:size] = 1.0
                fk = np.fft.rfft(ker)
                denom += fk.real * fk.real + fk.imag * fk.imag
                num += fk * np.fft.rfft(est)
            theta = np.fft.irfft(num / denom, n=n)
            sf = np.empty(n)
            sf[ring] = theta * lib[ring]
            good = sf > 0
            if good.sum() < n / 2:
                continue
            normed = sparse.diags(1.0 / np.where(good, sf, 1.0)) @ x
            chunk_profile = np.asarray(normed[good].mean(axis=0)).ravel()
            ok = (ref_global > 0) & (chunk_profile > 0)
            ok &= ref_global >= np.quantile(ref_global[ok], 0.5) if ok.any() else ok
            scale = np.median(chunk_profile[ok] / ref_global[ok]) if ok.any() else 1.0
            sf = sf * scale
            out[chunk[good]] = sf[good]
    return out


@dataclass
class DonorMoments:
    """Per donor and identity: cell counts and per-gene feature sums."""

    donors: np.ndarray
    identities: np.ndarray
    genes: np.ndarray
    counts: np.ndarray
    sums: np.ndarray
    sumsq: np.ndarray
    sample: sparse.csr_matrix | None = None
    sample_donor: np.ndarray | None = None
    sample_identity: np.ndarray | None = None
    library: np.ndarray | None = None
    reference: np.ndarray | None = None
    median_total: float | None = None

    def means(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.sums / self.counts[:, :, None]

    def noise(self):
        n = self.counts[:, :, None].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            var = (self.sumsq - self.sums**2 / n) / (n - 1)
            return np.clip(var, 0, None) / n

    def within_variance(self):
        n = self.counts[:, :, None].astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            ss = np.where(n > 0, self.sumsq - self.sums**2 / np.where(n > 0, n, 1), 0)
        dof = np.clip(self.counts - 1, 0, None).sum(axis=0)
        return np.clip(ss.sum(axis=0), 0, None) / np.where(dof > 0, dof, 1)[:, None]

    def supported(self, min_cells=2):
        return (self.counts >= min_cells).all(axis=1)

    def subset(self, donors=None, genes=None):
        d = np.arange(len(self.donors)) if donors is None else np.asarray(donors)
        if d.dtype == bool:
            d = np.flatnonzero(d)
        g = None if genes is None else self._gene_index(genes)
        k_n = self.sums.shape[1]
        if g is None:
            sums_sub = self.sums[d]
            sumsq_sub = self.sumsq[d]
            genes_sub = self.genes
            ref_sub = self.reference
        elif donors is None:
            sums_sub = self.sums[:, :, g]
            sumsq_sub = self.sumsq[:, :, g]
            genes_sub = self.genes[g]
            ref_sub = None if self.reference is None else self.reference[g]
        else:
            k_idx = np.arange(k_n)
            sums_sub = self.sums[d[:, None, None], k_idx[None, :, None], g[None, None, :]]
            sumsq_sub = self.sumsq[d[:, None, None], k_idx[None, :, None], g[None, None, :]]
            genes_sub = self.genes[g]
            ref_sub = None if self.reference is None else self.reference[g]
        keep = None
        if self.sample is not None:
            keep = np.isin(self.sample_donor, d)
            remap = np.full(len(self.donors), -1)
            remap[d] = np.arange(len(d))
            sample_sub = self.sample[keep] if g is None else self.sample[keep][:, g]
        else:
            sample_sub = None
        return DonorMoments(
            donors=self.donors[d],
            identities=self.identities,
            genes=genes_sub,
            counts=self.counts[d],
            sums=sums_sub,
            sumsq=sumsq_sub,
            sample=sample_sub,
            sample_donor=None if keep is None else remap[self.sample_donor[keep]],
            sample_identity=None if keep is None else self.sample_identity[keep],
            library=None if self.library is None else self.library[d],
            reference=ref_sub,
            median_total=self.median_total,
        )

    def _gene_index(self, genes):
        genes = np.asarray(genes)
        if genes.dtype.kind in "iu":
            return genes
        lookup = {g: i for i, g in enumerate(self.genes)}
        missing = [g for g in genes if g not in lookup]
        if missing:
            raise KeyError(f"Genes not in the moments: {missing[:5]}")
        return np.array([lookup[g] for g in genes])


def _codes(values, levels=None):
    values = np.asarray(values).astype(str)
    if levels is None:
        levels = np.unique(values)
    else:
        levels = np.asarray(levels).astype(str)
    lookup = {v: i for i, v in enumerate(levels)}
    if not set(np.unique(values)) <= set(lookup):
        raise ValueError("Values outside the declared levels")
    return np.array([lookup[v] for v in values]), levels


def donor_moments(
    blocks,
    donors,
    identities,
    *,
    gene_names=None,
    n_genes=None,
    reference=None,
    median_total=None,
    size_factors=None,
    sample_cells=20_000,
    seed=0,
    block_size=20_000,
) -> DonorMoments:
    """Accumulate donor-identity moments of scran-normalised log expression in one pass."""
    donors = np.asarray(donors).astype(str)
    identities = np.asarray(identities).astype(str)
    if donors.shape != identities.shape:
        raise ValueError("donors and identities must have one value per cell")
    valid = (donors != "nan") & (donors != "None") & (identities != "nan") & (identities != "None")
    d_levels = np.unique(donors[valid])
    k_levels = np.unique(identities[valid])
    d_code = np.full(len(donors), -1)
    k_code = np.full(len(donors), -1)
    d_code[valid] = _codes(donors[valid], d_levels)[0]
    k_code[valid] = _codes(identities[valid], k_levels)[0]
    n_cells = len(donors)
    is_backed = (
        hasattr(blocks, "shape")
        and not sparse.issparse(blocks)
        and not isinstance(blocks, np.ndarray)
    )
    if is_backed:
        backed_mat = blocks
        if backed_mat.shape[0] != n_cells:
            raise ValueError("One donor and identity per row are required")
        n_genes = backed_mat.shape[1]
        if size_factors is None and (reference is None or median_total is None):
            ref_blocks = (
                (
                    np.arange(s, min(s + block_size, n_cells)),
                    sparse.csr_matrix(backed_mat[s : min(s + block_size, n_cells)]),
                )
                for s in range(0, n_cells, block_size)
            )
            reference, median_total = count_reference(ref_blocks, valid)
        blocks = (
            (
                np.arange(s, min(s + block_size, n_cells)),
                sparse.csr_matrix(backed_mat[s : min(s + block_size, n_cells)]),
            )
            for s in range(0, n_cells, block_size)
        )
    elif (
        not hasattr(blocks, "__iter__") or sparse.issparse(blocks) or isinstance(blocks, np.ndarray)
    ):
        matrix = sparse.csr_matrix(blocks)
        if matrix.shape[0] != n_cells:
            raise ValueError("One donor and identity per row are required")
        n_genes = matrix.shape[1]
        if reference is None or median_total is None:
            reference, median_total = count_reference([(np.arange(n_cells), matrix)], valid)
        blocks = (
            (np.arange(s, min(s + block_size, n_cells)), matrix[s : s + block_size])
            for s in range(0, n_cells, block_size)
        )
    elif size_factors is None and (reference is None or median_total is None):
        raise ValueError("Streamed blocks need reference and median_total (count_reference)")
    if n_genes is None:
        if gene_names is None:
            raise ValueError("n_genes or gene_names is required for streamed blocks")
        n_genes = len(gene_names)
    genes = np.asarray(gene_names if gene_names is not None else np.arange(n_genes)).astype(str)
    D, K = len(d_levels), len(k_levels)
    sums = np.zeros((D * K, n_genes))
    sumsq = np.zeros((D * K, n_genes))
    counts = np.zeros(D * K, dtype=np.int64)
    library = np.zeros(D * K)
    rng = np.random.default_rng(seed)
    rate = min(1.0, sample_cells / max(1, int(valid.sum())))
    sample_parts, sample_d, sample_k = [], [], []
    for rows, block in blocks:
        rows = np.asarray(rows)
        block = sparse.csr_matrix(block)
        totals = np.asarray(block.sum(axis=1)).ravel()
        ok = valid[rows] & (totals > 0)
        if not ok.any():
            continue
        block, rows, totals = block[ok], rows[ok], totals[ok]
        if size_factors is not None:
            size = np.asarray(size_factors, dtype=float)[rows]
        else:
            size = pooled_size_factors(block, k_code[rows], reference, median_total, seed=seed)
        h = _scran_log(block, size)
        cell = d_code[rows] * K + k_code[rows]
        onehot = sparse.csr_matrix(
            (np.ones(len(rows)), (cell, np.arange(len(rows)))), shape=(D * K, len(rows))
        )
        # Gene-chunked accumulation caps peak scratch at ~128 MB even for million-cell cohorts.
        oh_h = (onehot @ h).tocsc()
        h2 = h.copy()
        h2.data **= 2
        oh_h2 = (onehot @ h2).tocsc()
        g_step = max(256, min(4096, 16_000_000 // max(D * K, 1)))
        for g0 in range(0, n_genes, g_step):
            g1 = min(g0 + g_step, n_genes)
            sums[:, g0:g1] += oh_h[:, g0:g1].toarray()
            sumsq[:, g0:g1] += oh_h2[:, g0:g1].toarray()
        del oh_h, oh_h2, h2
        counts += np.bincount(cell, minlength=D * K)
        library += np.bincount(cell, weights=totals, minlength=D * K)
        pick = rng.random(len(rows)) < rate
        if pick.any():
            sample_parts.append(h[pick].astype(np.float32))
            sample_d.append(d_code[rows[pick]])
            sample_k.append(k_code[rows[pick]])
    sample = sparse.vstack(sample_parts).tocsr() if sample_parts else None
    return DonorMoments(
        donors=d_levels,
        identities=k_levels,
        genes=genes,
        counts=counts.reshape(D, K),
        sums=sums.reshape(D, K, n_genes),
        sumsq=sumsq.reshape(D, K, n_genes),
        sample=sample,
        sample_donor=np.concatenate(sample_d) if sample_d else None,
        sample_identity=np.concatenate(sample_k) if sample_k else None,
        library=library.reshape(D, K),
        reference=reference,
        median_total=median_total,
    )


def _stratum_index(mom, strata):
    if strata is None:
        return {"all": np.ones(len(mom.donors), dtype=bool)}
    if isinstance(strata, pd.Series):
        strata = strata.to_dict()
    labels = np.array([str(strata[d]) for d in mom.donors])
    out = {s: labels == s for s in np.unique(labels)}
    out["all"] = np.ones(len(mom.donors), dtype=bool)
    return out


def _eb_means_fast(
    counts_s: np.ndarray, means_chunk: np.ndarray, within_chunk: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized BLUP posterior means & variances using pooled within-cell variance."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        s2_global = np.nanmean(np.where(within_chunk > 0.0, within_chunk, np.nan), axis=0)
        s2_global = np.where(np.isfinite(s2_global) & (s2_global > 0.0), s2_global, 1.0)
        s2_cell = np.where(
            np.isfinite(within_chunk) & (within_chunk > 0.0), within_chunk, s2_global[None, :]
        )
    m_eb, v_eb, _ = eb_blup_means(counts_s, means_chunk, s2_cell)
    return m_eb, v_eb


def gene_screen(
    mom: DonorMoments,
    strata=None,
    *,
    min_cells=2,
    min_donors=5,
    min_mean=1e-4,
    chunk=2000,
    available_case: bool = False,
) -> pd.DataFrame:
    """Decompose every gene's donor variance in each stratum and over all donors."""
    frames = []
    n_g = len(mom.genes)
    for name, rows in _stratum_index(mom, strata).items():
        if available_case:
            keep = rows & (mom.counts.sum(axis=1) >= max(min_cells, 2))
        else:
            keep = rows & mom.supported(min_cells)
        n_kept = int(keep.sum())
        if n_kept < max(2, min_donors):
            continue
        counts_i = mom.counts[keep]
        counts_f = counts_i.astype(np.float64)
        n_3 = counts_f[:, :, None]
        n_pos = np.where(n_3 > 0, n_3, 1.0)
        dof_k = np.clip(counts_i - 1, 0, None).sum(axis=0)
        dof_safe = np.where(dof_k > 0, dof_k, 1)[:, None]
        if available_case:
            p_use, fcov, _ = eb_dirichlet_props(counts_i)
            p_bar = p_use.mean(axis=0)
        else:
            p_use = counts_f / counts_f.sum(axis=1, keepdims=True)
            fcov = _screen_fraction_cov(counts_i)
            p_bar = p_use.mean(axis=0)

        parts = []
        within_parts = []
        level_parts = []
        for start in range(0, n_g, chunk):
            end = min(start + chunk, n_g)
            sums_c = mom.sums[keep, :, start:end]
            sumsq_c = mom.sumsq[keep, :, start:end]
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                means_c = sums_c / n_3
                ss_c = np.where(n_3 > 0, sumsq_c - (sums_c * sums_c) / n_pos, 0.0)
                within_k_c = np.clip(ss_c.sum(axis=0), 0.0, None) / dof_safe
                if available_case:
                    within_c = p_bar @ np.nan_to_num(within_k_c, nan=0.0)
                    level_c = np.einsum(
                        "k,kg->g", p_bar, np.nan_to_num(np.nanmean(means_c, axis=0), nan=0.0)
                    )
                    m_eb, v_eb = _eb_means_fast(counts_i, means_c, within_k_c)
                    res_c = _screen_decompose(p_use, m_eb, v_eb, fraction_cov=fcov, posterior=True)
                else:
                    var_c = (sumsq_c - (sums_c * sums_c) / n_3) / (n_3 - 1.0)
                    noise_c = np.clip(var_c, 0.0, None) / n_3
                    within_c = p_bar @ within_k_c
                    level_c = np.einsum("k,kg->g", p_bar, np.nanmean(means_c, axis=0))
                    res_c = _screen_decompose(p_use, means_c, noise_c, fraction_cov=fcov)
            parts.append(res_c[["observed", "composition", "activity", "interaction", "delta"]])
            within_parts.append(within_c)
            level_parts.append(level_c)

        res = pd.concat(parts, ignore_index=True)
        res.insert(0, "gene", mom.genes)
        res.insert(0, "stratum", name)
        res.insert(2, "n_donors", n_kept)
        res["mean"] = np.concatenate(level_parts)
        res["within"] = np.concatenate(within_parts)
        with np.errstate(invalid="ignore", divide="ignore"):
            for c in ("composition", "activity", "interaction", "delta"):
                res[c + "_share"] = res[c] / res["observed"]
            res["donor_signal"] = res["activity"] / res["within"]
        res.loc[res["mean"] < min_mean, "donor_signal"] = np.nan
        frames.append(res)
    if not frames:
        raise ValueError("No stratum has enough supported donors")
    return pd.concat(frames, ignore_index=True)


def select_genes(
    screen: pd.DataFrame,
    n_genes=3000,
    *,
    stratum="all",
    include=(),
    min_mean=1e-4,
    exclude=EXCLUDE,
    species: str = "auto",
) -> np.ndarray:
    """Genes with the largest donor signal in one stratum, excluding technical families."""
    s = screen[screen.stratum == stratum]
    s = s[(s["mean"] >= min_mean) & np.isfinite(s.donor_signal) & (s.activity > 0)]
    if exclude and species != "none":
        fam = technical_genes(s.gene.to_numpy(), species=species)
        s = s[~np.isin(fam, list(exclude))]
    top = s.sort_values("donor_signal", ascending=False).gene.head(n_genes).tolist()
    extra = [g for g in include if g not in set(top) and g in set(screen.gene)]
    return np.array(top + extra)


def _varimax(loadings: np.ndarray, max_iter=500, tol=1e-8):
    """Kaiser varimax rotation (unnormalised) of a genes x factors matrix."""
    p, k = loadings.shape
    if k < 2:
        return loadings, np.eye(k)
    r = np.eye(k)
    obj = 0.0
    for _ in range(max_iter):
        lam = loadings @ r
        u, s, vt = np.linalg.svd(loadings.T @ (lam**3 - lam @ np.diag((lam**2).sum(0)) / p))
        r = u @ vt
        new = s.sum()
        if new - obj < tol * max(new, 1e-300):
            break
        obj = new
    return loadings @ r, r


@dataclass
class DonorProgrammes:
    """Signed programme loadings on standardised scran or library log1p features.

    Stores the discovery ``reference`` gene shares and ``median_total`` so that
    :meth:`score` projects new query cohorts onto the exact discovery pseudo-cell scale.
    Persist and reload trained programmes with :meth:`save` and :meth:`load`.

    Attributes
    ----------
    genes
        Array of screened gene names in loading order.
    loadings
        Varimax-rotated loading matrix of shape ``(n_programmes, n_genes)``.
    scale
        Per-gene standardisation scales (within-donor SDs) of shape ``(n_genes,)``.
    eigenvalues
        Eigenvalues of the noise-corrected donor covariance matrix.
    explained
        Fraction of donor-level variance explained by each programme.
    diagnostics
        Normalisation mode, rank selection metadata, and gene-screen diagnostics.
    median_total
        Median library total recorded on the discovery cohort.
    reference
        Discovery pseudo-cell gene-share reference vector used for ``scran`` scoring.
    """

    genes: np.ndarray
    loadings: np.ndarray
    scale: np.ndarray
    eigenvalues: np.ndarray
    explained: np.ndarray
    diagnostics: dict = field(default_factory=dict)
    median_total: float | None = None
    reference: np.ndarray | None = None
    center: np.ndarray | None = None

    @property
    def weights(self) -> np.ndarray:
        return self.loadings / self.scale[None, :]

    def score(
        self, counts, gene_names, *, size_factors=None, identities=None, chunk_size: int = 8192
    ) -> np.ndarray:
        """Score cells from a count matrix (sparse, dense, or backed h5ad)."""
        gene_names = np.asarray(gene_names).astype(str)
        lookup = {g: i for i, g in enumerate(gene_names)}
        missing = [g for g in self.genes if g not in lookup]
        if missing:
            raise KeyError(f"Programme genes missing from the counts: {missing[:5]}")
        cols = np.array([lookup[g] for g in self.genes])
        wt = self.weights.T
        offset = None if self.center is None else (np.asarray(self.center, dtype=np.float64) @ wt)
        is_backed = not sparse.issparse(counts) and not isinstance(counts, np.ndarray)
        if is_backed:
            n_cells = counts.shape[0]
            if size_factors is None:
                if self.diagnostics.get("normalisation") == "library":
                    size_factors, _ = library_size_factors(
                        counts, chunk_size=chunk_size, median_total=self.median_total
                    )
                else:
                    groups = (
                        np.zeros(n_cells, dtype=int)
                        if identities is None
                        else np.asarray(identities).astype(str)
                    )
                    ref_use = (
                        self.reference
                        if (self.reference is not None and len(self.reference) == counts.shape[1])
                        else None
                    )
                    size_factors, _, _ = _backed_pooled_size_factors(
                        counts,
                        groups,
                        chunk_size=max(chunk_size, 20_000),
                        ref=ref_use,
                        med=self.median_total,
                    )
            out = np.empty((n_cells, len(self.loadings)), dtype=np.float64)
            for start in range(0, n_cells, chunk_size):
                end = min(start + chunk_size, n_cells)
                blk = sparse.csr_matrix(counts[start:end])[:, cols]
                sc_blk = np.asarray(_scran_log(blk, size_factors[start:end]) @ wt)
                if offset is not None:
                    sc_blk -= offset[None, :]
                out[start:end] = sc_blk
            return out
        block = sparse.csr_matrix(counts)
        if size_factors is None:
            if self.diagnostics.get("normalisation") == "library":
                size_factors, _ = library_size_factors(
                    block, chunk_size=chunk_size, median_total=self.median_total
                )
            else:
                totals = np.asarray(block.sum(axis=1)).ravel()
                groups = (
                    np.zeros(block.shape[0], dtype=int)
                    if identities is None
                    else np.asarray(identities).astype(str)
                )
                pos = totals[totals > 0]
                median = self.median_total or (float(np.median(pos)) if len(pos) > 0 else 1.0)
                if self.reference is not None and len(self.reference) == block.shape[1]:
                    ref = self.reference
                else:
                    ref = _full_reference(block)
                size_factors = pooled_size_factors(block, groups, ref, median)
        out = np.asarray(_scran_log(block[:, cols], size_factors) @ wt)
        if offset is not None:
            out -= offset[None, :]
        return out

    def save(self, path) -> Path:
        """Persist programme weights, scaling, centering, and reference pseudo-cell to ``.npz``."""
        import json

        dest = Path(path)
        if dest.suffix != ".npz":
            dest = dest.with_suffix(".npz")
        dest.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "diagnostics": self.diagnostics,
            "median_total": self.median_total,
            "has_reference": self.reference is not None,
            "has_center": self.center is not None,
        }
        arrays = {
            "genes": np.asarray(self.genes, dtype="U"),
            "loadings": np.asarray(self.loadings, dtype=np.float64),
            "scale": np.asarray(self.scale, dtype=np.float64),
            "eigenvalues": np.asarray(self.eigenvalues, dtype=np.float64),
            "explained": np.asarray(self.explained, dtype=np.float64),
            "meta_json": np.array(json.dumps(meta, default=str)),
        }
        if self.reference is not None:
            arrays["reference"] = np.asarray(self.reference, dtype=np.float64)
        if self.center is not None:
            arrays["center"] = np.asarray(self.center, dtype=np.float64)
        np.savez_compressed(dest, **arrays)
        return dest

    @classmethod
    def load(cls, path) -> DonorProgrammes:
        """Load a persisted ``DonorProgrammes`` archive written by ``save()``."""
        import json

        src = Path(path)
        with np.load(src, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"].item()))
            ref = data["reference"].copy() if meta.get("has_reference") else None
            ctr = (
                data["center"].copy()
                if (meta.get("has_center") and "center" in data.files)
                else None
            )
            return cls(
                genes=data["genes"].astype(str),
                loadings=data["loadings"].copy(),
                scale=data["scale"].copy(),
                eigenvalues=data["eigenvalues"].copy(),
                explained=data["explained"].copy(),
                diagnostics=meta.get("diagnostics", {}),
                median_total=meta.get("median_total"),
                reference=ref,
                center=ctr,
            )

    def top_genes(self, n=20) -> pd.DataFrame:
        rows = []
        for j, w in enumerate(self.loadings):
            for sign, order in (("+", np.argsort(-w)), ("-", np.argsort(w))):
                for rank, g in enumerate(order[:n]):
                    if (w[g] > 0) == (sign == "+") and w[g] != 0:
                        rows.append((f"P{j + 1}", sign, rank + 1, self.genes[g], float(w[g])))
        return pd.DataFrame(rows, columns=["programme", "direction", "rank", "gene", "loading"])


def _within_cell_covariance(mom: DonorMoments, cols, scale: np.ndarray):
    """Chunked centered BLAS within-cell covariance (~24 MB peak scratch, exact PSD)."""
    if mom.sample is None or len(mom.sample_donor) < 10:
        return None
    means = mom.means()[:, :, cols]
    sample_sub = mom.sample[:, cols].tocsr()
    k_n = len(mom.identities)
    g_n = len(cols)
    out = np.zeros((k_n, g_n, g_n), dtype=np.float64)
    inv_scale_outer = 1.0 / np.outer(scale, scale)
    chunk_rows = max(256, min(2048, 3_000_000 // max(g_n, 1)))
    for k in range(k_n):
        rows_k = np.flatnonzero(mom.sample_identity == k)
        n_k = len(rows_k)
        if n_k <= 2:
            continue
        means_k = means[:, k, :]
        d_k = mom.sample_donor[rows_k]
        acc = np.zeros((g_n, g_n), dtype=np.float64)
        for start in range(0, n_k, chunk_rows):
            end = min(start + chunk_rows, n_k)
            blk = sample_sub[rows_k[start:end]].toarray().astype(np.float64, copy=False)
            blk -= means_k[d_k[start:end]]
            acc += blk.T @ blk
        out[k] = (acc / (n_k - 1)) * inv_scale_outer
    return out


def donor_design(mom: DonorMoments, strata=None, covariates=None, keep=None):
    keep = np.ones(len(mom.donors), dtype=bool) if keep is None else keep
    donors = mom.donors[keep]
    parts = [np.ones((len(donors), 1))]
    if strata is not None:
        st = strata.to_dict() if isinstance(strata, pd.Series) else strata
        lab = pd.Series([str(st[d]) for d in donors])
        parts.append(pd.get_dummies(lab, drop_first=True).to_numpy(float))
    if covariates is not None:
        cov = covariates.reindex(donors)
        if cov.isna().any().any():
            raise ValueError("Covariates are missing for some donors")
        for c in cov:
            col = cov[c]
            if col.dtype.kind in "biuf":
                parts.append(col.to_numpy(float)[:, None] - col.mean())
            else:
                parts.append(pd.get_dummies(col.astype(str), drop_first=True).to_numpy(float))
    x = np.hstack(parts)
    rank = int(np.linalg.matrix_rank(x))
    if rank >= len(donors) - 2:
        raise ValueError("Too many design columns for the donors")
    return x, rank


def _donor_covariance(
    mom: DonorMoments,
    genes,
    min_cells,
    strata=None,
    covariates=None,
    scale="within",
    depth=True,
    *,
    subjects=None,
    centre_within_donor: bool = False,
    available_case: bool = False,
):
    if scale not in ("within", "donor"):
        raise ValueError('scale must be "within" or "donor"')
    cols = mom._gene_index(genes)
    keep = (
        (mom.counts.sum(axis=1) >= max(min_cells, 2))
        if available_case
        else mom.supported(min_cells)
    )
    if keep.sum() < 3:
        raise ValueError("Fewer than three donors pass the cell support")
    counts = mom.counts[keep].astype(float)
    p_bar = (counts / counts.sum(axis=1, keepdims=True)).mean(axis=0)
    sub_k = mom.subset(keep, cols)
    within = np.nan_to_num(sub_k.within_variance(), nan=0.0)
    sd = np.sqrt(np.clip(p_bar @ within, 1e-12, None))
    raw_means = sub_k.means()
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        center_g = np.einsum(
            "k,kg->g", p_bar, np.nan_to_num(np.nanmean(raw_means, axis=0), nan=0.0)
        )
    x, _ = donor_design(mom, strata, covariates, keep)
    D, K, G = raw_means.shape
    means = raw_means / sd

    subj_arr = None
    if centre_within_donor and subjects is not None:
        smap = subjects.to_dict() if isinstance(subjects, pd.Series) else subjects
        subj_arr = np.array([str(smap[d]) for d in mom.donors[keep]])

    lib = None
    if depth and mom.library is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            lib = np.log(mom.library[keep] / mom.counts[keep])

    wcov = _within_cell_covariance(sub_k, np.arange(len(cols)), sd)
    has_sample_k = (
        np.array([(sub_k.sample_identity == k).sum() > 2 for k in range(K)], dtype=bool)
        if wcov is not None
        else np.zeros(K, dtype=bool)
    )
    noise_all = None if (wcov is not None and has_sample_k.all()) else (sub_k.noise() / sd**2)

    x_scale = np.linalg.norm(x, ord=2)
    per_k = []
    for k in range(K):
        ok_k = (counts[:, k] >= min_cells) & np.isfinite(means[:, k]).all(axis=1)
        d_k = int(ok_k.sum())
        if d_k < 3:
            continue
        x_k = x[ok_k].copy()
        m_k = means[ok_k, k].copy()
        multi_groups_k: list[np.ndarray] = []
        if subj_arr is not None:
            _, inv_s, cnt_s = np.unique(subj_arr[ok_k], return_inverse=True, return_counts=True)
            for si in np.flatnonzero(cnt_s >= 2):
                rows_s = np.flatnonzero(inv_s == si)
                multi_groups_k.append(rows_s)
                m_k[rows_s] -= m_k[rows_s].mean(axis=0, keepdims=True)
                x_k[rows_s] -= x_k[rows_s].mean(axis=0, keepdims=True)
        n_multi_k = len(multi_groups_k)

        if lib is not None:
            col = np.nan_to_num(lib[ok_k, k] - np.nanmean(lib[ok_k, k]))
            for rows_s in multi_groups_k:
                col[rows_s] -= col[rows_s].mean()
            xk_full = np.hstack([x_k, col[:, None]])
            tol_k = (
                max(xk_full.shape)
                * np.finfo(float).eps
                * max(x_scale, float(np.linalg.norm(col)), 1.0)
            )
        else:
            xk_full = x_k
            tol_k = max(xk_full.shape) * np.finfo(float).eps * max(x_scale, 1.0)

        u_k, s_k, _ = np.linalg.svd(xk_full, full_matrices=False)
        uk_keep = u_k[:, s_k > tol_k]
        q_k = min(d_k - 1, n_multi_k + uk_keep.shape[1])
        if d_k <= q_k:
            continue
        resid_k = m_k - uk_keep @ (uk_keep.T @ m_k) if uk_keep.shape[1] > 0 else m_k
        per_k.append((k, ok_k, resid_k, d_k, q_k))

    if not per_k:
        raise ValueError("No identity had enough supported donors to estimate covariance")

    w_sum = sum(float(p_bar[k]) for k, *_ in per_k)
    cov = np.zeros((G, G), dtype=np.float64)
    used_sample = False
    for k, ok_k, resid_k, d_k, q_k in per_k:
        wk = float(p_bar[k]) / w_sum if w_sum > 0 else 1.0 / len(per_k)
        cov += wk * (resid_k.T @ resid_k) / d_k
        dof_fac = 1.0 - q_k / d_k
        if wcov is not None and has_sample_k[k]:
            inv_n_k = float((1.0 / counts[ok_k, k]).mean()) * dof_fac
            cov -= (wk * inv_n_k) * wcov[k]
            used_sample = True
        else:
            cov -= np.diag(wk * np.nanmean(noise_all[ok_k, k], axis=0) * dof_fac)

    correction = "sample" if used_sample else "diagonal"
    if scale == "donor":
        v = np.diag(cov).copy()
        floor = max(np.median(v[v > 0]) * 1e-3, 1e-12) if (v > 0).any() else 1e-12
        s2 = np.sqrt(np.clip(v, floor, None))
        cov = cov / np.outer(s2, s2)
        sd = sd * s2
    return cov, sd, keep, correction, center_g


def _programmes(
    eig,
    n_programmes,
    genes,
    scale,
    mom,
    rotate,
    diagnostics,
    full_reference=None,
    center=None,
):
    values, vectors, cov = eig
    lead = vectors[:, :n_programmes] * np.sqrt(np.clip(values[:n_programmes], 0, None))
    if rotate:
        lead, _ = _varimax(lead)
    norm = np.linalg.norm(lead, axis=0)
    loadings = (lead / np.where(norm > 0, norm, 1)).T
    flip = np.sign(loadings[np.arange(len(loadings)), np.abs(loadings).argmax(axis=1)])
    flip[flip == 0] = 1.0
    loadings *= flip[:, None]
    carried = np.einsum("jg,gh,jh->j", loadings, cov, loadings)
    order = np.argsort(carried)[::-1]
    total = np.clip(np.trace(cov), 1e-300, None)
    return DonorProgrammes(
        genes=genes,
        loadings=loadings[order],
        scale=scale,
        eigenvalues=values,
        explained=carried[order] / total,
        diagnostics=dict(diagnostics),
        median_total=mom.median_total,
        reference=full_reference,
        center=center,
    )


def discover(
    mom: DonorMoments,
    n_programmes: int,
    genes,
    *,
    min_cells=2,
    strata=None,
    centre_within_strata=False,
    covariates=None,
    scale="within",
    depth=True,
    rotate=True,
    subjects=None,
    centre_within_donor: bool = False,
    available_case: bool = False,
    full_reference=None,
) -> DonorProgrammes:
    """Programmes from the noise-corrected donor covariance within identities."""
    if n_programmes < 1:
        raise ValueError("n_programmes must be at least 1")
    if centre_within_strata and strata is None:
        raise ValueError("centre_within_strata needs strata")
    genes = np.asarray(genes).astype(str)
    if len(genes) == 0:
        raise ValueError("No genes provided for programme discovery")
    if n_programmes > len(genes):
        raise ValueError(f"n_programmes ({n_programmes}) exceeds available genes ({len(genes)})")
    cov, scale_g, keep, correction, center_g = _donor_covariance(
        mom,
        genes,
        min_cells,
        strata if centre_within_strata else None,
        covariates,
        scale,
        depth,
        subjects=subjects,
        centre_within_donor=centre_within_donor,
        available_case=available_case,
    )
    values, vectors = _top_eigh(cov, int(n_programmes))
    eig = (values, vectors, cov)
    truncated_pos = len(values) < cov.shape[0] and len(values) > 0 and float(values[-1]) > 0.0
    diagnostics = {
        "n_donors": int(keep.sum()),
        "noise_correction": correction,
        "centre_within_strata": bool(centre_within_strata),
        "positive_eigenvalues": None if truncated_pos else int((values > 0).sum()),
        "positive_eigenvalues_min": int((values > 0).sum()),
        "computed_eigenvalues": int(len(values)),
        "scale": scale,
        "depth_adjusted": bool(depth),
        "covariates": [] if covariates is None else list(covariates.columns),
    }
    return _programmes(
        eig, n_programmes, genes, scale_g, mom, rotate, diagnostics, full_reference, center=center_g
    )


def split_donors(mom: DonorMoments, strata=None, *, subjects=None, seed=0):
    """Split samples into two disjoint halves, never splitting the same subject across halves."""
    rng = np.random.default_rng(seed)
    st_map = None
    if strata is not None:
        st_map = strata.to_dict() if isinstance(strata, pd.Series) else strata

    if subjects is not None:
        smap = subjects.to_dict() if isinstance(subjects, pd.Series) else subjects
        subj_arr = np.array([str(smap[d]) for d in mom.donors])
        uniq_s = np.unique(subj_arr)
        if len(uniq_s) < len(mom.donors):
            # Assign whole subjects to halves, stratified by each subject's stratum signature.
            subj_strata = []
            for su in uniq_s:
                if st_map is None:
                    subj_strata.append("all")
                else:
                    s_set = sorted({str(st_map[d]) for d in mom.donors[subj_arr == su]})
                    subj_strata.append("|".join(s_set))
            subj_strata_arr = np.array(subj_strata)
            first_subj = np.zeros(len(uniq_s), dtype=bool)
            for s in np.unique(subj_strata_arr):
                idx = rng.permutation(np.flatnonzero(subj_strata_arr == s))
                first_subj[idx[: len(idx) // 2]] = True
            # Ensure both halves have at least 1 subject when a bucket has size 1.
            if not first_subj.any() and len(uniq_s) >= 2:
                first_subj[rng.permutation(len(uniq_s))[: len(uniq_s) // 2]] = True
            in_first = set(uniq_s[first_subj].tolist())
            first = np.array([su in in_first for su in subj_arr], dtype=bool)
            return first, ~first

    if st_map is None:
        labels = np.zeros(len(mom.donors), dtype=int)
    else:
        labels = np.array([str(st_map[d]) for d in mom.donors])
    first = np.zeros(len(mom.donors), dtype=bool)
    for s in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == s))
        first[idx[: len(idx) // 2]] = True
    return first, ~first


def match(a: np.ndarray, b: np.ndarray):
    sim = np.abs(a @ b.T)
    row, col = linear_sum_assignment(-sim)
    return sim[row, col], col


def choose_rank(
    mom: DonorMoments,
    genes,
    *,
    max_rank=15,
    threshold=0.8,
    strata=None,
    n_splits=3,
    seed=0,
    min_cells=2,
    screen_in_folds: bool = False,
    n_genes: int | None = None,
    include=(),
    exclude=EXCLUDE,
    species: str = "auto",
    **kwargs,
):
    """Rank yielding the most programmes reproduced in independent donor halves."""
    rows = []
    genes = np.asarray(genes).astype(str)
    mom_g = mom if screen_in_folds else mom.subset(None, genes)
    target_n = int(n_genes) if n_genes is not None else len(genes)
    centre = kwargs.get("centre_within_strata", False)
    rotate = kwargs.get("rotate", True)
    available_case = kwargs.get("available_case", False)
    eff_max = min(max_rank, target_n if screen_in_folds else len(genes))
    for split in range(n_splits):
        a, b = split_donors(mom_g, strata, subjects=kwargs.get("subjects"), seed=seed + split)
        eigs = []
        split_ok = True
        for half in (a, b):
            sub = mom_g.subset(half)
            if screen_in_folds:
                sub_screen = gene_screen(
                    sub, None, min_cells=min_cells, available_case=available_case
                )
                half_genes = select_genes(
                    sub_screen, target_n, include=include, exclude=exclude, species=species
                )
                if len(half_genes) < 1:
                    split_ok = False
                    break
            else:
                half_genes = genes
            cov, sc, _, _, ctr = _donor_covariance(
                sub,
                half_genes,
                min_cells,
                strata if centre else None,
                kwargs.get("covariates"),
                kwargs.get("scale", "within"),
                kwargs.get("depth", True),
                subjects=kwargs.get("subjects"),
                centre_within_donor=kwargs.get("centre_within_donor", False),
                available_case=available_case,
            )
            values, vectors = _top_eigh(cov, min(eff_max, len(half_genes)))
            eigs.append(((values, vectors, cov), half_genes, sc, sub, ctr))
        if not split_ok:
            continue
        r_cap = min(eff_max, len(eigs[0][1]), len(eigs[1][1]))
        for r in range(1, r_cap + 1):
            pa, pb = (
                _programmes(e, r, hg, sc, sub, rotate, {}, center=ctr)
                for e, hg, sc, sub, ctr in eigs
            )
            if screen_in_folds:
                _col, _sign, sim = _align(pa, pb)
            else:
                sim, _ = match(pa.loadings, pb.loadings)
            rows.append(
                {
                    "split": split,
                    "rank": r,
                    "min_cosine": float(sim.min()),
                    "mean_cosine": float(sim.mean()),
                    "reproduced": int((sim >= threshold).sum()),
                }
            )
    if not rows:
        return 1, pd.DataFrame(
            columns=["rank", "min_cosine", "mean_cosine", "reproduced", "chosen"]
        )
    table = pd.DataFrame(rows)
    summary = (
        table.groupby("rank")
        .agg(
            min_cosine=("min_cosine", "median"),
            mean_cosine=("mean_cosine", "median"),
            reproduced=("reproduced", "median"),
        )
        .reset_index()
    )
    best = summary.reproduced.max()
    rank = int(summary[summary.reproduced == best]["rank"].min()) if best > 0 else 1
    summary["chosen"] = summary["rank"] == rank
    return rank, summary


def reproducibility(
    mom: DonorMoments,
    programmes: DonorProgrammes,
    *,
    strata=None,
    n_splits=3,
    seed=100,
    min_cells=2,
    covariates=None,
    scale="within",
    centre_within_strata=False,
    depth=True,
    subjects=None,
    centre_within_donor: bool = False,
    available_case: bool = False,
    screen_in_folds: bool = False,
    n_genes: int | None = None,
    include=(),
    exclude=EXCLUDE,
    species: str = "auto",
) -> np.ndarray:
    r = len(programmes.loadings)
    mom_g = mom if screen_in_folds else mom.subset(None, programmes.genes)
    target_n = int(n_genes) if n_genes is not None else len(programmes.genes)
    scores = []
    for split in range(n_splits):
        halves = split_donors(mom_g, strata, subjects=subjects, seed=seed + split)
        worst = np.ones(r)
        for half in halves:
            sub_mom = mom_g.subset(half)
            if screen_in_folds:
                sub_screen = gene_screen(
                    sub_mom, None, min_cells=min_cells, available_case=available_case
                )
                fold_genes = select_genes(
                    sub_screen, target_n, include=include, exclude=exclude, species=species
                )
                if len(fold_genes) < r:
                    worst = np.zeros(r)
                    continue
            else:
                fold_genes = programmes.genes
            fit = discover(
                sub_mom,
                r,
                fold_genes,
                min_cells=min_cells,
                strata=strata,
                covariates=covariates,
                scale=scale,
                centre_within_strata=centre_within_strata,
                depth=depth,
                subjects=subjects,
                centre_within_donor=centre_within_donor,
                available_case=available_case,
            )
            if screen_in_folds:
                _col, _sign, sim = _align(programmes, fit)
            else:
                sim, _col = match(programmes.loadings, fit.loadings)
            worst = np.minimum(worst, sim)
        scores.append(worst)
    return np.median(np.array(scores), axis=0)


@dataclass
class Discovery:
    """Result of ``discover_programmes``."""

    programmes: DonorProgrammes
    scores: np.ndarray
    screen: pd.DataFrame
    rank_table: pd.DataFrame | None
    reproducibility: np.ndarray
    halves: tuple
    technical: pd.DataFrame
    diagnostics: dict = field(default_factory=dict)

    def genes_table(self, n=None) -> pd.DataFrame:
        rows = []
        p = self.programmes
        for j, w in enumerate(p.loadings):
            order = np.argsort(-np.abs(w))
            if n is not None:
                order = order[:n]
            for g in order:
                rows.append((f"P{j + 1}", p.genes[g], float(w[g]), float(p.weights[j, g])))
        return pd.DataFrame(rows, columns=["programme", "gene", "loading", "weight"])


def _align(reference: DonorProgrammes, other: DonorProgrammes):
    if np.array_equal(reference.genes, other.genes):
        a_mat, b_mat = reference.loadings, other.loadings
    else:
        lookup = {g: i for i, g in enumerate(other.genes)}
        ref_idx = [i for i, g in enumerate(reference.genes) if g in lookup]
        oth_idx = [lookup[reference.genes[i]] for i in ref_idx]
        if not ref_idx:
            n = len(reference.loadings)
            return np.arange(n), np.ones(n), np.zeros(n)
        a_sub = reference.loadings[:, ref_idx]
        b_sub = other.loadings[:, oth_idx]
        a_norm = np.linalg.norm(a_sub, axis=1, keepdims=True)
        b_norm = np.linalg.norm(b_sub, axis=1, keepdims=True)
        a_mat = np.where(a_norm > 1e-12, a_sub / np.maximum(a_norm, 1e-12), 0.0)
        b_mat = np.where(b_norm > 1e-12, b_sub / np.maximum(b_norm, 1e-12), 0.0)
    sim, col = match(a_mat, b_mat)
    sign = np.sign(np.einsum("jg,jg->j", a_mat, b_mat[col]))
    sign[sign == 0] = 1
    return col, sign, sim


def _technical_table(mom, programmes, identity_scores, n_top=50, *, species="auto") -> pd.DataFrame:
    fam = technical_genes(programmes.genes, species=species)
    with np.errstate(invalid="ignore", divide="ignore"):
        lib = np.log(mom.library / mom.counts)
    n = mom.counts.astype(float)
    p_bar = (n / n.sum(axis=1, keepdims=True)).mean(axis=0)
    rows = []
    for j, w in enumerate(programmes.loadings):
        top = np.argsort(-np.abs(w))[:n_top]
        mass = float((w[top] ** 2).sum())
        tech = {
            f: (float((w[top][fam[top] == f] ** 2).sum() / mass) if mass > 0 else 0.0)
            for f in TECHNICAL_HUMAN
        }
        rhos, wts = [], []
        for k in range(len(mom.identities)):
            ok = (
                np.isfinite(identity_scores[:, k, j])
                & np.isfinite(lib[:, k])
                & (mom.counts[:, k] >= 2)
            )
            if ok.sum() >= 5:
                r = pd.Series(identity_scores[ok, k, j]).corr(
                    pd.Series(lib[ok, k]), method="spearman"
                )
                if np.isfinite(r):
                    rhos.append(r)
                    wts.append(p_bar[k])
        rho = float(np.average(rhos, weights=wts)) if rhos else float("nan")
        rows.append(
            {
                "programme": f"P{j + 1}",
                **{"top_" + k: v for k, v in tech.items()},
                "depth_spearman": rho,
            }
        )
    out = pd.DataFrame(rows)
    out["technical_flag"] = (out[[c for c in out if c.startswith("top_")]].sum(axis=1) > 0.3) | (
        out.depth_spearman.abs() > 0.5
    )
    return out


def read_gmt(path) -> dict[str, list[str]]:
    """Read a GMT gene-set file into ``{set_name: [gene, ...]}``."""
    sets: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("\t") if p.strip()]
        if len(parts) >= 3:
            sets[parts[0]] = parts[2:]
    if not sets:
        raise ValueError(f"No valid gene sets found in GMT file {path}")
    return sets


def score_gene_sets(
    counts,
    gene_names,
    gene_sets: dict[str, list[str]] | str | Path,
    *,
    size_factors=None,
    normalized: bool = False,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, list[str]]:
    """Score curated gene sets (dict or GMT path) as mean log-expression per cell.

    Set ``normalized=True`` when ``counts`` is already log-normalised (skips library-size
    rescaling and ``log1p``).
    """
    if isinstance(gene_sets, (str, Path)):
        gene_sets = read_gmt(gene_sets)
    gene_names = np.asarray(gene_names).astype(str)
    lookup = {g: i for i, g in enumerate(gene_names)}
    names = []
    col_lists = []
    for name, members in gene_sets.items():
        cols = [lookup[str(g)] for g in members if str(g) in lookup]
        if cols:
            names.append(str(name))
            col_lists.append(np.array(sorted(set(cols)), dtype=int))
    if not names:
        raise ValueError("None of the supplied gene sets matched any genes in the dataset")
    if not normalized and size_factors is None:
        size_factors, _ = library_size_factors(counts, chunk_size=chunk_size)
    n_cells = counts.shape[0]
    out = np.empty((n_cells, len(names)), dtype=np.float64)
    for start in range(0, n_cells, chunk_size):
        end = min(start + chunk_size, n_cells)
        blk = sparse.csr_matrix(counts[start:end])
        h = (
            blk.astype(np.float64, copy=False)
            if normalized
            else _scran_log(blk, size_factors[start:end])
        )
        for j, cols in enumerate(col_lists):
            out[start:end, j] = np.asarray(h[:, cols].mean(axis=1)).ravel()
    return out, names


def _backed_pooled_size_factors(
    x,
    cell_identity: np.ndarray,
    *,
    chunk_size: int = 20_000,
    seed: int = 0,
    ref: np.ndarray | None = None,
    med: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Chunked scran pooled size factors in O(chunk) RAM without materialising backed x[:]."""
    n_cells = int(x.shape[0])
    if ref is None or med is None:
        ref_blocks = (
            (
                np.arange(s, min(s + chunk_size, n_cells)),
                sparse.csr_matrix(x[s : min(s + chunk_size, n_cells)]),
            )
            for s in range(0, n_cells, chunk_size)
        )
        ref_calc, med_calc = count_reference(ref_blocks)
        ref = ref_calc if ref is None else ref
        med = med_calc if med is None else float(med)
    sf = np.empty(n_cells, dtype=np.float64)
    for s in range(0, n_cells, chunk_size):
        e = min(s + chunk_size, n_cells)
        blk = sparse.csr_matrix(x[s:e])
        sf[s:e] = pooled_size_factors(blk, cell_identity[s:e], ref, med, seed=seed)
    return sf, ref, float(med)


def discover_programmes(
    counts,
    gene_names,
    donors,
    identities,
    *,
    strata=None,
    covariates=None,
    subjects=None,
    centre_within_donor: bool = False,
    size_factors: str = "scran",
    n_programmes="auto",
    max_rank=10,
    n_genes=3000,
    exclude=EXCLUDE,
    include=(),
    species: str = "auto",
    scale="within",
    depth=True,
    min_cells=2,
    available_case: bool = False,
    crossfit=True,
    screen_in_folds: bool = False,
    seed=0,
    moments=None,
    sample_cells=20_000,
) -> Discovery:
    """Donor-level programme discovery with scran/library normalisation and cross-fitting."""
    sf_mode = size_factors
    if sf_mode not in ("scran", "library"):
        raise ValueError('size_factors must be "scran" or "library"')
    gene_names = np.asarray(gene_names).astype(str)
    is_backed = not sparse.issparse(counts) and not isinstance(counts, np.ndarray)
    x = counts if is_backed else sparse.csr_matrix(counts)
    cell_identity = np.asarray(identities).astype(str)
    if sf_mode == "library":
        size_factors, med = library_size_factors(x)
        ref = None
    elif is_backed:
        size_factors, ref, med = _backed_pooled_size_factors(x, cell_identity, seed=seed)
    else:
        if moments is None:
            ref, med = count_reference([(np.arange(x.shape[0]), x)])
        else:
            full_ref = moments.reference is not None and len(moments.reference) == x.shape[1]
            ref = moments.reference if full_ref else _full_reference(x)
            tots = np.asarray(x.sum(axis=1)).ravel()
            pos_t = tots[tots > 0]
            med = moments.median_total or (float(np.median(pos_t)) if len(pos_t) > 0 else 1.0)
        size_factors = pooled_size_factors(x, cell_identity, ref, med, seed=seed)
    mom = moments or donor_moments(
        x,
        donors,
        identities,
        gene_names=gene_names,
        reference=ref,
        median_total=med,
        size_factors=size_factors,
        sample_cells=sample_cells,
        seed=seed,
    )
    resolved_species = _detect_species(gene_names) if species == "auto" else species
    tech_warnings: list[str] = []
    if exclude and species != "none":
        all_fam = technical_genes(gene_names, species=resolved_species)
        if not np.isin(all_fam, list(exclude)).any():
            tech_warnings.append(
                f"Technical gene filter (species={resolved_species!r}) matched 0 genes. "
                "If using Ensembl IDs or non-standard symbols, pass species='none' or map symbols."
            )

    screen = gene_screen(mom, strata, min_cells=min_cells, available_case=available_case)
    genes = select_genes(
        screen, n_genes, include=include, exclude=exclude, species=resolved_species
    )
    if len(genes) == 0:
        raise ValueError("No genes passed variance screening and technical filtering")
    opts = {
        "covariates": covariates,
        "scale": scale,
        "min_cells": min_cells,
        "depth": depth,
        "subjects": subjects,
        "centre_within_donor": centre_within_donor,
        "available_case": available_case,
    }
    table = None
    if n_programmes == "auto":
        n_programmes, table = choose_rank(
            mom,
            genes,
            max_rank=max_rank,
            strata=strata,
            seed=seed,
            screen_in_folds=screen_in_folds,
            n_genes=n_genes,
            include=include,
            exclude=exclude,
            species=resolved_species,
            **opts,
        )
    full = discover(mom, int(n_programmes), genes, full_reference=ref, **opts)
    full.diagnostics["normalisation"] = sf_mode
    rep = reproducibility(
        mom,
        full,
        strata=strata,
        seed=seed + 100,
        screen_in_folds=screen_in_folds,
        n_genes=n_genes,
        include=include,
        exclude=exclude,
        species=resolved_species,
        **opts,
    )
    a, b = split_donors(mom, strata, subjects=subjects, seed=seed + 7)
    cell_donor = pd.Index(mom.donors).get_indexer(np.asarray(donors).astype(str))
    scores = np.full((x.shape[0], int(n_programmes)), np.nan)
    full_scores = np.full((x.shape[0], int(n_programmes)), np.nan)
    halves_sim = []
    rows_all = np.flatnonzero(cell_donor >= 0)
    if crossfit:
        fits = []
        for h in (a, b):
            sub_mom = mom.subset(h) if screen_in_folds else mom.subset(h, genes)
            if screen_in_folds:
                sub_screen = gene_screen(
                    sub_mom, None, min_cells=min_cells, available_case=available_case
                )
                fold_genes = select_genes(
                    sub_screen, n_genes, include=include, exclude=exclude, species=resolved_species
                )
            else:
                fold_genes = genes
            fits.append(
                discover(sub_mom, int(n_programmes), fold_genes, full_reference=ref, **opts)
            )
        aligned_fits = []
        for fit, other in ((fits[0], b), (fits[1], a)):
            col, sign, sim = _align(full, fit)
            halves_sim.append(sim)
            aligned_fits.append((fit, col, sign, np.isin(cell_donor, np.flatnonzero(other))))

        if is_backed:
            # Single-pass backed scoring for full + both cross-fit halves (3x fewer HDF5 scans).
            g_lookup = {g: i for i, g in enumerate(gene_names)}
            full_cols = np.array([g_lookup[g] for g in full.genes], dtype=np.int64)
            full_wt = full.weights.T
            full_off = None if full.center is None else (full.center @ full_wt)
            half_specs = []
            for fit, col, sign, row_mask in aligned_fits:
                f_cols = np.array([g_lookup[g] for g in fit.genes], dtype=np.int64)
                f_wt = fit.weights[col].T * sign[None, :]
                f_off = None if fit.center is None else (fit.center @ f_wt)
                half_specs.append((f_cols, f_wt, f_off, row_mask))
            chunk_sz = 8192
            n_obs = int(x.shape[0])
            for start in range(0, n_obs, chunk_sz):
                end = min(start + chunk_sz, n_obs)
                blk = sparse.csr_matrix(x[start:end])
                h_blk = _scran_log(blk, size_factors[start:end])
                valid_blk = cell_donor[start:end] >= 0
                if valid_blk.all():
                    fs = np.asarray(h_blk[:, full_cols] @ full_wt)
                    if full_off is not None:
                        fs -= full_off[None, :]
                    full_scores[start:end] = fs
                elif valid_blk.any():
                    v_pos = np.flatnonzero(valid_blk)
                    fs = np.asarray(h_blk[v_pos][:, full_cols] @ full_wt)
                    if full_off is not None:
                        fs -= full_off[None, :]
                    full_scores[start + v_pos] = fs
                for f_cols, f_wt, f_off, row_mask in half_specs:
                    m_blk = row_mask[start:end]
                    if m_blk.any():
                        m_pos = np.flatnonzero(m_blk)
                        hs = np.asarray(h_blk[m_pos][:, f_cols] @ f_wt)
                        if f_off is not None:
                            hs -= f_off[None, :]
                        scores[start + m_pos] = hs
        else:
            full_scores[rows_all] = full.score(
                x[rows_all], gene_names, size_factors=size_factors[rows_all]
            )
            for fit, col, sign, row_mask in aligned_fits:
                rows = np.flatnonzero(row_mask)
                sf = size_factors[rows]
                scores[rows] = fit.score(x[rows], gene_names, size_factors=sf)[:, col] * sign
    else:
        if is_backed and len(rows_all) == x.shape[0]:
            full_scores[rows_all] = full.score(x, gene_names, size_factors=size_factors)
        else:
            full_scores[rows_all] = full.score(
                x[rows_all], gene_names, size_factors=size_factors[rows_all]
            )
        scores[rows_all] = full_scores[rows_all]

    # Cross-fit vs full-fit cell-score Pearson correlation diagnostic.
    crossfit_corr: list[float | None] = []
    for j in range(int(n_programmes)):
        ok_c = np.isfinite(scores[:, j]) & np.isfinite(full_scores[:, j])
        if ok_c.sum() >= 3 and np.ptp(scores[ok_c, j]) > 0 and np.ptp(full_scores[ok_c, j]) > 0:
            crossfit_corr.append(float(np.corrcoef(scores[ok_c, j], full_scores[ok_c, j])[0, 1]))
        else:
            crossfit_corr.append(None)

    D, K = mom.counts.shape
    cell_k = pd.Index(mom.identities).get_indexer(np.asarray(identities).astype(str))
    ok = (cell_donor >= 0) & (cell_k >= 0) & np.isfinite(scores).all(axis=1)
    sums = np.zeros((D, K, scores.shape[1]))
    np.add.at(sums, (cell_donor[ok], cell_k[ok]), scores[ok])
    cnt = np.zeros((D, K))
    np.add.at(cnt, (cell_donor[ok], cell_k[ok]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dmean = sums / cnt[:, :, None]
    technical = _technical_table(mom, full, dmean, species=resolved_species)
    crossfit_min_cosine = (
        [float(min(s[j] for s in halves_sim)) for j in range(int(n_programmes))]
        if halves_sim
        else []
    )
    crossfit_unreproduced = [
        f"P{j + 1}" for j, c_val in enumerate(crossfit_min_cosine) if c_val < 0.8
    ]
    for j, c_val in enumerate(crossfit_min_cosine):
        if c_val < 0.8:
            tech_warnings.append(
                f"P{j + 1} showed unstable cross-fit half alignment "
                f"(min half_fit_cosine = {c_val:.3f} < 0.8); treat out-of-fold scores as unstable."
            )
    unreproduced = sorted(
        set([f"P{j + 1}" for j in np.flatnonzero(rep < 0.8)] + crossfit_unreproduced),
        key=lambda p: int(p[1:]),
    )
    diagnostics = {
        "normalisation": sf_mode,
        "species": resolved_species,
        "n_donors": int(D),
        "panel_genes": len(genes),
        "rank": int(n_programmes),
        "rank_choice": "auto" if table is not None else "fixed",
        "scale": scale,
        "depth_adjusted": bool(depth),
        "covariates": [] if covariates is None else list(covariates.columns),
        "excluded_families": list(exclude),
        "crossfit": bool(crossfit),
        "screen_in_folds": bool(screen_in_folds),
        "crossfit_score_corr": crossfit_corr,
        "half_fit_cosine": [np.round(s, 3).tolist() for s in halves_sim],
        "crossfit_min_cosine": [round(c, 3) for c in crossfit_min_cosine],
        "crossfit_unreproduced": crossfit_unreproduced,
        "unreproduced": unreproduced,
        "technical_flagged": technical.programme[technical.technical_flag].tolist(),
        "warnings": tech_warnings,
    }
    return Discovery(
        programmes=full,
        scores=scores,
        screen=screen,
        rank_table=table,
        reproducibility=rep,
        halves=(a, b),
        technical=technical,
        diagnostics=diagnostics,
    )
