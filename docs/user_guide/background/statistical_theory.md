# Statistical Theory

This reference collects the exact finite-sample algebraic identities, noise corrections,
Empirical-Bayes posterior expectations, WLS/GLS contrast equations, and polarized co-variation
derivations implemented in `braidlet`.

## 1. Four-way variance decomposition

For $D$ samples, $K$ disjoint identities, and a cell-level programme score $s_i$:

```{math}
:nowrap: true

\begin{align}
  p_{dk} = \frac{n_{dk}}{\sum_\ell n_{d\ell}}, \qquad
  \widehat{m}_{dk} = \frac{1}{n_{dk}} \sum_{i \in (d,k)} s_i, \qquad
  \widehat{Y}_d = p_d^\top \widehat{m}_d.
\end{align}
```

With sample weights $\omega_d \ge 0$ summing to $1$ (equal weights $1/D$, or equal-donor
weights $\omega_s = 1/(U m_u)$ when biological donor $u$ contributes $m_u$ samples in one
stratum):

-   $V_{\text{obs}} = \operatorname{Var}_\omega(p_d^\top m_d)$
-   $C = \operatorname{Var}_\omega((p_d - \bar{p})^\top \bar{m})$ (composition)
-   $A = \operatorname{Var}_\omega(\bar{p}^\top (m_d - \bar{m}))$ (activity)
-   $I = \sum_d \omega_d (m_d - \bar{m})^\top S_p (m_d - \bar{m})$ (independent interaction)
-   $V_\times = C + A + I$ (independent pairing variance)
-   $\Delta = V_{\text{obs}} - V_\times$ (signed donor pairing gap)

## 2. Finite-cell & multinomial fraction noise corrections

Define $K(X) = \sum_d (\omega_d - \omega_d^2) X_d$,
$S_p = \sum_d \omega_d (p_d - \bar{p})(p_d - \bar{p})^\top$, $v_d = \hat{m}_d - \bar{m}$, and
$S_m = \sum_d \omega_d v_d v_d^\top$. With diagonal per-sample-identity mean sampling variance
$T_d = s_d^2 / n_d$, unbiased multinomial fraction covariance
$\Sigma_d = (\operatorname{diag}\hat{p}_d - \hat{p}_d \hat{p}_d^\top) / (n_d - 1)$, and
$\operatorname{Cov}\bar{p} = \sum_d \omega_d^2 \Sigma_d$:

```{math}
:nowrap: true

\begin{align}
  B_{\text{obs}} &= K(p^2 T) + K(\hat{m}^\top \Sigma \hat{m} - \operatorname{tr}(\Sigma T)), \\
  B_C &= \operatorname{tr}\!\left(S_p \sum_d \omega_d^2 T_d\right) + \bar{m}^\top K(\Sigma) \bar{m}
         - \operatorname{tr}\!\left(K(\Sigma)\sum_d \omega_d^2 T_d\right), \\
  B_A &= K(\bar{p}^2 T) + \operatorname{tr}(S_m \operatorname{Cov}\bar{p})
         - \operatorname{tr}((\operatorname{Cov}\bar{p}) K(T)), \\
  B_I &= \operatorname{tr}(S_p K(T)) + \sum_d \omega_d v_d^\top K(\Sigma) v_d
         - \operatorname{tr}(K(\Sigma) K(T)).
\end{align}
```

Under complete-case estimation (`posterior=False`, $\text{sgn} = -1$), all terms subtract their
expected plug-in bias while preserving raw plug-in estimates in `*_raw`. Under Empirical-Bayes
shrinkage (`posterior=True`, $\text{sgn} = +1$), the exact Bayesian posterior expectation
$\mathbb{E}[V(\pi, \mu) \mid \text{data}] = V_{\text{raw}}(\hat{p}_{\text{EB}}, \hat{m}_{\text{EB}}) + B_{\text{post}}$
**adds** the posterior variance terms (with $+\operatorname{tr}(\Sigma T)$ cross-terms),
ensuring unbiasedness under the prior and PSD non-negativity even at heavy shrinkage
($\gamma < 0.5$).

## 3. All-component jackknife & subject-clustered permutation test

{func}`~braidlet.tl.jackknife` computes exact leave-one-donor-out estimates for
`(observed, composition, activity, interaction, delta)` in $O(D K^2 J)$ for equal weights (or
leave-one-subject-out when `subjects` contains repeated visits, refitting within-stratum EB
hyperparameters inside every fold when `eb_shrink=True`), shifting $m \leftarrow m - m_{0,0}$
prior to quadratic products for numerical stability, and uses Student $t_{U-1, 0.975}$ critical
values for all component and share 95% CIs.

{func}`~braidlet.tl.pairing_permutation_test` permutes $(p_d, \Sigma_d)$ against $(m_d, T_d)$
within `batch_key` blocks (or whole subjects stratified by `(batch, visit_count)` under
repeated measures) and tests $|\Delta - \bar{\Delta}_{\text{perm}}|$ against the exact
finite-$U$ expectation $-I/(U - 1)$.

## 4. DerSimonian–Laird WLS, 1-RE Woodbury GLS & wild-cluster bootstrap

- **Leak-free DerSimonian–Laird WLS** ({cite:p}`DerSimonian1986`): Estimates biological
  variance $\hat{\tau}_k^2 = \max(0, \text{MSE}_Z - \bar{v})$ strictly from null-model
  residuals $Z$ (excluding the exposure, and using within-subject residuals under LMM) so
  precision weights $w_{dk} = 1 / (\hat{\tau}_k^2 + v_{dk})$ never peek at exposure and remain
  invariant across resamples.
- **Repeated measures / longitudinal (`(1|donor)` GLS + Satterthwaite df)**
  ({cite:p}`Swamy1972`): Fits $y = X\beta + b_u + \varepsilon$ via weighted Swamy–Arora
  variance components $(\hat{\sigma}_e^2, \hat{\sigma}_b^2)$ and orthogonal Woodbury precision
  $A = A_w + A_b$ with symmetric diagonal equilibration, computing closed-form Satterthwaite
  effective degrees of freedom
  $\nu_{\text{eff}} = (v_w + v_b)^2 / (v_w^2/\nu_w + v_b^2/\nu_b)$ from
  $v_w = c^\top A_w c$, $v_b = c^\top A_b c$ ($c = A^{-1} e_1$).
- **Single-GEMM Rademacher / Webb-6 wild-cluster bootstrap** ({cite:p}`Webb2023`): Multiplies
  null residuals by one independent subject weight $\xi_u$ (Rademacher $\{-1, +1\}$ for
  $U \ge 12$, Webb 6-point for $U < 12$) and applies the exact linear GLS operator in a single
  batched matrix product:
  - `total` tested under the joint null ($H_{0,p} \cap H_{0,m}$);
  - `composition` and `indirect_ref` tested under the marginal null $H_{0,p}$ paired with
    full-model activity draws;
  - `activity` and `direct_ref` tested under the marginal null $H_{0,m}$ paired with full-model
    composition draws;
  - `interaction_shift` tested under centred full-model draws.

### Zero-fill-free Kitagawa–Oaxaca & Shapley splits

Over estimable identities $\mathcal{E}_j$ with non-negatively clipped, renormalised proportions
$q_{gk}$ ({cite:p}`Kitagawa1955,Oaxaca1973`):

```{math}
:nowrap: true

\begin{align}
  \text{total}_j &= \sum_{k \in \mathcal{E}_j} (q_{1k} m_{1kj} - q_{0k} m_{0kj}), \\
  \text{composition}_j &= \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k}) \frac{m_{1kj} + m_{0kj}}{2}, \qquad
  \text{activity}_j = \sum_{k \in \mathcal{E}_j} (m_{1kj} - m_{0kj}) \frac{q_{1k} + q_{0k}}{2}, \\
  \text{direct\_ref}_j &= \sum_{k \in \mathcal{E}_j} q_{0k}(m_{1kj} - m_{0kj}), \qquad
  \text{indirect\_ref}_j = \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k}) m_{0kj}, \\
  \text{interaction\_shift}_j &= \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k})(m_{1kj} - m_{0kj}), \\
  \text{bulk\_shift}_j &= \text{total}_j + \text{pairing\_cov\_shift}_j.
\end{align}
```

For continuous exposures $z$, the exact quotient/product-rule derivative at $\bar{z}$ with
$\beta_{q,k} = (\beta_{p,k} - q_k \sum_{\ell \in \mathcal{E}_j} \beta_{p,\ell}) / s_0$ gives
$\partial \bar{Y}_j / \partial z = \sum_{k \in \mathcal{E}_j} (\beta_{q,k} \bar{m}_{kj} + q_k \beta_{m,kj})$
identically without zero-filling.

## 5. Within-stratum Empirical-Bayes shrinkage (`eb_shrink=True`)

Within stratum $s$, Dirichlet–Multinomial posterior proportions
$\hat{\pi}_{dk} = (n_{dk} + \hat{\alpha}_{sk}) / (N_d + \sum_\ell \hat{\alpha}_{s\ell})$ and
vectorized Gaussian–Gaussian EB BLUP means
$\hat{m}^{\text{EB}}_{dkj} = \hat{\mu}_{skj} + \gamma_{dkj}(m_{dkj} - \hat{\mu}_{skj})$ with
exact posterior variance $\hat{v}^{\text{post}}_{dkj} = (1 - \gamma_{dkj})\hat{\tau}_{skj}^2$
($\hat{v}^{\text{post}} = \hat{\tau}^2$ when $n_{dk} = 0$, $\gamma v_{\text{within}}$ when
$n_{dk} \ge 1$) pair with `posterior=True` in `decompose()` to retain 100% of donors with zero
cross-stratum leakage.

## 6. Polarized bilinear co-variation (`bl.coexpression`)

Polarising the exact finite-sample variance identity to any feature pair $(g, h)$ (after
optional donor-level linear + quadratic within-identity log-library depth residualization on
raw counts) via $\operatorname{Cov}(X, Z) = \tfrac{1}{4}(\operatorname{Var}(X + Z) - \operatorname{Var}(X - Z))$
yields:

```{math}
:nowrap: true

\begin{align}
  \operatorname{Cov}_{\text{obs}}(Y_g, Y_h)
  &= C_{gh} + \underbrace{\sum_k A^{\text{intra}}_{k,gh}}_{A^{\text{intra}}_{gh}}
            + \underbrace{\sum_{k<\ell} A^{\text{inter}}_{(k,\ell),gh}}_{A^{\text{inter}}_{gh}}
            + I_{gh} + \Delta_{gh}, \\
  r_{\text{obs}}(g, h) &= r_C + r_A + r_I + r_\Delta.
\end{align}
```

Correlation scaling enforces a $\ge 5\%$ SNR floor and symmetric PSD bound ($|r_{\text{obs}}| \le 1$)
while preserving exact additivity. Under `batch_mode="pool"`, both covariance components and
exact additive per-identity / cross-lineage attribution matrices are pooled across all valid
batches, and leave-one-subject-out jackknife SEs (treating 2-subject batches as single
leave-batch-out units) refit both quadratic log-depth residualization and EB hyperparameters
inside every fold on sufficient moments. Comparing strata yields exact Welch (unpaired) or
paired/partially-paired subject-clustered jackknife tests on
$\Delta r_{\text{obs}} = \Delta r_C + \Delta r_A + \Delta r_I + \Delta r_\Delta$ with BH FDR
({cite:p}`Benjamini1995`).
