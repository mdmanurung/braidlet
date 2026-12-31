# Statistical Theory

This reference collects the exact finite-sample algebraic identities, noise corrections,
Empirical-Bayes posterior expectations, WLS/GLS contrast equations, bottom-up telescoping, and
chunked annotation audit definitions implemented in `braidlet`.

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

{meth}`~braidlet.Braidlet.variance` computes exact leave-one-donor-out (or delete-$d$ for $U > 100$)
estimates for `(observed, composition, activity, interaction, delta)` refitting within-stratum
TLN and Tree-BP posteriors inside every fold, shifting $m \leftarrow m - m_{0,0}$ prior to
quadratic products for numerical stability, and uses Student $t_{U-1, 0.975}$ critical values
for all component and share 95% CIs.

The built-in batch/subject-blocked permutation test inside {meth}`~braidlet.Braidlet.variance`
permutes $(\hat\pi_s, \hat V_{\pi,s})$ against $(\hat\mu_s, \hat V_{\mu,s})$ within
`batch_key` blocks (or whole subjects stratified by `(batch, visit_count)` under repeated
measures) and tests $|\Delta - \bar{\Delta}_{\text{perm}}|$ against the exact finite-$U$
expectation $-I/(U - 1)$ (returning `NaN` when zero exchangeable blocks exist).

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

## 5. Exact bottom-up branch telescoping (`m.telescoping()`)

For any interior parent node $P$ resolved to frontier children $c \in \text{ch}(P)$ with
conditional proportions $p_{c \mid P, g} = q_{g, c} / q_{g, P}$ ($\sum_c p_{c \mid P, g} = 1$)
and child means $m_{g, c}$, the parent's conditional mean is
$\mu_{g, P} = \sum_{c \in \text{ch}(P)} p_{c \mid P, g} m_{g, c}$. Under a binary contrast
($g \in \{0, 1\}$), exact midpoint telescoping decomposes the parent shift identically:

```{math}
:nowrap: true

\begin{align}
  \Delta \mu_P
  &= \mu_{1, P} - \mu_{0, P}
   = \underbrace{\sum_{c \in \text{ch}(P)} \bar{p}_{c \mid P} (m_{1, c} - m_{0, c})}_{\Delta \mu_P^{\text{intrinsic}}\;\text{(child activation)}}
   + \underbrace{\sum_{c \in \text{ch}(P)} (p_{c \mid P, 1} - p_{c \mid P, 0}) \bar{m}_c}_{\Delta \mu_P^{\text{turnover}}\;\text{(sub-lineage turnover)}},
\end{align}
```

where $\bar{p}_{c \mid P} = \tfrac{1}{2}(p_{c \mid P, 0} + p_{c \mid P, 1})$ and
$\bar{m}_c = \tfrac{1}{2}(m_{0, c} + m_{1, c})$. For continuous exposures $x$, differentiating
$\mu_P(x) = \sum_c p_{c \mid P}(x) m_c(x)$ yields the exact scale-invariant quotient rule:

```{math}
:nowrap: true

\begin{align}
  \frac{\partial \mu_P}{\partial x}
  &= \sum_{c \in \text{ch}(P)} p_{c \mid P} \frac{\partial m_c}{\partial x}
   + \sum_{c \in \text{ch}(P)} \frac{\partial p_{c \mid P}}{\partial x} m_c,
  \qquad
  \frac{\partial p_{c \mid P}}{\partial x}
   = \frac{1}{q_P}\left(\frac{\partial q_c}{\partial x} - p_{c \mid P}\frac{\partial q_P}{\partial x}\right).
\end{align}
```

Recursing bottom-up from the adaptive frontier $\mathcal{F}$ ensures exact cascading closure
($< 10^{-15}$) across arbitrary 3+ tier ontologies, while comparing the telescoped shift against
the direct parent-level GLS fit isolates `parent_pairing_gap`.

## 6. Non-destructive 4-mode chunked annotation audit (`m.annotation_audit()`)

Hard discrete partitions can blur continuous differentiation trajectories or low-confidence
boundaries between sibling subtypes. Without perturbing the hard-tree Tree-BHDM point estimates,
`braidlet` streams cell-level uncertainty inputs in `16k`-row chunks (`0.2 MiB` RSS delta at
`1.25M` cells) across four modes:

1. **Mode A (`probs_obsm`)**: Soft leaf posteriors $P_{i\ell}$ compute exact Shannon entropy,
   soft-vs-hard mass distortion, and donor-level soft vs hard contrast ratios.
2. **Mode B (`conf_obs`)**: Scalar per-cell mapping confidence summarizes low-confidence mass
   per leaf and parent branch.
3. **Mode C (`tier_probs_obsm`)**: Multi-tier soft posteriors check marginal coherence
   $\|P^{(t)} - A_{t \leftarrow t+1} P^{(t+1)}\|_1$ across consecutive present ontology tiers.
4. **Mode D (`connectivities_obsp`)**: Zero-diagonal kNN graph weights quantify cross-sibling
   boundary edge rates (`sibling_boundary_rate`) and exposure-differential bleed, attaching
   non-destructive `telescoping_qc_status` flags via `annotate_telescoping_qc()`.
