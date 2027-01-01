# Statistical Theory

`braidlet` implements exact finite-sample variance decompositions, sampling-noise corrections,
empirical Bayes posterior expectations, weighted and generalized least-squares (WLS/GLS)
contrasts, bottom-up hierarchical lineage decomposition (`m.telescoping()`), and chunked
annotation audits. This page summarizes the mathematical identities and estimators underlying
each step.

## 1. Four-way variance decomposition

For $D$ samples, $K$ disjoint cell types, and a cell-level program score $s_i$, sample $d$ has
observed cell-type proportions $p_{dk}$, per-cell-type mean scores $\widehat{m}_{dk}$, and
sample-average (pseudobulk) score $\widehat{Y}_d$:

```{math}
:nowrap: true

\begin{align}
  p_{dk} = \frac{n_{dk}}{\sum_\ell n_{d\ell}}, \qquad
  \widehat{m}_{dk} = \frac{1}{n_{dk}} \sum_{i \in (d,k)} s_i, \qquad
  \widehat{Y}_d = p_d^\top \widehat{m}_d.
\end{align}
```

Using sample weights $\omega_d \ge 0$ summing to $1$ (equal sample weights $1/D$, or
equal-donor weights $\omega_s = 1/(U m_u)$ when biological donor $u$ contributes $m_u$ samples
to one stratum among $U$ donors), inter-sample variance decomposes into four components:

-   $V_{\text{obs}} = \operatorname{Var}_\omega(p_d^\top m_d)$ (total observed variance)
-   $C = \operatorname{Var}_\omega((p_d - \bar{p})^\top \bar{m})$ (cell-type composition)
-   $A = \operatorname{Var}_\omega(\bar{p}^\top (m_d - \bar{m}))$ (cell-intrinsic expression)
-   $I = \sum_d \omega_d (m_d - \bar{m})^\top S_p (m_d - \bar{m})$ (independent composition–expression interaction)
-   $V_\times = C + A + I$ (variance expected under independent abundance and expression)
-   $\Delta = V_{\text{obs}} - V_\times$ (signed donor-level abundance–expression coupling)

## 2. Finite-cell & multinomial fraction noise corrections

Plug-in cell-type proportions and means carry finite-cell sampling noise that inflates raw
variance estimates. Define $K(X) = \sum_d (\omega_d - \omega_d^2) X_d$,
$S_p = \sum_d \omega_d (p_d - \bar{p})(p_d - \bar{p})^\top$, $v_d = \hat{m}_d - \bar{m}$, and
$S_m = \sum_d \omega_d v_d v_d^\top$. Given the diagonal sampling-variance matrix of cell-type
means within sample $d$, $T_d = s_d^2 / n_d$, the unbiased multinomial proportion covariance
$\Sigma_d = (\operatorname{diag}\hat{p}_d - \hat{p}_d \hat{p}_d^\top) / (n_d - 1)$, and
$\operatorname{Cov}\bar{p} = \sum_d \omega_d^2 \Sigma_d$, the expected noise contributions are:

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

Under complete-case estimation (`posterior=False`, $\text{sgn} = -1$), `braidlet` subtracts
these expected plug-in bias terms while retaining raw plug-in estimates in `*_raw`. Under
empirical Bayes shrinkage (`posterior=True`, $\text{sgn} = +1$), the exact Bayesian posterior
expectation
$\mathbb{E}[V(\pi, \mu) \mid \text{data}] = V_{\text{raw}}(\hat{p}_{\text{EB}}, \hat{m}_{\text{EB}}) + B_{\text{post}}$
**adds** the posterior variance terms (using $+\operatorname{tr}(\Sigma T)$ cross-terms),
preserving unbiasedness under the prior and positive semidefinite non-negativity even under
strong shrinkage ($\gamma < 0.5$).

## 3. All-component jackknife & subject-clustered permutation test

{meth}`~braidlet.Braidlet.variance` computes exact leave-one-donor-out (or delete-$d$ for
$U > 100$) jackknife estimates for the output components
`(observed, composition, activity, interaction, delta)`. Inside every fold, it refits within-stratum tree-structured
logistic-normal (TLN) and three-level Gaussian expression mixed model (Tree-BP) posteriors,
shifts $m \leftarrow m - m_{0,0}$ before forming quadratic products for numerical stability,
and uses Student's $t_{U-1, 0.975}$ critical values to construct 95% confidence intervals (CIs)
for all components and variance shares.

To test donor-level abundance–expression coupling ($\Delta$), the built-in batch- and
subject-blocked permutation test inside {meth}`~braidlet.Braidlet.variance` permutes
composition posteriors $(\hat\pi_s, \hat V_{\pi,s})$ against expression posteriors
$(\hat\mu_s, \hat V_{\mu,s})$ within `batch_key` blocks (or permutes whole subjects stratified
by `(batch, visit_count)` in repeated-measures designs). It evaluates
$|\Delta - \bar{\Delta}_{\text{perm}}|$ against the exact finite-$U$ expectation $-I/(U - 1)$
and returns `NaN` when zero exchangeable blocks exist.

## 4. DerSimonian–Laird WLS, 1-RE Woodbury GLS & wild-cluster bootstrap

- **Leak-free DerSimonian–Laird WLS** ({cite:p}`DerSimonian1986`): Estimates biological
  variance $\hat{\tau}_k^2 = \max(0, \text{MSE}_Z - \bar{v})$ strictly from null-model
  residuals $Z$ (excluding the exposure, and using within-subject residuals in linear mixed
  models). Precision weights $w_{dk} = 1 / (\hat{\tau}_k^2 + v_{dk})$ therefore do not use
  exposure information and remain invariant across resamples.
- **Repeated measures / longitudinal (`(1|donor)` GLS + Satterthwaite degrees of freedom)**
  ({cite:p}`Swamy1972`): Fits $y = X\beta + b_u + \varepsilon$ via weighted Swamy–Arora
  variance components $(\hat{\sigma}_e^2, \hat{\sigma}_b^2)$ and an orthogonal Woodbury
  precision matrix $A = A_w + A_b$ stabilized by symmetric diagonal equilibration, yielding
  closed-form Satterthwaite effective degrees of freedom
  $\nu_{\text{eff}} = (v_w + v_b)^2 / (v_w^2/\nu_w + v_b^2/\nu_b)$ from
  $v_w = c^\top A_w c$ and $v_b = c^\top A_b c$ ($c = A^{-1} e_1$).
- **Batched Rademacher / Webb-6 wild-cluster bootstrap** ({cite:p}`Webb2023`): Multiplies
  null residuals by one independent subject weight $\xi_u$ (Rademacher $\{-1, +1\}$ for
  $U \ge 12$, Webb 6-point for $U < 12$) and applies the exact linear GLS operator in a single
  batched matrix product:
  - `total` is tested under the joint null ($H_{0,p} \cap H_{0,m}$);
  - `composition` and `indirect_ref` are tested under the marginal composition null $H_{0,p}$
    paired with full-model cell-intrinsic expression draws;
  - `activity` and `direct_ref` are tested under the marginal expression null $H_{0,m}$ paired
    with full-model composition draws;
  - `interaction_shift` is tested under centered full-model draws.

### Zero-fill-free Kitagawa–Oaxaca & Shapley splits

Over estimable cell types $\mathcal{E}_j$ with non-negatively clipped, renormalized proportions
$q_{gk}$ ({cite:p}`Kitagawa1955,Oaxaca1973`), contrast shifts decompose into cell-type
composition (`composition`), cell-intrinsic expression (`activity`), reference-weighted direct
and indirect components, interaction, and donor-level abundance–expression coupling
(`pairing_cov_shift`):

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

For continuous exposures $z$, applying the exact quotient and product rules at $\bar{z}$ with
$\beta_{q,k} = (\beta_{p,k} - q_k \sum_{\ell \in \mathcal{E}_j} \beta_{p,\ell}) / s_0$ gives
$\partial \bar{Y}_j / \partial z = \sum_{k \in \mathcal{E}_j} (\beta_{q,k} \bar{m}_{kj} + q_k \beta_{m,kj})$
identically without zero-filling absent cell types.

## 5. Exact bottom-up hierarchical lineage decomposition (`m.telescoping()`)

For any interior parent lineage $P$ resolved to child subtypes $c \in \text{ch}(P)$ on the
adaptive frontier with conditional proportions $p_{c \mid P, g} = q_{g, c} / q_{g, P}$
($\sum_c p_{c \mid P, g} = 1$) and child means $m_{g, c}$, the parent's conditional mean is
$\mu_{g, P} = \sum_{c \in \text{ch}(P)} p_{c \mid P, g} m_{g, c}$. Under a binary contrast
($g \in \{0, 1\}$), exact midpoint decomposition partitions the parent-level shift identically
into within-subtype expression change ($\Delta \mu_P^{\text{intrinsic}}$) and fine-subtype
compositional shift ($\Delta \mu_P^{\text{comp}}$):

```{math}
:nowrap: true

\begin{align}
  \Delta \mu_P
  &= \mu_{1, P} - \mu_{0, P}
   = \underbrace{\sum_{c \in \text{ch}(P)} \bar{p}_{c \mid P} (m_{1, c} - m_{0, c})}_{\Delta \mu_P^{\text{intrinsic}}\;\text{(within-subtype expression change)}}
   + \underbrace{\sum_{c \in \text{ch}(P)} (p_{c \mid P, 1} - p_{c \mid P, 0}) \bar{m}_c}_{\Delta \mu_P^{\text{comp}}\;\text{(fine-subtype compositional shift)}},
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

Recursing bottom-up from the adaptive frontier $\mathcal{F}$ guarantees exact cascading closure
($< 10^{-15}$) across ontologies with three or more tiers. Comparing the bottom-up decomposed
shift against a direct parent-level GLS fit isolates donor-level abundance–expression coupling
within the parent lineage (`parent_pairing_gap`).

## 6. Non-destructive 4-mode chunked annotation audit (`m.annotation_audit()`)

Hard discrete partitions can blur continuous differentiation trajectories or low-confidence
boundaries between sibling subtypes. Without altering the hard-label cell-level hierarchical
mixed model point estimates, `braidlet` streams cell-level uncertainty inputs in `16k`-row
chunks (`0.2 MiB` RSS increase at `1.25M` cells) across four modes:

1. **Mode A (`probs_obsm`)**: Uses soft leaf assignment probabilities $P_{i\ell}$ to compute
   exact Shannon entropy, soft-versus-hard mass distortion, and donor-level soft-versus-hard
   contrast ratios.
2. **Mode B (`conf_obs`)**: Uses scalar per-cell mapping confidence scores to summarize
   low-confidence cell mass for each leaf subtype and parent branch.
3. **Mode C (`tier_probs_obsm`)**: Uses multi-tier soft assignment probabilities to evaluate
   marginal coherence $\|P^{(t)} - A_{t \leftarrow t+1} P^{(t+1)}\|_1$ across consecutive
   observed ontology tiers.
4. **Mode D (`connectivities_obsp`)**: Uses zero-diagonal $k$-nearest-neighbor (kNN) graph
   weights to quantify cross-sibling boundary edge rates (`sibling_boundary_rate`) and
   exposure-associated boundary bleed, attaching non-destructive `telescoping_qc_status` flags
   via `annotate_telescoping_qc()`.
