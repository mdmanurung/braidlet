# Tree-Structured Bilinear Hierarchical Mixed Model (Tree-BHDM)

`braidlet` v1.0 models raw cell-level single-cell cohorts directly across flat or multi-tier
cell-type hierarchies without upstream pseudobulking.

:::{figure} figures/tree_bhdm_model.png
:align: center
:alt: Annotated plate diagram of the Tree-Structured Bilinear Hierarchical Mixed Model
:class: img-fluid

Graphical model of `braidlet` v1.0 Tree-BHDM: node-wise Tree-Logistic-Normal (TLN) composition
(left), Global + Branch + Leaf Tree-BP activity with exogenous Level-1 variance (right), and
exact bilinear posterior variance conservation across ontology tiers (bottom).
:::

## Level 1: Extract-and-detach streaming & exogenous noise

`bl.fit(adata_or_path, donor_key, identity_key, ...)` streams raw `AnnData` or `backed="r"`
HDF5 chunks once via Chan's online merge into immutable leaf sufficient statistics
`(counts, sums, sse, sum_inv_lib)` and immediately detaches `adata`.

- **Multi-tier `CellTypeTree`**: Supports 1–5+ tiers from `identity_key=[L1, L2, ...]` or
  `identity_tree={child: parent}`. Handles early-terminating leaves, trailing `NaN`/`"None"`
  values (`Parent::unspecified`), self-parent mappings (`"NK": "NK"`), same-label unary
  contraction, and DAG collisions (`on_collision="error"|"disambiguate"`).
- **Exact parallel-axis roll-up**: Propagates leaf statistics up to every internal ancestor in
  $<1\text{ ms}$.
- **Exogenous Level-1 variance**: Fits $v_{sc,r} = (\hat a_{cr}\overline{\ell^{-1}}_{sc} + \hat b_{cr}) / n_{sc}$
  via $(n-1)$-weighted NNLS (with ancestor pooled-variance inheritance when a leaf has only
  $n_{sc}=1$ singletons). This removes donor-`SSE` endogeneity and retains singletons cleanly
  ($n_{sc}=0 \iff v^{-1}=0$).

## Level 2A: Node-wise Tree-Logistic-Normal (TLN)

The multinomial count likelihood factors identically across internal nodes $P$ with $b_P \ge 2$
children:

$$\operatorname{Mult}(n_s; N_s, \pi_s) = \prod_{P \in \mathcal{T}} \operatorname{Mult}(n_{s,\mathcal{C}(P)}; n_{s,P}, w_{s,\cdot|P}).$$

At each node $P$, conditional splits are parameterized on a permutation-invariant orthonormal
Helmert ILR basis $Q_P \in \mathbb{R}^{b_P \times (b_P - 1)}$:

$$w_{s,\cdot|P} = \operatorname{softmax}(Q_P \theta_{s,P}), \qquad \theta_{s,P} = B_P^\top x_s + g_{g(s),P} + \epsilon_{s,P}, \qquad \epsilon_{s,P} \sim \mathcal{N}(0, \Sigma_{\theta,P}).$$

Node fits use vectorized damped-Newton Laplace-EM with $O(m d^3)$ block-Woodbury solves for
longitudinal `(1|donor)` and REML `(1|batch)`, standardized continuous ridge penalties, and
order-3 eigenspace cubature mapped bottom-up to exact leaf simplex posteriors
$(\hat\pi_s, \hat V_{\pi,s})$ with $\sum_c \pi_{sc} \equiv 1$.

## Level 2B: Global + Branch + Leaf Tree-BP activity

Within each stratum (zero cross-stratum leakage), observed leaf means follow:

$$\bar y_{sc,r} \mid \mu_{sc,r} \sim \mathcal{N}(\mu_{sc,r}, v_{sc,r}), \qquad \mu_{sc,r} = \mu_{0,c,r} + \underbrace{\gamma_{c,r}\,\xi_{s,r}}_{\text{Global}} + \underbrace{\sum_{a \in \text{anc}(c)} \eta_{s,a,r}}_{\text{Branch }\mathcal{N}(0,\omega_a^2)} + \underbrace{\delta_{sc,r}}_{\text{Leaf }\mathcal{N}(0,\tau_c^2)},$$

with exchangeable group correlation $R_g(\rho) = (1-\rho)I_m + \rho\mathbf{1}\mathbf{1}^\top$
for repeated visits `(1|donor)` or multi-pool `(1|batch)`. Solved in exact $O(L)$ scalar or
$O(M m^3)$ matrix Tree Belief Propagation + Woodbury EM with three identifiability guards:
Chung Inv-Gamma barrier ($\tau_c^2 > 0$), co-observation guard ($\omega_a^2 = 0$ unless $\ge 2$
children co-observed in $\ge 3$ donors), and BIC + active-lineage gate ($N_{\text{eff}}^{\text{top}} \ge 2.2$
across $\ge 3$ top lineages) on $\gamma$.

## Multi-tier variance conservation & batch adjustment

`m.variance(tier="all", batch_mode="adjust")` computes the exact full $L \times L$ Bayesian
posterior expectation of $V_{\text{obs}} = C + A + I + \Delta$, aggregates bottom-up to every
antichain tier while conserving $V_{\text{obs}}$ identically ($< 10^{-12}$), and reports exact
4-term tier transfers ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$). Under
`batch_mode="adjust"`, posterior batch BLUPs are subtracted while retaining Law-of-Total-Variance
conditional covariance so small batches ($m_b = 2\text{--}4$) suffer zero variance deflation.
