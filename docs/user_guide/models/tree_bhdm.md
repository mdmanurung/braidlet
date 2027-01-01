# Cell-Level Hierarchical Mixed Model

`braidlet` v1.0 fits a single cell-level hierarchical mixed model directly to raw single-cell
cohorts across flat or multi-tier cell-type hierarchies, avoiding upstream pseudobulking. From
one streaming pass over cell-level counts and expression scores, it jointly models cell-type
composition and cell-intrinsic expression across donors, batches, and ontology tiers, producing
exact, tier-invariant variance decompositions.

:::{figure} figures/tree_bhdm_model.png
:align: center
:alt: Annotated graphical model of the cell-level hierarchical mixed model
:class: img-fluid

Graphical model of the `braidlet` v1.0 cell-level hierarchical mixed model: node-wise
tree-structured logistic-normal composition model (left), three-level Gaussian expression mixed
model (global, branch, and leaf effects) with exogenous cell-level sampling variance (right),
and exact posterior variance conservation across ontology tiers (bottom).
:::

## Level 1: Single-pass streaming and exogenous cell-level variance

Calling `bl.fit(adata_or_path, donor_key, identity_key, ...)` reads an in-memory `AnnData`
object or a `backed="r"` HDF5 file in a single chunked pass. Using Chan's online merge
algorithm, it compresses raw cells into immutable leaf-level sufficient statistics
`(counts, sums, sse, sum_inv_lib)` and immediately releases the `adata` handle from memory.

- **Multi-tier `CellTypeTree`**: Accepts 1–5+ annotation tiers via `identity_key=[L1, L2, ...]`
  or a parent map `identity_tree={child: parent}`. The tree builder accommodates
  early-terminating leaves, trailing `NaN`/`"None"` entries (`Parent::unspecified`),
  self-parent mappings (`"NK": "NK"`), redundant unary nodes sharing the same label, and
  directed acyclic graph label collisions (`on_collision="error"|"disambiguate"`).
- **Exact parallel-axis aggregation**: Propagates leaf sufficient statistics upward to every
  internal ancestor node in $<1\text{ ms}$.
- **Exogenous cell-level sampling variance**: Estimates the sampling variance of each
  donor–cell-type mean as
  $v_{sc,r} = (\hat a_{cr}\overline{\ell^{-1}}_{sc} + \hat b_{cr}) / n_{sc}$ via
  $(n-1)$-weighted non-negative least squares, inheriting pooled ancestor variance when a leaf
  contains only single-cell observations ($n_{sc}=1$). Modeling sampling variance from inverse
  library size rather than raw per-donor squared errors prevents cell-level mean–variance
  confounding and retains single-cell donor–subtype observations cleanly
  ($n_{sc}=0 \iff v^{-1}=0$).

## Level 2A: Node-wise tree-structured logistic-normal composition model

To model cell-type composition across the ontology, the multinomial cell-count likelihood
factors exactly across internal parent nodes $P$ with $b_P \ge 2$ children:

$$\operatorname{Mult}(n_s; N_s, \pi_s) = \prod_{P \in \mathcal{T}} \operatorname{Mult}(n_{s,\mathcal{C}(P)}; n_{s,P}, w_{s,\cdot|P}).$$

At each internal node $P$, conditional child proportions are parameterized on a
permutation-invariant orthonormal Helmert isometric log-ratio basis
$Q_P \in \mathbb{R}^{b_P \times (b_P - 1)}$:

$$w_{s,\cdot|P} = \operatorname{softmax}(Q_P \theta_{s,P}), \qquad \theta_{s,P} = B_P^\top x_s + g_{g(s),P} + \epsilon_{s,P}, \qquad \epsilon_{s,P} \sim \mathcal{N}(0, \Sigma_{\theta,P}).$$

Each node is fitted with vectorized damped-Newton Laplace expectation-maximization using
$O(m d^3)$ block-Woodbury solves for longitudinal `(1|donor)` random effects, restricted
maximum likelihood `(1|batch)` random effects, and standardized ridge penalties on continuous
covariates. Order-3 eigenspace cubature then propagates node-level posteriors bottom-up to
exact leaf-level simplex posterior means and covariances $(\hat\pi_s, \hat V_{\pi,s})$
satisfying $\sum_c \pi_{sc} \equiv 1$.

## Level 2B: Three-level Gaussian expression mixed model

Within each analysis stratum (with no information shared across strata), observed leaf-level
mean expression scores follow a three-level Gaussian mixed model spanning global, branch, and
leaf random effects:

$$\bar y_{sc,r} \mid \mu_{sc,r} \sim \mathcal{N}(\mu_{sc,r}, v_{sc,r}), \qquad \mu_{sc,r} = \mu_{0,c,r} + \underbrace{\gamma_{c,r}\,\xi_{s,r}}_{\text{Global}} + \underbrace{\sum_{a \in \text{anc}(c)} \eta_{s,a,r}}_{\text{Branch }\mathcal{N}(0,\omega_a^2)} + \underbrace{\delta_{sc,r}}_{\text{Leaf }\mathcal{N}(0,\tau_c^2)},$$

where repeated visits `(1|donor)` or multi-pool batches `(1|batch)` share an exchangeable
within-group correlation structure $R_g(\rho) = (1-\rho)I_m + \rho\mathbf{1}\mathbf{1}^\top$.
Posterior inference uses exact $O(L)$ scalar or $O(M m^3)$ matrix tree belief propagation
coupled with Woodbury expectation-maximization under three identifiability safeguards:

- **Boundary variance safeguard**: A Chung inverse-gamma prior barrier keeps leaf biological
  variances strictly positive ($\tau_c^2 > 0$), preventing boundary variance collapse.
- **Co-observation safeguard**: Branch variance is fixed at zero ($\omega_a^2 = 0$) unless
  $\ge 2$ child cell types are co-observed in $\ge 3$ donors.
- **Global-factor safeguard**: The donor-wide global loading $\gamma$ is retained only when
  supported by both the Bayesian information criterion and broad lineage coverage
  ($N_{\text{eff}}^{\text{top}} \ge 2.2$ across $\ge 3$ top-level lineages).

## Multi-tier variance conservation and batch adjustment

Calling `m.variance(tier="all", batch_mode="adjust")` computes the exact full $L \times L$
Bayesian posterior expectation of the four-way variance decomposition
$V_{\text{obs}} = C + A + I + \Delta$, partitioning observed donor variance into cell-type
composition ($C$), cell-intrinsic expression ($A$), independent composition–expression
interaction ($I$), and donor-level abundance–expression coupling ($\Delta$). Aggregating this
posterior expectation bottom-up to every complete partition of the hierarchy (antichain tier)
conserves $V_{\text{obs}}$ identically (numerical tolerance $< 10^{-12}$) and yields exact
four-term variance transfers across tiers ($\Delta C + \Delta A + \Delta I + \Delta\Delta = 0$).

Under `batch_mode="adjust"`, `braidlet` applies posterior random-effects batch adjustment by
subtracting the posterior batch effects while retaining the conditional posterior covariance
via the Law of Total Variance. Retaining this conditional covariance prevents artificial
variance deflation in small batches ($m_b = 2\text{--}4$).
