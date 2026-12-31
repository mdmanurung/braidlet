# Theory (`braidlet 0.9.0`)

## 1. Variance Decomposition

For $D$ samples, $K$ disjoint identities, and a programme score $s_i$:

$$p_{dk} = \frac{n_{dk}}{\sum_\ell n_{d\ell}}, \qquad \widehat{m}_{dk} = \frac{1}{n_{dk}} \sum_{i \in (d,k)} s_i, \qquad \widehat{Y}_d = p_d^\top \widehat{m}_d.$$

With sample weights $\omega_d \ge 0$ summing to 1 (equal weights $1/D$, or equal-donor weights $\omega_s = 1/(U m_u)$ when a donor $u$ contributes $m_u$ samples inside one stratum):

- $V_{\text{obs}} = \operatorname{Var}_\omega(p_d^\top m_d)$
- $C = \operatorname{Var}_\omega((p_d - \bar{p})^\top \bar{m})$ (composition)
- $A = \operatorname{Var}_\omega(\bar{p}^\top (m_d - \bar{m}))$ (activity)
- $I = \sum_d \omega_d (m_d - \bar{m})^\top S_p (m_d - \bar{m})$ (interaction)
- $V_\times = C + A + I$ (independent pairing variance)
- $\Delta = V_{\text{obs}} - V_\times$ (signed pairing gap)

## 2. Finite-Cell & Multinomial Fraction Noise Corrections

Define $K(X) = \sum_d (\omega_d - \omega_d^2) X_d$, $S_p = \sum_d \omega_d (p_d - \bar{p})(p_d - \bar{p})^\top$, $v_d = \hat{m}_d - \bar{m}$, and $S_m = \sum_d \omega_d v_d v_d^\top$. With diagonal per-sample-identity mean sampling variance $T_d = s_d^2 / n_d$, unbiased multinomial fraction covariance $\Sigma_d = (\operatorname{diag}\hat{p}_d - \hat{p}_d \hat{p}_d^\top) / (n_d - 1)$, and $\operatorname{Cov}\bar{p} = \sum_d \omega_d^2 \Sigma_d$:

- $B_{\text{obs}} = K(p^2 T) + K(\hat{m}^\top \Sigma \hat{m} - \operatorname{tr}(\Sigma T))$
- $B_C = \operatorname{tr}(S_p \sum_d \omega_d^2 T_d) + \bar{m}^\top K(\Sigma) \bar{m} - \operatorname{tr}(K(\Sigma)\sum_d \omega_d^2 T_d)$
- $B_A = K(\bar{p}^2 T) + \operatorname{tr}(S_m \operatorname{Cov}\bar{p}) - \operatorname{tr}((\operatorname{Cov}\bar{p}) K(T))$
- $B_I = \operatorname{tr}(S_p K(T)) + \sum_d \omega_d v_d^\top K(\Sigma) v_d - \operatorname{tr}(K(\Sigma) K(T))$

All terms subtract their expected bias under `posterior=False` ($\text{sgn} = -1$) while keeping raw plug-in values in `*_raw`. Under Empirical-Bayes shrinkage (`posterior=True`, $\text{sgn} = +1$), the exact Bayesian posterior expectation $\mathbb{E}[V(\pi, \mu) \mid \text{data}] = V_{\text{raw}}(\hat{p}_{\text{EB}}, \hat{m}_{\text{EB}}) + B_{\text{post}}$ **adds** the posterior variance terms (with $+\operatorname{tr}(\Sigma T)$ cross-terms), guaranteeing unbiasedness and PSD non-negativity even at heavy shrinkage ($\gamma < 0.5$).

## 3. All-Component Jackknife & Subject-Clustered Permutation Test

`braidlet.tl.jackknife()` computes exact leave-one-donor-out estimates for `(observed, composition, activity, interaction, delta)` in $O(D K^2 J)$ for equal weights (or leave-one-subject-out when `subjects` has repeated measures, refitting EB hyperparameters inside every fold when `eb_shrink=True`), shifting $m \leftarrow m - m_{0,0}$ prior to quadratic products, and uses Student $t_{U-1, 0.975}$ critical values for all component and share 95% CIs. `pairing_permutation_test(batches=..., subjects=...)` permutes $(p_d, \Sigma_d)$ against $(m_d, T_d)$ within batch blocks (or whole subjects stratified by `(batch, visit_count)` under repeated measures) and tests $|\Delta - \bar{\Delta}_{\text{perm}}|$ against the exact finite-$U$ expectation $-I/(U-1)$.

## 4. DerSimonian–Laird WLS, 1-RE LMM GLS, Wild-Cluster Bootstrap & Continuous Slopes

- **Leak-free DerSimonian–Laird WLS**: Estimates biological variance $\hat{\tau}_k^2 = \max(0, \text{MSE}_Z - \bar{v})$ strictly from null-model residuals $Z$ (excluding exposure, and within-subject residuals under LMM) so precision weights $w_{dk} = 1 / (\hat{\tau}_k^2 + v_{dk})$ never peek at the exposure and remain invariant across resamples.
- **Repeated measures / longitudinal (1-RE LMM GLS + Satterthwaite df)**: When multiple samples share a donor, `_lmm_gls()` fits $y = X\beta + b_u + \varepsilon$ via weighted Swamy–Arora variance components $(\hat{\sigma}_e^2, \hat{\sigma}_b^2)$ and orthogonal Woodbury precision $A = A_w + A_b$ with symmetric diagonal equilibration, computing closed-form Satterthwaite degrees of freedom $\nu_{\text{eff}} = (v_w + v_b)^2 / (v_w^2/\nu_w + v_b^2/\nu_b)$ from $v_w = c^\top A_w c$, $v_b = c^\top A_b c$ ($c = A^{-1} e_1$).
- **Single-GEMM Rademacher/Webb wild-cluster bootstrap**: Multiplies null residuals by one independent subject weight $\xi_u$ (Rademacher $\{-1,+1\}$ for $U \ge 12$, Webb 6-point for $U < 12$) and applies the exact GLS linear operator $L_r$ in a single batched matrix multiplication (using centered full-model residuals for composite-null `int_med`).
- **Zero-fill-free Shapley & continuous slope split**: Over estimable identities $\mathcal{E}_j$ with non-negatively clipped, renormalised fractions $q_{gk}$:

$$\text{total}_j = \sum_{k \in \mathcal{E}_j} (q_{1k} m_{1kj} - q_{0k} m_{0kj}), \quad \text{composition}_j = \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k}) \frac{m_{1kj} + m_{0kj}}{2}, \quad \text{activity}_j = \sum_{k \in \mathcal{E}_j} (m_{1kj} - m_{0kj}) \frac{q_{1k} + q_{0k}}{2}.$$

For continuous exposures $z$, the exact quotient/product-rule derivative at $\bar{z}$ with $\beta_{q,k} = (\beta_{p,k} - q_k \sum_{\ell \in \mathcal{E}_j} \beta_{p,\ell}) / s_0$ gives $\partial\bar{Y}_j/\partial z = \sum_{k \in \mathcal{E}_j} (\beta_{q,k} \bar{m}_{kj} + q_k \beta_{m,kj})$ identically without zero-filling.

### Kitagawa–Oaxaca 3-Way Descriptive Split & Pairing Covariance Closure
Over the exact same covariate-adjusted estimable tables $(q_0, q_1, m_0, m_1)$:

$$\text{direct\_ref}_j = \sum_{k \in \mathcal{E}_j} q_{0k}(m_{1kj} - m_{0kj}), \quad \text{indirect\_ref}_j = \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k}) m_{0kj}, \quad \text{interaction\_shift}_j = \sum_{k \in \mathcal{E}_j} (q_{1k} - q_{0k})(m_{1kj} - m_{0kj}),$$

satisfying $\text{direct\_ref} + \text{indirect\_ref} + \text{interaction\_shift} = \text{total}$, $\text{direct\_ref} + \tfrac{1}{2}\text{interaction\_shift} = \text{activity}$, and $\text{indirect\_ref} + \tfrac{1}{2}\text{interaction\_shift} = \text{composition}$ identically. Comparing `total` against the adjusted donor bulk shift `bulk_shift` over $\mathcal{E}_j$ gives the exact closure $\text{bulk\_shift}_j = \text{total}_j + \text{pairing\_cov\_shift}_j$, where `pairing_cov_shift` equals $\Delta \sum_k \operatorname{Cov}(p_k, m_{kj})$ in the unadjusted binary case. Each term carries a leave-one-subject-out jackknife SE (`*_se`) and marginal-null wild-cluster bootstrap $p$/FDR (`total` under joint null, `composition`/`indirect_ref` under $H_{0,p}$ with full activity draws, `activity`/`direct_ref` under $H_{0,m}$ with full composition draws, and `interaction_shift` under centered full-model draws). This split is purely algebraic/descriptive and does not assert causal mediation identification.

## 5. Within-Stratum Empirical-Bayes Rare-Subtype Shrinkage (`eb_shrink=True`)

When fine cell subtypes exhibit structural zeros ($n_{dk} = 0$ or $1$ in many donors), `rare_identity_strategy="shrink"` runs available-case programme discovery (no imputation or stratum leakage) followed by within-stratum Dirichlet–Multinomial posterior proportions $\hat{\pi}_{dk} = (n_{dk} + \hat{\alpha}_{sk}) / (N_d + \sum_\ell \hat{\alpha}_{s\ell})$ and vectorized Gaussian–Gaussian EB BLUP means $\hat{m}^{\text{EB}}_{dkj} = \hat{\mu}_{skj} + \gamma_{dkj}(m_{dkj} - \hat{\mu}_{skj})$ with exact posterior variance $\hat{v}^{\text{post}}_{dkj} = (1 - \gamma_{dkj})\hat{\tau}_{skj}^2$ ($\hat{v}^{\text{post}} = \hat{\tau}^2$ when $n_{dk}=0$, $\gamma v_{\text{within}}$ when $n_{dk} \ge 1$). Paired with `posterior=True` in `decompose()`, $\mathbb{E}[V(\pi,\mu)\mid\text{data}] = V(\hat{p}_{\text{EB}},\hat{m}_{\text{EB}}) + B_{\text{post}}$ is unbiased and PSD while retaining 100% of donors with zero cross-stratum leakage.

## 6. Bilinear Co-Variation Decomposition (`bl.coexpression`)

Polarising the exact finite-sample variance identity to any pair of features $(g, h)$ (after optional donor-level linear+quadratic within-identity log-library depth residualization on raw counts) via $\operatorname{Cov}(X, Z) = \tfrac{1}{4}(\operatorname{Var}(X + Z) - \operatorname{Var}(X - Z))$ yields:

$$\operatorname{Cov}_{\text{obs}}(Y_g, Y_h) = C_{gh} + \underbrace{\sum_k A^{\text{intra}}_{k,gh}}_{A^{\text{intra}}_{gh}} + \underbrace{\sum_{k<\ell} A^{\text{inter}}_{(k,\ell),gh}}_{A^{\text{inter}}_{gh}} + I_{gh} + \Delta_{gh}, \qquad r_{\text{obs}}(g, h) = r_C + r_A + r_I + r_\Delta$$

where $C_{gh}$ is compositional Simpson's-paradox co-variation, $A^{\text{intra}}_{k,gh}$ attributes within-lineage co-variation to individual identities (`top_intra_identity`), $A^{\text{inter}}_{(k,\ell),gh}$ attributes cross-lineage donor co-variation to identity pairs (`top_inter_pair`), and $\Delta_{gh}$ is abundance–activity pairing. Under `batch_mode="pool"`, both covariance components and exact additive per-identity / cross-lineage attribution matrices are pooled across all valid batches; under `batch_mode="block"`, an explicit warning notes that only `delta_perm_p` is batch-blocked while `r_obs/r_C/r_A/r_Delta` remain unadjusted for batch confounding. Correlation scaling enforces an SNR floor (`>= 5%` of raw variance) and symmetric PSD bound (`|r_obs| <= 1`) while preserving exact additivity. Every pair receives subject-clustered (or exact covariance-pooled batch, treating 2-subject batches as single leave-batch-out units rather than omitting them) leave-one-subject-out jackknife SEs that refit both donor-level quadratic log-depth residualization and EB shrinkage hyperparameters inside every fold on sufficient moments, Student-$t$ $p$-values (with `r_Delta` centered on $-r_I / (U - 1)$), and full-matrix BH FDR; comparing strata yields exact Welch or paired/partially-paired jackknife differential tests on $\Delta r_{\text{obs}} = \Delta r_C + \Delta r_A + \Delta r_I + \Delta r_\Delta$. Undirected donor co-variation does not establish directed transcriptional regulation or paracrine signaling.
