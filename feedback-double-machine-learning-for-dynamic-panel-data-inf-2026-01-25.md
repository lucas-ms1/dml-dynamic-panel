# Double Machine Learning for Dynamic Panel Data: Inference in High-Dimensional Time Series

**Date**: 1/25/2026, 12:24:57 PM
**Domain**: social_sciences/economics
**Taxonomy**: academic/research_paper
**Filter**: Active comments

---

## Overall Feedback

Here are some high-level reactions to the document.

**The interaction between global demeaning and fold purity**

I found the discussion of Algorithm 1 and the "Within-demeaning and fold purity" note in Section 4 very interesting, particularly regarding the sequence of operations. Currently, Step 0 performs global within-demeaning using full-sample means $\bar{A}_i=T^{-1}\sum_{t=1}^T A_{it}$ before the folds are constructed. A potential concern here is that $\bar{A}_i$ inherently contains information from the future blocks that will serve as the test set. Consequently, $\ddot Y_{it}$ and $\ddot D_{it}$ in the training set are mechanically correlated with realizations in the test set.

While the text notes that the demeaning step is "deterministic," the correlation induced between training targets and test-set shocks seems to conflict with the motivation for blocked-time cross-fitting as a dependence-control device (Sections 4.2 and 5.2). To fully insulate the training folds, you might consider a fold-specific demeaning scheme (calculating means without the hold-out block) or providing a formal argument showing that this leakage is negligible under the $\sqrt N$ expansion in Theorem 1.

**Mapping structural primitives to the within-transformed moment**

The paper relies on Assumption 3, specifically $\mathbb{E}[\ddot U_{it}\mid \ddot D_{it},W_{it}]=0$, to identify $\theta_0$ via Lemma 1. In a dynamic setting, the mapping from standard economic primitives to a restriction on the *within-demeaned* conditional mean is capable of being quite subtle. Because $W_{it}$ includes within-demeaned lagged outcomes and treatments, the condition essentially requires strict exogeneity or a specific structure of sequential ignorability that survives the transformation.

Although Remark 1 notes that sequential ignorability implies Assumption 3 "with sufficiently rich $W_{it}$," the manuscript would be strengthened by explicitly detailing the filtration or timing assumptions required. Without clarity on how sequential exogeneity in levels maps to the orthogonality of the specific score used here, a reader might worry that $\theta_0$ represents a partialling-out coefficient rather than a structural policy parameter.

**Formalizing the treatment of Nickell bias relative to $T$**

There appears to be a slight tension between the asymptotic framework and the finite-sample stress tests. The theory relies on Assumption 4, which treats the correlation between $\ddot Y_{i,t-1}$ and $\ddot U_{it}$ as a high-level remainder $r_{i,T}$ of order $O(1/T)$. This is the primary device that allows lagged outcomes in $W_{it}$ while maintaining valid inference for $\theta_0$. However, the simulation Section 6.1 focuses on a "deliberately hard short-$T$ stress test" at $T=8$.

Since the method relies on $\sqrt N/T \to 0$ (Corollary 1) to ignore the score-relevant violation, the interpretation of the short-$T$ results is tricky. It would be helpful to more sharply delineate which parts of the validation hold only in the long-$T$ regime and under what conditions the IV/GMM-style orthogonal score becomes necessary. This would prevent readers from misinterpreting the method as a general solution for short dynamic panels where standard Nickell bias is dominant.

**Aligning the cross-fitting buffer with the theoretical arguments**

The theoretical convergence results in Theorems 1 and 2 rely on a growing buffer $B_T \to \infty$ to ensure independent score contributions (Assumption 1; Assumption 7(iii)). However, the recommended implementation in Algorithm 1 defaults to $B=0$, and the headline simulations set $B=0$ because buffering is infeasible at $T=8$.

This creates a gap between the formal validity argument (which requires the buffer) and the practical recipe (which often omits it). Bridging this gap would be valuable—perhaps by extending the dependence argument to allow for fixed $B$ under stronger conditions, or by recentering the main evidence on a regime where the theory-aligned buffer is feasible. Currently, the buffer sensitivity results in Section 6.7 suggest non-monotone behavior, which further motivates clarifying the ideal operational regime.

**Inference assumptions in the empirical validation**

The theory is built on cross-sectional independence (Assumption 2), which justifies the unit-clustered variance estimator described in Sections 4.4 and 5. However, the empirical validation in Section 6.8 uses a macro country panel characterized by global shocks and command components—a setting where cross-sectional independence is often fragile.

While the text frames this as a "sanity check," reporting t-statistics based on unit clustering might be anticonservative in the presence of global shocks. It might be safer to either implement two-way clustering (or time-clustering) for this specific exercise or to tighten the language to treat the empirical results as computational diagnostics rather than formal evidence of theoretical coverage.

**Status**: [Pending]

---

## Detailed Comments (25)

### 1. Imprecise description of the target parameter in the Introduction

**Status**: [Addressed]

**Quote**:
> As a concrete illustration, consider estimating how bank lending responds to monetary policy changes in a panel of banks over time. Here, $Y_{i t}$ is loan growth at bank $i$ in period $t, D_{i t}$ is a measure of monetary policy stance (e.g., the federal funds rate or a policy shock), and $X_{i t}$ includes high-dimensional controls such as bank balance sheet characteristics, regulatory filings, earnings call transcripts, and macroeconomic indicators. Dynamics are essential because loan growth exhibits persistence (banks adjust lending gradually) and responds to lagged policy changes, while high-dimensional controls are needed to account for bank heterogeneity, regulatory constraints, and time-varying credit conditions that confound the policy effect. The target parameter $\theta_{0}$ captures the dynamic response of lending to policy, controlling for bank fixed effects and rich covariate information.

**Feedback**:
The sentence in this example stating that “The target parameter $\theta_0$ captures the dynamic response of lending to policy” could be read as suggesting that the method targets the full dynamic response (in the sense of an impulse response function), whereas in your formal setup the dynamic path of $Y$ following a shock to $D$ depends on both $\theta_0$ and the persistence parameter $\rho_0$. Later sections (especially Section 3.2) make clear that the main estimand is the contemporaneous treatment coefficient $\theta_0$, and that $\rho_0$ is treated as part of the information set rather than as an estimand. To avoid any initial misinterpretation about the scope of the target parameter, it would help to adjust the wording in this introductory paragraph so that it explicitly describes $\theta_0$ as the contemporaneous effect within a dynamic model, perhaps briefly noting that longer-horizon responses would also involve $\rho_0$.

---

### 2. Mismatch between motivation and initial model specification

**Status**: [Addressed]

**Quote**:
> Dynamics are essential because loan growth exhibits persistence (banks adjust lending gradually) and responds to lagged policy changes, while high-dimensional controls are needed to account for bank heterogeneity, regulatory constraints, and time-varying credit conditions that confound the policy effect.

**Feedback**:
At first, the sentence “responds to lagged policy changes” immediately after equation (1) made me think that lagged values of the policy variable $D_{i,t-j}$ would enter the structural equation directly, whereas (1) only includes contemporaneous $D_{it}$ linearly and places everything else in $g_0(X_{it})$. Then I understood from Section 3 that dynamic responses to past policy are intended to be captured via the lagged outcome term and, later, by including lags of $D$ in the nuisance information set $W_{it}$ and $h_0(W_{it})$, while the only target coefficient remains that on contemporaneous $D_{it}$. To avoid this brief ambiguity, it might help in the introduction to signal explicitly that effects of past policy operate through the dynamic structure and the nuisance component, rather than through additional lagged $D$ terms in the parametric part of the model.

---

### 3. Inconsistency in within-transformation definition

**Status**: [Addressed]

**Quote**:
> Applying within transformation to (2) yields

$$
\ddot{Y}_{i t}=\rho_{0} \ddot{Y}_{i, t-1}+\theta_{0} \ddot{D}_{i t}+\ddot{g}_{0}\left(X_{i t}\right)+\ddot{U}_{i t}, \quad t=2, \ldots, T,
$$

where $\ddot{g}_{0}\left(X_{i t}\right):=g_{0}\left(X_{i t}\right)-T^{-1} \sum_{s=2}^{T} g_{0}\left(X_{i s}\right)$ and analogously for $\ddot{U}_{i t}$.

**Feedback**:
At equation (3) I had difficulty reconciling the definition of the within-transformed components with the generic within-operator introduced earlier. Specifically, in Section 3.1 you define \(\bar A_i = T^{-1}\sum_{t=1}^T A_{it}\) and \(\ddot A_{it} = A_{it} - \bar A_i\). In (3), however, the text defines
\[
\ddot g_0(X_{it}) = g_0(X_{it}) - T^{-1}\sum_{s=2}^T g_0(X_{is}),
\]
i.e., summing only over \(t=2,\ldots,T\) while still normalizing by \(T^{-1}\). Later, the implementation section states that within-demeaning of \(Y\) and \(D\) uses \(t=2,\ldots,T\). Taken together, it is not entirely clear over which time index set (\(1\ldots T\) vs. \(2\ldots T\)) the within-average is formally defined, nor whether the normalization is \(T\) or \(T-1\) in the dynamic panel with a lagged dependent variable.

Clarifying the precise definition of the within transformation used in (3)—for \(Y\), \(D\), \(g_0(X)\), and \(U\)—and how it relates to the standard dynamic fixed-effects transformation (where the lag and within operators do not commute exactly and Nickell-type \(O(1/T)\) terms appear) would make the derivation of (3) from (2), and its connection to the subsequent discussion of Nickell bias, easier to verify.

---

### 4. Clarity of identification argument given Nickell bias

**Status**: [Addressed]

**Quote**:
> Under Assumption 3, the target parameter $\theta_{0}$ is characterized by the orthogonality condition

$$
\mathbb{E}\left[\tilde{D}_{i t}\left(\tilde{Y}_{i t}-\theta_{0} \tilde{D}_{i t}\right)\right]=0
$$

Lemma 1 shows that this moment follows from the identification restriction in Assumption 3 and, together with overlap (Assumption 5), uniquely pins down $\theta_{0}$. The corresponding partialling-out
score is $\psi\left(\left(Y_{i t}, D_{i t}, X_{i t}\right), \theta, \eta\right)=\tilde{D}_{i t}(m)\left(\tilde{Y}_{i t}(\ell)-\theta \tilde{D}_{i t}(m)\right)$ with $\eta=(\ell, m)$ and $\tilde{Y}_{i t}(\ell):=\ddot{Y}_{i t}- \ell\left(W_{i t}\right), \tilde{D}_{i t}(m):=\ddot{D}_{i t}-m\left(W_{i t}\right)$.

**Feedback**:
At first, the use of Assumption 3 to obtain the clean orthogonality condition in (4) made me think that the paper was simply imposing away the Nickell-type correlation that Section 3.2 had just highlighted as a finite-$T$ implication of within-demeaning when $\ddot{Y}_{i,t-1}$ is included in $W_{it}$. Then I understood from Assumption 4, Corollary 1, and the subsequent remarks on Nickell bias that Lemma 1 is intended as the idealized population benchmark, and that in the dynamic panel setting the score condition only holds up to an $O(1/T)$ remainder when lagged outcomes enter $W_{it}$. 

Given the emphasis on Nickell bias earlier in Section 3, it might still help readers if this “idealized vs. approximate” distinction were flagged explicitly already when Lemma 1 is introduced—for example, by cross-referencing Assumption 4 / Corollary 1 or briefly noting that when $W_{it}$ contains within-demeaned lagged outcomes the orthogonality condition underlying identification holds only up to $O(1/T)$.

---

### 5. Clarity on the link between sequential ignorability and the identifying assumption

**Status**: [Addressed]

**Quote**:
> Causal interpretation (when we use causal language). We assume sequential ignorability: conditional on $W_{i t}$ and the unit effect $\alpha_{i}$, the treatment $D_{i t}$ is as good as randomly assigned. This requires that $W_{i t}$ contains all relevant history so there is no omitted history after conditioning on $W_{i t}$, and that overlap holds (Assumption 5).

**Feedback**:
At first, the bullet under “Causal interpretation (when we use causal language)” made me think that assuming sequential ignorability at the level of $(Y_{it},D_{it},X_{it},\alpha_i)$ was by itself enough to justify the orthogonality condition $\mathbb{E}[\ddot U_{it}\mid \ddot D_{it},W_{it}]=0$ that underlies Lemma 1. Then I understood, from the subsequent “Additional growth for within-demeaned lagged outcomes” paragraph, Assumption 4, and the “Remarks on Nickell bias and within-demeaning with lagged outcomes,” that you intend the causal interpretation to rely on a large‑$T$ regime in which the Nickell-type violation of Assumption 3 is of order $O(1/T)$ and asymptotically negligible when $\sqrt{N}/T\to 0$.

To help readers connect these pieces more directly, it might be useful in the causal-vs-structural bullet list (or in Remark 1) to explicitly reference the large‑$T$ Nickell discussion—for example, by noting that under sequential ignorability together with Assumption 4 (and the growth condition on $T$), $\theta_0$ admits a causal interpretation as a limit parameter. This would signal that the sequential ignorability condition does not, by itself, repair within-transformation bias at fixed $T$, but works in conjunction with the asymptotic argument already laid out in Sections 3.2 and 3.4.

---

### 6. Connection between structural model and partially linear representation

**Status**: [Addressed]

**Quote**:
> Assumption 3 (Partially linear model and exogeneity). After within-demeaning, the model admits a partially linear representation:

$$
\ddot{Y}_{i t}=\theta_{0} \ddot{D}_{i t}+h_{0}\left(W_{i t}\right)+\ddot{U}_{i t},
$$

where $W_{i t}:=\left(\ddot{Y}_{i, t-1: t-L_{y}}, \ddot{D}_{i, t-1: t-L_{d}}, \ddot{X}_{i, t: t-L_{x}}\right)$ as defined in Algorithm 1 and $h_{0}(\cdot)$ is unknown.

**Feedback**:
At first, the phrasing “after within-demeaning, the model admits a partially linear representation” together with equation (3) made me think that you were claiming an exact algebraic decomposition of
\[
\ddot{Y}_{it}=\rho_0\ddot{Y}_{i,t-1}+\theta_0\ddot{D}_{it}+\ddot{g}_0(X_{it})+\ddot{U}_{it}
\]
into
\[
\ddot{Y}_{it}=\theta_0\ddot{D}_{it}+h_0(W_{it})+\ddot{U}_{it}
\]
with the same disturbance $\ddot{U}_{it}$ and $h_0(W_{it})=\rho_0\ddot{Y}_{i,t-1}+\ddot{g}_0(X_{it})$. Read that way, there is an apparent tension, because $\ddot{g}_0(X_{it})=g_0(X_{it})-T^{-1}\sum_s g_0(X_{is})$ depends on the whole $\{X_{is}\}_{s=1}^T$, while $W_{it}$ only collects contemporaneous and lagged within-demeaned variables.

Then I understood that Assumption 3 is intended as a high-level partially linear specification for the within-demeaned process, with $h_0(\cdot)$ an abstract nuisance function of the chosen information set $W_{it}$, and that the subsequent theory never uses the explicit decomposition in terms of $\rho_0$ and $g_0$. In light of that, there is no formal inconsistency, but the link between the structural model (2)–(3) and Assumption 3 relies on a change in perspective (from structural to reduced-form).

It might help readers if you explicitly state that (2)–(3) serve as motivation and that Assumption 3 is the maintained reduced-form model for $(\ddot{Y}_{it},\ddot{D}_{it},W_{it})$, with $h_0(W_{it})$ absorbing the dynamic and control components rather than being identified with $\rho_0\ddot{Y}_{i,t-1}+\ddot{g}_0(X_{it})$.

---

### 7. Logical relationship of conditions in Assumption 3

**Status**: [Addressed]

**Quote**:
> Equivalently, $\mathbb{E}\left[\ddot{U}_{i t} \tilde{D}_{i t} \mid W_{i t}\right]=0$ a.s., and $\mathbb{E}\left[\ddot{U}_{i t} \mid W_{i t}\right]=0$ follows by iterated expectations. Define the treatment equation

$$
\ddot{D}_{i t}=m_{0}\left(W_{i t}\right)+\ddot{V}_{i t}
$$

with $\ddot{V}_{i t}:=\tilde{D}_{i t}$, so $\mathbb{E}\left[\ddot{V}_{i t} \mid W_{i t}\right]=0$ holds by definition.

**Feedback**:
The concern is that the sentence beginning with “Equivalently” appears to assert a logical equivalence between the core exogeneity restriction and two weaker conditional moments. Right before the quote you impose Assumption 3, $\mathbb{E}[\ddot{U}_{it} \mid \ddot{D}_{it}, W_{it}] = 0$ a.s. You then state:
“Equivalently, $\mathbb{E}[\ddot{U}_{it} \tilde{D}_{it} \mid W_{it}] = 0$ a.s., and $\mathbb{E}[\ddot{U}_{it} \mid W_{it}] = 0$ follows by iterated expectations.”

Under very general conditions, Assumption 3 does indeed imply both $\mathbb{E}[\ddot{U}_{it} \mid W_{it}] = 0$ and $\mathbb{E}[\ddot{U}_{it} \tilde{D}_{it} \mid W_{it}] = 0$, and you correctly use the full conditional mean independence in the proof of Lemma 1. However, the reverse implication does not hold in a semiparametric setting: the pair of conditions “zero conditional mean given $W_{it}$” and “zero conditional covariance with $\tilde{D}_{it}$ given $W_{it}$” does not generally imply $\mathbb{E}[\ddot{U}_{it} \mid \ddot{D}_{it}, W_{it}] = 0$ unless one assumes additional structure (e.g., linearity of the conditional mean in $\ddot{D}_{it}$).

Thus “equivalently” is stronger than is warranted: Assumption 3 implies these orthogonality relations, but they are not mathematically equivalent to it. Since the subsequent arguments always rely on the stronger Assumption 3, the results are unaffected; this is a matter of logical precision in the exposition. It would be clearer to phrase this as a one-way implication (e.g., “this restriction implies that $\mathbb{E}[\ddot{U}_{it} \tilde{D}_{it} \mid W_{it}] = 0$ a.s., and $\mathbb{E}[\ddot{U}_{it} \mid W_{it}] = 0$ follows by iterated expectations”).

---

### 8. Contradiction regarding identification in Remark 1

**Status**: [Addressed]

**Quote**:
> Remark 1 (Sequential ignorability as a sufficient primitive condition). Assumption 3 is a reducedform restriction on the within disturbance. A sufficient primitive condition is a sequential ignorability statement such as $\mathbb{E}\left[U_{i t} \mid D_{i t}, H_{i t}, \alpha_{i}\right]=0$, where $H_{i t}$ collects the histories included in $W_{i t}$; with sufficiently rich $W_{i t}$, this implies $\mathbb{E}\left[\ddot{U}_{i t} \mid \ddot{D}_{i t}, W_{i t}\right]=0$ after within transformation.
...
Remarks on Nickell bias and within-demeaning with lagged outcomes. The estimator uses within-demeaning to remove fixed effects, and the information set $W_{i t}$ includes the withindemeaned lagged outcome $\ddot{Y}_{i, t-1}$. In finite samples with small $T$, the correlation between $\ddot{Y}_{i, t-1}$ and $\ddot{U}_{i t}$ can produce Nickell bias [Nickell, 1981]. In that case, Assumption 3 is not automatic: conditioning on $W_{i t}$ can inherit the within-induced endogeneity.

**Feedback**:
The concern is that Remark 1 appears to claim too much in light of the later Nickell-bias discussion. Remark 1 states that a primitive “sequential ignorability” condition such as $\mathbb{E}[U_{it}\mid D_{it},H_{it},\alpha_i]=0$ is sufficient to imply the within-exogeneity condition $\mathbb{E}[\ddot U_{it}\mid \ddot D_{it},W_{it}]=0$. Later, however, the text correctly emphasizes that when $W_{it}$ includes the within-demeaned lagged outcome $\ddot Y_{i,t-1}$, within-demeaning induces Nickell-type correlation so that Assumption 3 is “not automatic” and must effectively be relaxed to the $O(1/T)$ remainder in Assumption 4, with $\sqrt{N}/T\to0$.

As written, it is not clear to the reader how the primitive in Remark 1 can both “imply” Assumption 3 and simultaneously be compatible with the need for Assumption 4 in the main dynamic setting with lagged outcomes in $W_{it}$. In addition, the condition in Remark 1 is closer to a period-by-period sequential exogeneity restriction, whereas within-demeaning interacts with the entire time path of $(D_{it},Y_{it})$; without further structure, it is not obvious that this primitive alone delivers $\mathbb{E}[\ddot U_{it}\mid \ddot D_{it},W_{it}]=0$ rather than only an $O(1/T)$ approximation.

It would help to clarify the scope of Remark 1, for example by indicating that (i) the primitive is intended to justify Assumption 3 in settings without within-demeaned lagged outcomes in $W_{it}$, or (ii) in the dynamic specification with lagged $Y$ the primitive only delivers approximate orthogonality of order $1/T$ as formalized in Assumption 4, so that Assumption 3 should be read together with Assumption 4 and the large-$T$ requirement.

---

### 9. Distinction between cross-fitting schemes in Sec. 4.2

**Status**: [Addressed]

**Quote**:
> We recommend one of the following dependence-aware fold schemes:
(A) Blocked-time folds (default). Partition the time index $\{2, \ldots, T\}$ into $K$ contiguous blocks $\left\{\mathcal{T}_{k}\right\}_{k=1}^{K}$ and set $\mathcal{I}_{k}:=\left\{(i, t) \in \mathcal{I}: t \in \mathcal{T}_{k}\right\}$. This holds out entire time blocks, reducing leakage across folds when learning conditional expectations with lags.
...
(B) Leave-one-time-block-out with a buffer. Choose blocks $\mathcal{T}_{k}$ as above and a buffer length $b \geq 1$. When evaluating fold $k$, define the training set as times not in $\mathcal{T}_{k}$ and not within $b$ periods of $\mathcal{T}_{k}$.

**Feedback**:
In Section 4.2, the distinction between scheme (A) “Blocked-time folds” and scheme (B) “Leave-one-time-block-out with a buffer” is not entirely clear. Scheme (A) defines folds by partitioning time into contiguous blocks $\{\mathcal{T}_k\}$ and using the associated $\mathcal{I}_k$ as test sets; Algorithm 1 (and the “buffer option” paragraph) then specifies how to introduce a buffer $B$ and an effective buffer $B_*=B+L_*$ when forming training sets. Scheme (B) appears to use the same time blocks and then defines the training set as the complement of $\mathcal{T}_k$ minus a buffer of length $b$ (with effective buffer $b_* = b+L_*$), which is essentially the same construction as Algorithm 1’s buffered blocked-time design, just with different notation.

Because both descriptions amount to “leave-one-time-block-out with a buffer,” it would help to either (i) state explicitly that (B) is simply the buffered implementation of (A) already embodied in Algorithm 1, or (ii) merge or streamline these descriptions if no substantive difference is intended. As it stands, a reader may spend time looking for a conceptual distinction between (A) and (B) that is not actually there.

---

### 10. Contradictory definition of the within-demeaning procedure

**Status**: [Addressed]

**Quote**:
> Within transformation and lag construction. We compute $\ddot{Y}_{i t}$ and $\ddot{D}_{i t}$ by demeaning within unit using $t=2, \ldots, T$. Lags $\ddot{Y}_{i, t-1}$ are constructed prior to fold splitting.

**Feedback**:
The description of the within transformation is not fully synchronized across sections and could create ambiguity for implementation. Section 3.1 introduces the generic within operator using means over $t=1,\ldots,T$, whereas Section 4.5 states that $\ddot{Y}_{it}$ and $\ddot{D}_{it}$ are obtained by demeaning within unit over $t=2,\ldots,T$. Since the dynamic model and the estimation index set are defined for $t=2,\ldots,T$, it is natural that the fixed effects are removed using those periods, and asymptotically the difference from using $t=1,\ldots,T$ is only of order $1/T$. Nevertheless, for reproducibility it would be helpful to state explicitly and consistently which time periods enter the within mean used in practice, and to align the formal definition in Section 3.1 with the implementation description in Section 4.5.

---

### 11. Ambiguity in trimming procedure for the proposed estimator

**Status**: [Addressed]

**Quote**:
> A practical robustness safeguard in the partialling-out score is to inspect the residualized treatment $\hat{\tilde{D}}_{i t}$ for weak variation and extreme values that can dominate the score $\hat{\psi}_{i t}=\hat{\tilde{D}}_{i t}\left(\hat{\tilde{Y}}_{i t}-\hat{\theta} \hat{\tilde{D}}_{i t}\right)$. ... Trimming should be applied after cross-fitted residuals are computed and before aggregating the score and variance components.

**Feedback**:
At first the sentence “Trimming should be applied after cross-fitted residuals are computed and before aggregating the score and variance components” made me unsure exactly how trimming was intended to interact with the average-of-folds estimator defined in Algorithm 1. The main algorithm defines $\hat{\theta} = K^{-1}\sum_k \hat{\theta}_k$ with $\hat{\theta}_k$ based on fold-specific sums, whereas the trimming text is phrased in terms of aggregated scores and variances, which could be read as a pooled-moment operation.

Then I understood that the natural implementation is simply to drop (or equivalently, assign zero weight to) observations with extreme $z_{it}$ when forming all the sums that enter both the fold-specific numerators/denominators and the clustered variance estimator, and then to aggregate across folds as in Algorithm 1. Because this is what most readers will do, the omission is not serious, but it might help to state explicitly that trimmed observations are excluded from the computations of $\hat{\theta}_k$, their average $\hat{\theta}$, and the variance estimator, rather than suggesting a switch to a different pooled estimator.

---

### 12. Role of buffer in cross-fold dependence

**Status**: [Addressed]

**Quote**:
> Specifically, the buffer separation between training sets $\mathcal{J}_{k}\left(B_{T, *}\right)$ and test sets $\mathcal{T}_{k}$ ensures that cross-fitted score contributions are approximately independent across folds, up to negligible dependence terms that vanish under the mixing conditions and the requirement that $\alpha\left(B_{T}\right) \rightarrow 0$ (and hence $\alpha\left(B_{T, *}\right) \rightarrow 0$ when $L_{*}$ is fixed).

**Feedback**:
The sentence in Assumption 7(iii) stating that “the buffer separation … ensures that cross-fitted score contributions are approximately independent across folds” seems to misdescribe the role of the buffer. The blocked-time construction with buffer $B_{T,*}$ guarantees that, for each fold $k$, the nuisance estimators $\hat\eta^{(-k)}$ are trained on observations that are at least $B_{T,*}$ periods away from the test times in $\mathcal{T}_k$, so train–test dependence becomes negligible under the mixing conditions and $\alpha(B_T)\to 0$. However, the test blocks $\{\mathcal{T}_k\}$ themselves are contiguous in time, so the score contributions $\psi_{it}$ for adjacent blocks (e.g. the boundary between $\mathcal{T}_k$ and $\mathcal{T}_{k+1}$) remain serially dependent.

This is already reflected in Theorem 1 and the variance estimator (7): the asymptotic variance is based on $\operatorname{Var}(\sum_{t=2}^T \varphi_{it})$, and the unit-clustered estimator aggregates $\sum_t \hat\psi_{it}$ over all $t$, thereby incorporating serial covariance across all periods, regardless of fold boundaries. It would be helpful to adjust the wording of Assumption 7(iii) (and related remarks) to emphasize that the buffer delivers asymptotically negligible train–test dependence for the cross-fitted score, while serial dependence across test blocks is handled through the mixing conditions and the unit-clustered variance, rather than through independence of scores across folds.

---

### 13. Normalization and convergence rate in the main asymptotic result

**Status**: [Addressed]

**Quote**:
> Theorem 1 (Asymptotic normality of $\hat{\theta}$ ). Suppose Assumptions 1, 2, 3, 5, 6, and 7 hold. Let $\hat{\theta}$ be the blocked-time cross-fitted DML estimator with effective buffer $B_{T, *}:=B_{T}+L_{*}$ defined in Algorithm 1 (Section 4), where nuisances are trained on $\mathcal{J}_{k}\left(B_{T, *}\right)$ and scores are evaluated on $\mathcal{T}_{k}$ for each fold $k=1, \ldots, K$. ... Then, as $N \rightarrow \infty$ (with $T$ satisfying Assumption 1),

$$
\sqrt{N}\left(\hat{\theta}-\theta_{0}\right)=\frac{1}{\sqrt{N}} \sum_{i=1}^{N} S_{i}+o_{p}(1)
$$

and

$$
\sqrt{N}\left(\hat{\theta}-\theta_{0}\right) \Rightarrow \mathcal{N}(0, \Omega)
$$

where

$$
\Omega:=\operatorname{Var}\left(S_{i}\right)=\frac{1}{(T-1)^{2}} \operatorname{Var}\left(\sum_{t=2}^{T} \varphi_{i t}\right)
$$

**Feedback**:
At first the √N normalization in Theorem 1 made me wonder whether the dependence on T was being fully reflected, since under weak dependence Var(∑_t φ_{it}) grows like T and hence Var(S_i) is of order 1/T. This suggests that Var(θ̂−θ₀) is O(1/(NT)) and that a √(NT) scaling would deliver a non‑degenerate variance that does not vanish as T grows.

However, after reading Remark 4 and noting that S_i is explicitly defined as a time‑average within each unit, it became clear that Theorem 1 is formulated as a cluster‑level CLT: N is the number of independent clusters and T affects the limit only through Ω = Var(S_i), which the remark correctly identifies as O(1/T). In that sense, the result is entirely consistent with an overall √(NT) rate; the rate is just encoded in Ω rather than in the normalizing factor.

Given this, there is no substantive problem with the theorem, but the asymptotic experiment could be made more transparent. It might help readers if you briefly spell out that (i) under the mixing conditions, Ω(T) ≍ 1/T so Var(θ̂−θ₀) ≍ 1/(NT), and (ii) the √N normalization reflects a clustered view of the sample, whereas a √(NT) normalization with a stabilized long‑run variance would be algebraically equivalent. A short remark along these lines would preempt potential confusion about how N and T jointly determine the estimator’s convergence rate.

---

### 14. Clarity on simulation design and learner choice

**Status**: [Addressed]

**Quote**:
> The data-generating process follows:

$$
\begin{aligned}
Y_{i t} & =\rho Y_{i, t-1}+\theta_{0} D_{i t}+g\left(X_{i t}\right)+\alpha_{i}+U_{i t} \\
D_{i t} & =h\left(X_{i t}\right)+0.3 Y_{i, t-1}+\gamma \alpha_{i}+V_{i t}
\end{aligned}
$$

where ( $U_{i t}, V_{i t}$ ) are i.i.d. standard normal errors, and the functions $g(\cdot)$ and $h(\cdot)$ control the strength and form of confounding.

...

In nonlinear scenarios, $g(x)=0.6 \sin \left(z_{1}\right)+0.2 z_{2}$ and $h(x)=0.8 \tanh \left(z_{1}\right)+0.3 z_{2}^{2}$, where $z_{1}= x^{\prime} b / \sqrt{p}$ and $z_{2}=x^{\prime} c / \sqrt{p}$ for random coefficient vectors ( $b, c$ ).

**Feedback**:
At first the introduction of a strongly nonlinear DGP in Section 6.1 made me think the subsequent simulations were intended primarily as a finite-sample validation of the asymptotic theory under (near) correct nuisance specification. Then I understood, especially from the sentence about adding interactions “to induce learner mismatch” in Section 6.1 and the later discussion in Sections 6.5–6.6 (“Failure Mode: When DML Does Not Save You”), that several scenarios are deliberately constructed so that a linear learner such as Lasso is misspecified relative to the nonlinear $g,h$, and that the goal is precisely to study robustness and failure modes when the product-rate condition does not hold.

Given that the main DML implementation in the core tables uses Lasso, it might still help readers if Section 6.1 made this connection slightly more explicit at the point where the nonlinear $g,h$ are introduced—i.e. by briefly noting that, in those scenarios, the default linear learner is intentionally misspecified and the simulations should be read as stress tests of robustness rather than literal approximations to the theoretical regime.

---

### 15. Incomplete results in Table 2

**Status**: [Addressed]

**Quote**:
> Table 2: Monte Carlo results across scenarios: bias (RMSE) [coverage of 95\% CI]. Scenarios vary serial dependence $(\rho)$, dimensionality $(p)$, and confounding structure (nonlinear vs. linear, strong vs. moderate).
| Scenario | FE-OLS |  | Post-ML (Lasso) |  | Orthogonal-no-split (Lasso) |  | DML (Lasso) |  |  |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| rho $=0.0, \mathrm{p}=50$, nonlinear | 0.002 (0.028) | [0.94] | 0.003 (0.028) | [0.94] | 0.000 | [0.94] | 0.008 | (0.030) | [0.91] |
| rho $=0.5, \mathrm{p}=50$, nonlinear | -0.009 | [0.92] | -0.008 (0.029) | [0.92] | -0.011 (0.030) | [0.91] |  | 0.005 (0.030) | [0.90] |

**Feedback**:
The main simulation summary table (Table 2) is hard to read because the column structure is not used consistently. The caption promises entries of the form “bias (RMSE) [coverage]”, but across rows the placement of the RMSE and coverage numbers shifts, and in several cases (e.g., FE‑OLS beyond the first row, Orthogonal‑no‑split in the first row) the RMSE is not reported in the table at all. For DML, the bias and RMSE are present but are sometimes split across two cells and shifted one column to the right, leaving an empty cell under the DML heading. This inconsistency makes it ambiguous how to interpret the entries without cross‑checking Appendix Table 8. It would be helpful to reformat Table 2 so that each estimator has a consistent set of columns and all three statistics—bias, RMSE, and coverage—are clearly and completely reported for every scenario.

---

### 16. Mismatch between discussion and Table 2 results

**Status**: [Addressed]

**Quote**:
> Two patterns are most salient. First, non-orthogonal post-ML inference can break down in high-dimensional nonlinear settings: for $\rho=0.0, p=200$, nonlinear, $\gamma=2.0$, Post-ML coverage is 0.19 while DML coverage is 0.76 ; at $\rho=0.8, p=200$, nonlinear, $\gamma=2.0$, Post-ML coverage is
0.21 and DML coverage is 0.70 .

**Feedback**:
The interpretive paragraph beginning “Two patterns are most salient” highlights coverage numbers for scenarios with $(\rho,p,\gamma)=(0.0,200,2.0)$ and $(0.8,200,2.0)$. These specific designs do not appear in Tables 2 or 3, where the only $p=200$ row is $\rho=0.4$, nonlinear, and the reported coverages there (e.g. 0.81 for Post‑ML and 0.86 for DML) differ markedly from the 0.19/0.76 and 0.21/0.70 figures mentioned in the text. If the latter numbers are drawn from additional stress-test scenarios or from appendix tables, it would be helpful to state that explicitly and to point to the relevant table. As written, a reader looking only at Tables 2–3 cannot verify the quoted coverage values or see the corresponding scenarios, which makes it difficult to relate the narrative summary to the displayed main results.

---

### 17. Inconsistent notation for sample size in Section 6.8

**Status**: [Addressed]

**Quote**:
> We validate the estimator on a quarterly panel combining GMD macroeconomic outcomes with IMF monetary policy shocks. The treatment is the IMF shock series mps from MP_shocks_11172025.csv, and outcomes are GDP measures in log differences (diff_log), interpreted as growth rates. The sample includes 20 countries from $2000-2022$ ( $N=1464$ observations, 90 periods).

**Feedback**:
Section 6.8 departs from the notation used earlier in the paper. In the theory and simulations, $N$ denotes the number of units and $T$ the number of periods, with $n=N(T-1)$ used for the number of unit–time observations. In the empirical description, however, the sentence “The sample includes 20 countries from 2000–2022 ($N=1464$ observations, 90 periods)” uses $N$ to denote the total number of observations rather than the number of units. Although the surrounding text makes it clear that there are 20 countries and 90 periods, overloading $N$ in this way is inconsistent with the earlier conventions and may cause momentary confusion. It would be clearer to keep $N=20$ for the number of countries and refer to “1464 unit–time observations” without assigning that count the symbol $N$ (or by using a different symbol, such as $n$ or $N_{\text{obs}}$).

---

### 18. Inconsistency in simulation results summary

**Status**: [Addressed]

**Quote**:
> Several robust patterns emerge. (i) DML improves inference reliability in challenging scenarios. In high-dimensional settings ( $p=200, \rho=0.4$, nonlinear), DML achieves coverage of 0.82 while Orthogonal-no-split drops to 0.76 , and DML shows lower bias ( 0.017 ) than Orthogonal-no-split (-0.025). Under strong serial dependence ( $\rho=0.8$ ), DML coverage is 0.88 (below nominal), while other methods achieve coverage of $0.93-0.94$; DML shows slightly higher RMSE ( 0.032 vs 0.028 ) in this scenario. Across the grid, DML coverage ranges from 0.82 to 0.91 , with the lowest coverage ( 0.82 ) occurring in the high-dimensional scenario and the highest ( 0.91 ) in scenarios with low to moderate serial dependence.

**Feedback**:
The numerical summary of the Monte Carlo results in Section 7.2 appears misaligned with Tables 2 and 3. In particular, the paragraph claims that in the high-dimensional nonlinear scenario ($p=200,\rho=0.4$) DML coverage is 0.82 (with Orthogonal-no-split at 0.76 and biases 0.017 vs –0.025), and that across the grid DML coverage ranges from 0.82 to 0.91. However, Tables 2 and 3 report DML coverage of 0.86 and Orthogonal-no-split coverage of 0.74 in this scenario, with corresponding biases 0.015 and –0.028, and the DML coverage values across the six scenarios range from 0.86 to 0.91. Similarly, the text describes Post-ML coverage as ranging from 0.78 to 0.94, while Table 3 shows a minimum of 0.77. 

These discrepancies do not change the qualitative conclusions but they can be confusing for readers who try to verify the statements against the tables. It would be helpful to re-check this paragraph (and the similar summary in Section 7.5) and adjust the specific numbers and coverage ranges so that they match the reported simulation results.

---

### 19. Clarifying DML performance under high persistence in short panels

**Status**: [Addressed]

**Quote**:
> For highly persistent series ( $\rho$ near 1), consider increasing $T$ or using alternative moment-based approaches that explicitly handle dynamic bias. Our simulations cover $\rho$ up to 0.8 .

**Feedback**:
At first the generic warning about highly persistent series in this passage felt somewhat detached from the simulation evidence presented earlier, especially the short-$T$ designs with $\rho=0.8$. Then I understood from Sections 6.1, 6.6, and 6.7 that you view the $T=8$ experiments as stress tests outside the preferred asymptotic regime and that you already flag short panels with strong persistence as a limitation and potential failure mode.

It might still help readers if this warning explicitly pointed back to those short-$T$, high-$\rho$ simulations (e.g., the $\rho=0.8$ rows in Table 2 and the buffer-sensitivity experiment in Table 4), where DML coverage does deteriorate relative to simpler methods. A brief remark tying the recommendation (“consider increasing $T$ or using alternative moment-based approaches”) to that numerical evidence would clarify how the caution manifests in practice and make the boundaries of the method’s reliable performance more concrete.

---

### 20. Inconsistency in variance consistency proof sketch

**Status**: [Addressed]

**Quote**:
> Note that $\operatorname{Var}\left(\Psi_{i}\right)=\operatorname{Var}\left(\sum_{t=2}^{T} \psi_{i t}\right)=(T-1)^{2} \operatorname{Var}\left(S_{i}\right)=(T-1)^{2} \Omega$, where $S_{i}=(T-1)^{-1} \sum_{t=2}^{T} \varphi_{i t}$ and $\Omega=\operatorname{Var}\left(S_{i}\right)$ as in Theorem 1. Since the effective sample size for inference is $N$ (with $T$ entering through within-unit aggregation), and $n=N(T-1)$, we have

$$
\frac{1}{n^{2}} \sum_{i=1}^{N} \hat{\Psi}_{i}^{2}=\frac{1}{N^{2}(T-1)^{2}} \sum_{i=1}^{N} \hat{\Psi}_{i}^{2} \xrightarrow{p} \frac{1}{N(T-1)^{2}} \operatorname{Var}\left(\Psi_{i}\right)=\frac{1}{N} \Omega
$$

**Feedback**:
The proof sketch for Theorem 2 contains an algebraic inconsistency in the way $\mathrm{Var}(\Psi_i)$ is related to $\Omega$. From the definitions in Theorem 1,
\[
\varphi_{it} = -J_0^{-1}\psi_{it},\qquad
S_i = \frac{1}{T-1}\sum_{t=2}^T \varphi_{it},\qquad
\Omega = \mathrm{Var}(S_i).
\]
It follows that
\[
S_i = -J_0^{-1}(T-1)^{-1}\Psi_i,\quad
\Psi_i := \sum_{t=2}^T \psi_{it},
\]
so the correct variance relationship is
\[
\mathrm{Var}(S_i) = J_0^{-2}(T-1)^{-2}\mathrm{Var}(\Psi_i)
\quad\Rightarrow\quad
\mathrm{Var}(\Psi_i) = (T-1)^2 J_0^2 \Omega.
\]
The text instead states $\mathrm{Var}(\Psi_i)=(T-1)^2\Omega$, omitting the factor $J_0^2$ while still defining $S_i$ via $\varphi_{it}$. This omission then feeds into the line
\[
\frac{1}{n^2}\sum_{i=1}^N \hat\Psi_i^2 \xrightarrow{p} \frac{1}{N(T-1)^2}\mathrm{Var}(\Psi_i) = \frac{\Omega}{N},
\]
which only holds if $\mathrm{Var}(\Psi_i)=(T-1)^2\Omega$, and into the final step
\[
\hat V = \hat J^{-2}\frac{1}{n^2}\sum_i\hat\Psi_i^2 \xrightarrow{p} J_0^{-2}\cdot\frac{\Omega}{N} = \frac{\Omega}{N},
\]
where $J_0^{-2}\cdot(\Omega/N) = \Omega/N$ is not correct as written.

Using the correct relationship $\mathrm{Var}(\Psi_i) = (T-1)^2 J_0^2\Omega$, one obtains
\[
\frac{1}{n^2}\sum_i\hat\Psi_i^2 \xrightarrow{p} \frac{J_0^2\Omega}{N},
\]
and hence
\[
\hat V \xrightarrow{p} J_0^{-2}\cdot\frac{J_0^2\Omega}{N} = \frac{\Omega}{N}.
\]
The final conclusion is therefore right, but the intermediate equalities should be corrected to include the $J_0^2$ factor and to avoid the misleading identity $J_0^{-2}(\Omega/N)=\Omega/N$.

---

### 21. Clarification on Nickell bias in joint-score extension

**Status**: [Addressed]

**Quote**:
> Let $Z_{i t}:=\left(\ddot{Y}_{i, t-1}, \ddot{D}_{i t}\right) \in \mathbb{R}^{2}$ and define a nuisance regression

$$
m_{Z, 0}\left(W_{i t}\right):=\mathbb{E}\left[Z_{i t} \mid W_{i t}\right], \quad \ell_{0}\left(W_{i t}\right):=\mathbb{E}\left[\ddot{Y}_{i t} \mid W_{i t}\right]
$$

where now $W_{i t}$ may exclude $\ddot{Y}_{i, t-1}$ (e.g., $W_{i t}=X_{i t}$ or richer lags). Define residuals... Then the target vector $\beta_{0}:=\left(\rho_{0}, \theta_{0}\right)$ solves the orthogonal moment condition

$$
\mathbb{E}\left[\tilde{Z}_{i t}\left(\tilde{Y}_{i t}-\tilde{Z}_{i t}^{\prime} \beta_{0}\right)\right]=0
$$

**Feedback**:
In the joint-score extension, $Z_{it}$ includes the within-demeaned lagged outcome $\ddot Y_{i,t-1}$ and the target vector $\beta_0=(\rho_0,\theta_0)$ is defined through
\[
\mathbb E\left[\tilde Z_{it}\left(\tilde Y_{it}-\tilde Z_{it}'\beta_0\right)\right]=0.
\]
Given the earlier discussion of Nickell bias and Assumption 4, a reader may wonder how the within-induced correlation between $\ddot Y_{i,t-1}$ and $\ddot U_{it}$ is treated in this joint setup. The extension suggests that $W_{it}$ “may exclude $\ddot Y_{i,t-1}$”, but does not state an explicit condition on $\mathbb E[\ddot U_{it}\mid Z_{it},W_{it}]$ or whether the large-$T$ requirement $\sqrt N/T\to 0$ is still imposed when $\rho_0$ is estimated jointly.

A natural interpretation is that an analogue of Assumption 4 is intended—namely, that any violation of conditional mean independence due to Nickell-type effects is of order $1/T$, so that it is asymptotically negligible for $\sqrt N$-inference on $(\rho_0,\theta_0)$ under the same large-$T$ regime. However, this is not stated.

It would be helpful to make explicit under which conditions on $\mathbb E[\ddot U_{it}\mid Z_{it},W_{it}]$ and on the growth of $T$ the joint-score moment is valid for $(\rho_0,\theta_0)$, and how these conditions relate to Assumption 4 and Corollary 1. This clarification would prevent readers from inferring that the Nickell bias issue somehow disappears in the joint-score formulation without additional assumptions.

---

### 22. Incomplete interpretation of undercoverage in the burn-in experiment

**Status**: [Addressed]

**Quote**:
> The stationary burn-in check (Table 11 and Figure 7) uses a stabilized feedback coefficient to ensure mixing; coverage still declines with T (about 0.77 at T=20, 0.33 at T=40, 0.20 at T=80) despite small bias, so the undercoverage is not a transient-initialization artifact.

**Feedback**:
The interpretation of the stationary burn-in check in A.6 stops at observing that coverage continues to decline with $T$ despite small bias, and concludes that the undercoverage is not a transient-initialization artifact. However, Table 11 also reports SE/SD ratios that fall from about 0.86 at $T=20$ to about 0.57 at $T=80$, indicating increasingly underestimated standard errors as $T$ grows. Given that the stated purpose of this scaling experiment is to separate bias-driven from variance-driven undercoverage, it would be helpful if the text explicitly highlighted that, in this stationary-burn-in design, undercoverage appears to be driven largely by variance underestimation (in combination with modest bias), as evidenced by the SE/SD column.

---

### 23. Unexplained behavior of variance estimator in Table 16

**Status**: [Addressed]

**Quote**:
> Table 16: GBM nuisances (nonlinear DGP): extended diagnostics by $T$ and buffer rule.
| $T$ | Rule | $B$ | Train share | Mean $\hat{\theta}$ | Bias | RMSE | SD | Mean SE | Median SE | SE/SD | Mean CI len | Mean $t$ | Median $\|t\|$ | Frac $\|t\|>1.96$ | Coverage | $\operatorname{Bad} \hat{\theta}$ | Bad SE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 8 | B0 | 0 | 0.75 | 1.26 | 0.26 | 0.26 | 0.05 | 0.04 | 0.04 | 0.91 | 0.17 | 6.05 | 5.99 | 1.00 | 0.00 | 0 | 0 |
| 8 | Blog | 2 (target 3) | 0.36 | 1.30 | 0.30 | 0.31 | 0.07 | 0.05 | 0.05 | 0.66 | 0.19 | 6.36 | 6.28 | 1.00 | 0.00 | 0 | 0 |
| 8 | Bsqrt | 2 | 0.36 | 1.30 | 0.30 | 0.31 | 0.07 | 0.05 | 0.05 | 0.66 | 0.19 | 6.36 | 6.28 | 1.00 | 0.00 | 0 | 0 |
| 12 | B0 | 0 | 0.75 | 1.42 | 0.42 | 0.43 | 0.06 | 0.09 | 0.09 | 1.47 | 0.36 | 4.85 | 4.74 | 1.00 | 0.00 | 0 | 0 |
| 12 | Blog | 3 | 0.36 | 1.46 | 0.46 | 0.47 | 0.08 | 0.10 | 0.09 | 1.19 | 0.37 | 5.07 | 5.01 | 1.00 | 0.00 | 0 | 0 |
| 12 | Bsqrt | 3 | 0.36 | 1.46 | 0.46 | 0.47 | 0.08 | 0.10 | 0.09 | 1.19 | 0.37 | 5.07 | 5.01 | 1.00 | 0.00 | 0 | 0 |
| 20 | B0 | 0 | 0.75 | 1.72 | 0.72 | 0.72 | 0.07 | 0.26 | 0.25 | 3.88 | 1.00 | 2.88 | 2.87 | 0.99 | 0.01 | 0 | 0 |
| 20 | Blog | 3 | 0.51 | 1.77 | 0.77 | 0.78 | 0.09 | 0.25 | 0.25 | 2.96 | 1.00 | 3.10 | 3.03 | 1.00 | 0.00 | 0 | 0 |
| 20 | Bsqrt | 4 | 0.43 | 1.77 | 0.77 | 0.78 | 0.10 | 0.25 | 0.25 | 2.57 | 0.99 | 3.12 | 3.07 | 1.00 | 0.00 | 0 | 0 |
| 40 | B0 | 0 | 0.75 | 2.20 | 1.20 | 1.21 | 0.07 | 0.30 | 0.29 | 4.36 | 1.17 | 4.13 | 4.16 | 1.00 | 0.00 | 0 | 0 |
| 40 | Blog | 4 | 0.60 | 2.24 | 1.24 | 1.24 | 0.07 | 0.29 | 0.29 | 3.96 | 1.15 | 4.32 | 4.25 | 1.00 | 0.00 | 0 | 0 |
| 40 | Bsqrt | 6 | 0.52 | 2.31 | 1.31 | 1.32 | 0.11 | 0.27 | 0.26 | 2.52 | 1.05 | 5.04 | 4.93 | 1.00 | 0.00 | 0 | 0 |
| 80 | B0 | 0 | 0.75 | 3.60 | 2.60 | 2.60 | 0.06 | 0.01 | 0.01 | 0.18 | 0.04 | 788.68 | 345.08 | 1.00 | 0.00 | 0 | 0 |
| 80 | Blog | 5 | 0.66 | 3.61 | 2.61 | 2.61 | 0.05 | 0.01 | 0.01 | 0.19 | 0.03 | 694.87 | 386.33 | 1.00 | 0.00 | 0 | 0 |
| 80 | Bsqrt | 8 | 0.60 | 3.61 | 2.61 | 2.61 | 0.05 | 0.01 | 0.01 | 0.21 | 0.04 | 662.40 | 362.72 | 1.00 | 0.00 | 0 | 0 |

**Feedback**:
The results for the GBM nuisance learner in Table 16 show an extreme and non‑monotone pattern in the SE/SD diagnostic as $T$ grows: for the $B0$ rule the ratio is close to one at $T=8$, rises above 3–4 around $T=20$–$40$, and then drops below $0.2$ at $T=80$, while bias and $t$‑statistics become very large and coverage is essentially zero. This makes it hard to see how the unit‑clustered variance estimator is behaving in this scaling experiment.

Given that Appendix A.7 is explicitly framed as a “failure‑mode” regime where the nuisance class is badly misspecified and the conditions for Theorem 2 do not hold, it would help readers if you briefly explained why such extreme SE/SD ratios are not inconsistent with the theory, but rather are a symptom of using the DML linearization and variance formula far outside their validity region. In particular, clarifying how the GBM misspecification in this high‑persistence, strong‑confounding design interacts with the Jacobian and score terms in the variance estimator, and explicitly linking this to the much better behaved oracle/OLS baselines (Tables 13–14), would make Table 16 easier to interpret as part of the failure‑mode narrative rather than as a potential implementation issue.

---

### 24. Unexplained behavior of GBM estimator in T-scaling experiment

**Status**: [Addressed]

**Quote**:
> | 80 | B0 | 0 | 0.75 | 3.60 | 2.60 | 2.60 | 0.06 | 0.01 | 0.01 | 0.18 | 0.04 | 788.68 | 345.08 | 1.00 | 0.00 | 0 | 0 |
| 80 | Blog | 5 | 0.66 | 3.61 | 2.61 | 2.61 | 0.05 | 0.01 | 0.01 | 0.19 | 0.03 | 694.87 | 386.33 | 1.00 | 0.00 | 0 | 0 |
| 80 | Bsqrt | 8 | 0.60 | 3.61 | 2.61 | 2.61 | 0.05 | 0.01 | 0.01 | 0.21 | 0.04 | 662.40 | 362.72 | 1.00 | 0.00 | 0 | 0 |
...
ElasticNet and GBM (Tables 15 and 16) do not mitigate the bias-driven collapse in this high-persistence/high-confounding design; GBM in particular exhibits even larger bias at longer T. ... The nonlinear N-scaling check (Table 19 and Figure 11) indicates bias is largely flat in N (Lasso bias ≈ 0.15, GBM bias ≈ 1.2) while mean SE shrinks, reinforcing an approximation-driven interpretation.

**Feedback**:
The GBM results in Table 16 are very striking: the bias of the DML estimator grows with T, reaching about 2.6 at T=80 with essentially zero coverage. The interpretation paragraph already acknowledges that “GBM in particular exhibits even larger bias at longer T” and then, in discussing the nonlinear N-scaling in Table 19, refers to a GBM bias of ≈1.2 in the specific design with T=40, B=0, ρ=0.8, γ=2.

It might nevertheless help the reader if Appendix A.6 spelled out a bit more explicitly what is going on here. In particular, it would be useful to (i) make clear that the GBM baseline in Table 16 is run under the same nonlinear high-persistence/high-confounding DGP as the other scaling experiments, rather than under the separate “explosive-regime stress test” DGP; (ii) emphasize that the ≈1.2 bias cited for GBM in the N-scaling discussion is the T=40 value, and that bias increases further as T grows to 80; and (iii) offer at least a brief discussion of why, in this design, a flexible learner like GBM appears to yield worse finite-sample behavior than Lasso (e.g., interaction between strong persistence, blocked cross-fitting, and GBM’s fit/regularization), reinforcing the intended “approximation-driven failure mode” message.

---

### 25. Unremarked Nickell bias in the linear DGP N-scaling results

**Status**: [Addressed]

**Quote**:
> Table 18: $N$-scaling panel (linear DGP + OLS) for $N \in\{200,500,1000\}$ and $T \in\{20,40,80\}$.
| N | $T$ | Rule | $B$ | Train share | Mean $\hat{\theta}$ | Bias | RMSE | SD | Mean SE | Median SE | SE/SD | Mean CI len | Mean $t$ | Median $\|t\|$ | Frac $\|t\|>1.96$ | Coverage | $\operatorname{Bad} \hat{\theta}$ | Bad SE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 200 | 20 | B0 | 0 | 0.75 | 1.00 | -0.00 | 0.02 | 0.02 | 0.02 | 0.02 | 1.03 | 0.07 | -0.23 | 0.64 | 0.05 | 0.95 | 0 | 0 |
| ... | | | | | | | | | | | | | | | | | | |
| 1000 | 20 | B0 | 0 | 0.75 | 1.00 | -0.00 | 0.01 | 0.01 | 0.01 | 0.01 | 1.04 | 0.03 | -0.41 | 0.66 | 0.09 | 0.91 | 0 | 0 |

**Feedback**:
I initially had trouble understanding the small but systematic departure of the “Mean t” statistics from zero in Table 18, especially for T=20 as N grows (e.g., from −0.23 at N=200 to about −0.41 at N=1000), together with slightly sub‑nominal coverage in those cases. However, this pattern lines up well with the Nickell-type bias discussed in Assumption 4 and Corollary 1: within-demeaning with lagged outcomes leaves an \(O(1/T)\) bias in the orthogonal moment, which translates into an \(O(\sqrt{N}/T)\) shift in the √N‑normalized estimator.

Since Table 18 is precisely an N-scaling exercise at fixed T with lagged Y included, it would be helpful to add a brief remark making this connection explicit. Pointing out that the modest non-zero mean t-statistics reflect the predicted \(\sqrt{N}/T\) term—and that the coverage remains close to nominal despite this—would both clarify the interpretation of Table 18 and nicely illustrate the theory in Corollary 1, rather than leaving readers to infer the link on their own.

---
