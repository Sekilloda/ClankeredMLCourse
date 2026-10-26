# Stage 1: Statistical Foundations & Decision Geometry

**Prerequisites:** Stage 0 (Hilbert Spaces, Convex Analysis, Measure Spaces).  
**Primary Corpus Grounding:** Hastie et al. (*Elements of Statistical Learning*), Bishop (*Pattern Recognition and Machine Learning*), *Math-Deep*.  
**Core Goal:** Formulate supervised learning, decision theory, and empirical risk estimation from first principles, establishing the exact geometric and variational foundations of predictive models.

---

## Module 1.1: Statistical Decision Theory & Bayes Optimal Classifiers

### 1. Physical Analogy & Intuitive Anchor
In quantum mechanics, when measuring an observable $\hat{A}$, the expectation value $\langle \psi | \hat{A} | \psi \rangle$ minimizes the mean squared deviation of measurements. In statistical decision theory, choosing an optimal action $\hat{y} = f(\mathbf{x})$ given sensory observation $\mathbf{x}$ corresponds to minimizing expected loss under a subjective cost metric. Under squared loss, the optimal prediction is the conditional expectation (analogous to the center of mass of the posterior distribution). Under absolute loss ($L_1$), it is the conditional median.

### 2. Formal Mathematical Specification
- **Joint Data Space:** Let $(\mathbf{x}, y) \sim p(\mathbf{x}, y) = p(y|\mathbf{x})p(\mathbf{x})$, where $\mathbf{x} \in \mathbb{R}^D$ and $y \in \mathcal{Y}$.
- **Loss Function:** A measurable mapping $L: \mathcal{Y} \times \mathcal{Y} \to \mathbb{R}_+$, where $L(y, f(\mathbf{x}))$ quantifies the penalty for predicting $f(\mathbf{x})$ when the true outcome is $y$.
- **Expected Risk Functional:**
  $$R[f] = \mathbb{E}_{(\mathbf{x}, y)} [L(y, f(\mathbf{x}))] = \int_{\mathcal{X} \times \mathcal{Y}} L(y, f(\mathbf{x})) p(\mathbf{x}, y) d\mathbf{x} dy$$
- **Bayes Optimal Predictor:** The function $f^* = \arg\min_{f} R[f]$.

### 3. Step-by-Step Derivation: Bayes Decision Rule under Squared Loss & 0-1 Loss
1. **Squared-Error Loss ($L(y, f(\mathbf{x})) = (y - f(\mathbf{x}))^2$):**
   Decompose the joint integral by conditioning on $\mathbf{x}$:
   $$R[f] = \int_{\mathcal{X}} \left[ \int_{\mathcal{Y}} (y - f(\mathbf{x}))^2 p(y|\mathbf{x}) dy \right] p(\mathbf{x}) d\mathbf{x}$$
2. To minimize the functional $R[f]$, it suffices to minimize the integrand pointwise for each $\mathbf{x}$:
   $$\frac{\partial}{\partial f(\mathbf{x})} \int_{\mathcal{Y}} (y - f(\mathbf{x}))^2 p(y|\mathbf{x}) dy = -2 \int_{\mathcal{Y}} (y - f(\mathbf{x})) p(y|\mathbf{x}) dy = 0$$
   $$-2 \int_{\mathcal{Y}} y p(y|\mathbf{x}) dy + 2 f(\mathbf{x}) \int_{\mathcal{Y}} p(y|\mathbf{x}) dy = 0$$
3. Since $\int_{\mathcal{Y}} p(y|\mathbf{x}) dy = 1$:
   $$f^*(\mathbf{x}) = \int_{\mathcal{Y}} y p(y|\mathbf{x}) dy = \mathbb{E}[y \mid \mathbf{x}]$$
   The Bayes optimal regression function is the **regression function** (conditional expectation).
4. **0-1 Classification Loss ($L(t, y) = 1 - \delta_{t, y}$ for $t, y \in \{1, \dots, K\}$):**
   $$R[f] = \sum_{k=1}^K \int_{\mathcal{R}_k} [1 - p(\mathcal{C}_k \mid \mathbf{x})] p(\mathbf{x}) d\mathbf{x} = 1 - \sum_{k=1}^K \int_{\mathcal{R}_k} p(\mathbf{x}, \mathcal{C}_k) d\mathbf{x}$$
   where $\mathcal{R}_k = \{ \mathbf{x} \mid f(\mathbf{x}) = \mathcal{C}_k \}$.
5. To maximize the sum, each $\mathbf{x}$ must be assigned to the region $\mathcal{R}_k$ for which $p(\mathbf{x}, \mathcal{C}_k)$ (or equivalently the posterior $p(\mathcal{C}_k \mid \mathbf{x})$) is maximal:
   $$f^*(\mathbf{x}) = \arg\max_{k \in \{1,\dots,K\}} p(\mathcal{C}_k \mid \mathbf{x}) \quad (\textbf{Bayes Decision Rule})$$

### 4. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 1.5 (*Decision Theory*), pp. 38–46. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Hastie, Tibshirani, Friedman (*ESL*):** Chapter 2.4 (*Statistical Decision Theory*), pp. 18–22. (`trevor_hastie_robert_tibshirani_jerome_friedman_th`)

---

## Module 1.2: Empirical Risk Minimization & Thermodynamic Bias-Variance Tradeoff

### 1. Physical Analogy & Intuitive Anchor
In thermodynamics, free energy decomposes into internal energy and entropy: $F = U - TS$. A physical system at finite temperature balances energetic relaxation against entropic dispersion. In statistical learning, generalization error balances systematic approximation error ($\text{Bias}^2$) against sample variance ($\text{Var}$) driven by finite training sample fluctuations. Tuning model complexity $\lambda$ is directly analogous to lowering temperature $T$: as $\lambda \to 0$, variance explodes (high-entropy overfitting); as $\lambda \to \infty$, bias dominates (high-energy underfitting).

### 2. Step-by-Step Derivation: Exact Three-Term Bias-Variance Expansion
Let the true data generating process be $y = f(x) + \epsilon$, with independent noise $\mathbb{E}[\epsilon] = 0$ and $\text{Var}(\epsilon) = \sigma^2$. Let $\hat{f}(x; \mathcal{D})$ denote the estimator trained on sample $\mathcal{D}$.
1. Let $\bar{f}(x) = \mathbb{E}_{\mathcal{D}}[\hat{f}(x; \mathcal{D})]$ denote the expected prediction over datasets $\mathcal{D}$.
2. The expected squared generalization error at point $x$ is:
   $$\mathbb{E}_{\mathcal{D}, \epsilon} \left[ (y - \hat{f}(x; \mathcal{D}))^2 \right] = \mathbb{E}_{\mathcal{D}, \epsilon} \left[ (f(x) + \epsilon - \hat{f}(x; \mathcal{D}))^2 \right]$$
3. Add and subtract $\bar{f}(x)$ inside the square:
   $$(f(x) - \hat{f}(x; \mathcal{D}) + \epsilon)^2 = \left( (f(x) - \bar{f}(x)) + (\bar{f}(x) - \hat{f}(x; \mathcal{D})) + \epsilon \right)^2$$
4. Expanding the trinomial and taking expectations:
   - $(f(x) - \bar{f}(x))^2$ is deterministic $\implies (f(x) - \bar{f}(x))^2 = \text{Bias}^2(\hat{f}(x))$.
   - $\mathbb{E}_{\mathcal{D}}[(\bar{f}(x) - \hat{f}(x; \mathcal{D}))^2] = \text{Var}(\hat{f}(x))$.
   - $\mathbb{E}_{\epsilon}[\epsilon^2] = \sigma^2$ (irreducible noise).
5. All cross-terms vanish identically:
   - $2(f(x) - \bar{f}(x)) \mathbb{E}_{\mathcal{D}}[\bar{f}(x) - \hat{f}(x; \mathcal{D})] = 2(f - \bar{f})(\bar{f} - \bar{f}) = 0$.
   - $2 \mathbb{E}_{\epsilon}[\epsilon] \cdot (\dots) = 0$ because $\mathbb{E}[\epsilon] = 0$ and $\epsilon$ is independent of $\mathcal{D}$.
6. Therefore:
   $$\mathbb{E}_{\mathcal{D}, \epsilon} \left[ (y - \hat{f}(x; \mathcal{D}))^2 \right] = \underbrace{(f(x) - \mathbb{E}_{\mathcal{D}}[\hat{f}(x)])^2}_{\text{Bias}^2} + \underbrace{\mathbb{E}_{\mathcal{D}}\left[(\hat{f}(x) - \mathbb{E}_{\mathcal{D}}[\hat{f}(x)])^2\right]}_{\text{Variance}} + \underbrace{\sigma^2}_{\text{Irreducible Noise}}$$

### 3. Corpus Ingestion Citations
- **Hastie et al. (*ESL*):** Chapter 7.2–7.3 (*Bias, Variance and Model Complexity*), pp. 219–223. (`trevor_hastie_robert_tibshirani_jerome_friedman_th`)
- **Bishop (*PRML*):** Chapter 3.2 (*The Bias-Variance Decomposition*), pp. 147–152. (`bishop_pattern_recognition_and_machine_learning_sp`)

---

## Module 1.3: Ordinary Least Squares Calculus & The Gauss-Markov Theorem

### 1. Physical Analogy & Intuitive Anchor
Finding the Ordinary Least Squares (OLS) solution is identical to computing the equilibrium position of a mechanical frame connected to target observations by linear Hookean springs ($U = \frac{1}{2} k \Delta y^2$). The normal equations balance the net spring forces to zero. Geometrically, the predicted vector $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ is the orthogonal projection of $\mathbf{y}$ onto the column space of $\mathbf{X}$ (the closed subspace $\mathcal{M}$ from Module 0.2).

### 2. Formal Mathematical Specification
- **Linear Model:** $\mathbf{y} = \mathbf{X}\mathbf{w} + \boldsymbol{\epsilon}$, where $\mathbf{X} \in \mathbb{R}^{N \times D}$, $\mathbf{y} \in \mathbb{R}^N$, with $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$ and $\text{Cov}(\boldsymbol{\epsilon}) = \sigma^2 \mathbf{I}_N$.
- **Normal Equations:**
  $$\nabla_{\mathbf{w}} \left( \frac{1}{2} \|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 \right) = \mathbf{X}^T (\mathbf{X}\mathbf{w} - \mathbf{y}) = \mathbf{0} \implies \mathbf{X}^T \mathbf{X} \mathbf{w}^* = \mathbf{X}^T \mathbf{y}$$
- **Gauss-Markov Theorem:** Under the classical linear regression assumptions (unbiased noise, homoscedasticity, uncorrelated errors), the OLS estimator $\mathbf{w}^* = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$ has the minimum variance among all linear unbiased estimators (it is BLUE).

### 3. Step-by-Step Derivation: SVD Decomposition & Ridge Regularization
1. Compute the Singular Value Decomposition (SVD) of the design matrix: $\mathbf{X} = \mathbf{U} \boldsymbol{\Sigma} \mathbf{V}^T$, where $\mathbf{U} \in \mathbb{R}^{N \times D}$ has orthonormal columns ($\mathbf{U}^T \mathbf{U} = \mathbf{I}_D$), $\mathbf{V} \in \mathbb{R}^{D \times D}$ is orthogonal ($\mathbf{V}^T \mathbf{V} = \mathbf{I}_D$), and $\boldsymbol{\Sigma} = \text{diag}(\sigma_1, \dots, \sigma_D)$.
2. The OLS solution becomes:
   $$\mathbf{w}^* = (\mathbf{V} \boldsymbol{\Sigma}^2 \mathbf{V}^T)^{-1} \mathbf{V} \boldsymbol{\Sigma} \mathbf{U}^T \mathbf{y} = \mathbf{V} \boldsymbol{\Sigma}^{-1} \mathbf{U}^T \mathbf{y} = \sum_{j=1}^D \frac{\mathbf{u}_j^T \mathbf{y}}{\sigma_j} \mathbf{v}_j$$
   If any singular value $\sigma_j \to 0$ (multicollinearity / ill-conditioned matrix), variance along $\mathbf{v}_j$ explodes as $\frac{\sigma^2}{\sigma_j^2}$.
3. Introduce $L_2$ regularization (Ridge regression / Tikhonov regularization):
   $$\mathbf{w}_{\text{ridge}} = \arg\min_{\mathbf{w}} \left( \|\mathbf{y} - \mathbf{X}\mathbf{w}\|_2^2 + \lambda \|\mathbf{w}\|_2^2 \right) = (\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I})^{-1} \mathbf{X}^T \mathbf{y}$$
4. Express $\mathbf{w}_{\text{ridge}}$ in terms of the SVD components:
   $$\mathbf{w}_{\text{ridge}} = \mathbf{V} (\boldsymbol{\Sigma}^2 + \lambda \mathbf{I})^{-1} \boldsymbol{\Sigma} \mathbf{U}^T \mathbf{y} = \sum_{j=1}^D \left( \frac{\sigma_j}{\sigma_j^2 + \lambda} \right) (\mathbf{u}_j^T \mathbf{y}) \mathbf{v}_j$$
   The filter factor $\frac{\sigma_j^2}{\sigma_j^2 + \lambda}$ smoothly damps out high-variance directions corresponding to small singular values $\sigma_j \ll \lambda$, directly mirroring low-pass filtering in physical signal processing.

### 4. Corpus Ingestion Citations
- **Hastie et al. (*ESL*):** Chapter 3.2 (*Linear Regression Models and Least Squares*), pp. 43–51; Chapter 3.4 (*Shrinkage Methods / Ridge*), pp. 59–68. (`trevor_hastie_robert_tibshirani_jerome_friedman_th`)
- **Bishop (*PRML*):** Chapter 3.1 (*Linear Basis Function Models*), pp. 138–147. (`bishop_pattern_recognition_and_machine_learning_sp`)

---

## Module 1.4: Convex Optimization & Karush-Kuhn-Tucker (KKT) Duality

### 1. Physical Analogy & Intuitive Anchor
Consider a mechanical ball rolling under gravity $f_0(\mathbf{w}) = mgh$ inside a container bounded by smooth walls $f_i(\mathbf{w}) \le 0$. At the equilibrium point $\mathbf{w}^*$, the net force is zero. The downward gravitational force $-\nabla f_0$ is balanced by the inward normal forces exerted by the contacting walls $-\sum \lambda_i \nabla f_i$. If the ball does not touch wall $i$ ($f_i(\mathbf{w}^*) < 0$), that wall exerts zero reaction force ($\lambda_i = 0$). This is the physical realization of **Complementary Slackness** ($\lambda_i f_i(\mathbf{w}^*) = 0$).

### 2. Formal Mathematical Specification
- **Primal Optimization Problem:**
  $$\min_{\mathbf{w} \in \mathbb{R}^D} f_0(\mathbf{w}) \quad \text{s.t.} \quad f_i(\mathbf{w}) \le 0 \; (i=1,\dots,m), \quad h_j(\mathbf{w}) = 0 \; (j=1,\dots,p)$$
- **Lagrangian Function:**
  $$\mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f_0(\mathbf{w}) + \sum_{i=1}^m \lambda_i f_i(\mathbf{w}) + \sum_{j=1}^p \nu_j h_j(\mathbf{w})$$
- **Karush-Kuhn-Tucker (KKT) Optimality Conditions:**
  1. *Stationarity:* $\nabla_{\mathbf{w}} f_0(\mathbf{w}^*) + \sum_{i=1}^m \lambda_i^* \nabla_{\mathbf{w}} f_i(\mathbf{w}^*) + \sum_{j=1}^p \nu_j^* \nabla_{\mathbf{w}} h_j(\mathbf{w}^*) = \mathbf{0}$.
  2. *Primal Feasibility:* $f_i(\mathbf{w}^*) \le 0 \; \forall i$, and $h_j(\mathbf{w}^*) = 0 \; \forall j$.
  3. *Dual Feasibility:* $\lambda_i^* \ge 0 \; \forall i$.
  4. *Complementary Slackness:* $\lambda_i^* f_i(\mathbf{w}^*) = 0 \; \forall i \in \{1,\dots,m\}$.

### 3. Step-by-Step Derivation: Wolfe Duality & Slater's Condition
1. Define the Lagrange dual function: $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{w}} \mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu})$.
2. For any feasible $\mathbf{w}$ and $\boldsymbol{\lambda} \ge \mathbf{0}$:
   $$\mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f_0(\mathbf{w}) + \sum_i \lambda_i f_i(\mathbf{w}) + \sum_j \nu_j h_j(\mathbf{w}) \le f_0(\mathbf{w})$$
3. Taking the infimum over all $\mathbf{w}$: $g(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f_0(\mathbf{w}^*) = p^*$ (**Weak Duality**; duality gap $p^* - d^* \ge 0$).
4. **Slater's Constraint Qualification:** If $f_0, f_1, \dots, f_m$ are convex, $h_j$ are affine, and there exists an interior point $\mathbf{w}_0$ such that $f_i(\mathbf{w}_0) < 0 \; \forall i=1,\dots,m$, then strong duality holds ($p^* = d^*$), and KKT conditions are necessary and sufficient for global optimality.

### 4. Corpus Ingestion Citations
- **Math-Deep:** Chapter 50 (*Introduction to Nonlinear Optimization*), pp. 1775–1785. (`math_deeppdf_p1781_000`)
- **Bishop (*PRML*):** Appendix E (*Lagrange Multipliers*), pp. 707–710. (`bishop_pattern_recognition_and_machine_learning_sp`)

---

## Module 1.5: Linear Classification & Fisher's Linear Discriminant

### 1. Physical Analogy & Intuitive Anchor
Imagine two clusters of charged particles in $\mathbb{R}^D$. Projecting these particles onto a 1D line $\mathbf{w}$ causes them to overlap unless the projection direction is chosen carefully. **Fisher's Linear Discriminant** maximizes the ratio of the distance between the two centers of mass (between-class inertia) to the total internal variance of each cluster (within-class thermal spread), directly matching the Rayleigh quotient for coupled mechanical oscillators.

### 2. Step-by-Step Derivation: Generalized Eigenvalue Problem for Optimal Projection
1. Let $\mathbf{m}_1 = \frac{1}{N_1} \sum_{n \in \mathcal{C}_1} \mathbf{x}_n$ and $\mathbf{m}_2 = \frac{1}{N_2} \sum_{n \in \mathcal{C}_2} \mathbf{x}_n$ denote class means.
2. The projected means on direction $\mathbf{w}$ are $m_1 = \mathbf{w}^T \mathbf{m}_1$ and $m_2 = \mathbf{w}^T \mathbf{m}_2$.
3. Define the **between-class scatter matrix**:
   $$\mathbf{S}_B = (\mathbf{m}_2 - \mathbf{m}_1)(\mathbf{m}_2 - \mathbf{m}_1)^T \implies (m_2 - m_1)^2 = \mathbf{w}^T \mathbf{S}_B \mathbf{w}$$
4. Define the **within-class scatter matrix**:
   $$\mathbf{S}_W = \sum_{n \in \mathcal{C}_1} (\mathbf{x}_n - \mathbf{m}_1)(\mathbf{x}_n - \mathbf{m}_1)^T + \sum_{n \in \mathcal{C}_2} (\mathbf{x}_n - \mathbf{m}_2)(\mathbf{x}_n - \mathbf{m}_2)^T \implies s_1^2 + s_2^2 = \mathbf{w}^T \mathbf{S}_W \mathbf{w}$$
5. The Fisher criterion is the Rayleigh quotient:
   $$J(\mathbf{w}) = \frac{\mathbf{w}^T \mathbf{S}_B \mathbf{w}}{\mathbf{w}^T \mathbf{S}_W \mathbf{w}}$$
6. Setting the gradient $\nabla_{\mathbf{w}} J(\mathbf{w}) = \mathbf{0}$:
   $$\frac{2 \mathbf{S}_B \mathbf{w} (\mathbf{w}^T \mathbf{S}_W \mathbf{w}) - 2 \mathbf{S}_W \mathbf{w} (\mathbf{w}^T \mathbf{S}_B \mathbf{w})}{(\mathbf{w}^T \mathbf{S}_W \mathbf{w})^2} = \mathbf{0} \implies \mathbf{S}_B \mathbf{w} = \left( \frac{\mathbf{w}^T \mathbf{S}_B \mathbf{w}}{\mathbf{w}^T \mathbf{S}_W \mathbf{w}} \right) \mathbf{S}_W \mathbf{w} = \lambda \mathbf{S}_W \mathbf{w}$$
7. Since $\mathbf{S}_B \mathbf{w}$ always lies along $(\mathbf{m}_2 - \mathbf{m}_1)$:
   $$\mathbf{S}_W \mathbf{w} \propto (\mathbf{m}_2 - \mathbf{m}_1) \implies \mathbf{w}^* \propto \mathbf{S}_W^{-1}(\mathbf{m}_2 - \mathbf{m}_1)$$
   The optimal vector rotates the difference between means by the inverse within-class covariance matrix, canceling coordinate correlations.

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 4.1 (*Fisher's Linear Discriminant*), pp. 186–190. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Hastie et al. (*ESL*):** Chapter 4.3 (*Linear Discriminant Analysis*), pp. 106–119. (`trevor_hastie_robert_tibshirani_jerome_friedman_th`)

---

### First-Principles Python Lab: Fisher Discriminant vs. Perceptron
```python
import numpy as np

def run_fisher_lda_demo():
    np.random.seed(42)
    # Generate 2D correlated Gaussian clusters
    cov = np.array([[2.0, 1.5], [1.5, 2.0]])
    X1 = np.random.multivariate_normal([1.0, 1.0], cov, size=200)
    X2 = np.random.multivariate_normal([4.0, 2.0], cov, size=200)

    # Compute means
    m1 = np.mean(X1, axis=0)
    m2 = np.mean(X2, axis=0)

    # Compute within-class scatter S_W
    S_W = (X1 - m1).T @ (X1 - m1) + (X2 - m2).T @ (X2 - m2)

    # Fisher optimal projection w* = S_W^{-1} (m2 - m1)
    w_star = np.linalg.inv(S_W) @ (m2 - m1)
    w_star /= np.linalg.norm(w_star)

    # Simple difference of means (naive projection)
    w_naive = (m2 - m1) / np.linalg.norm(m2 - m1)

    # Calculate separation ratio J(w)
    def compute_j(w):
        var_between = (w @ (m2 - m1))**2
        var_within = w @ S_W @ w
        return var_between / var_within

    print(f"Fisher LDA J(w*)  = {compute_j(w_star):.5f}")
    print(f"Naive Diff J(w)   = {compute_j(w_naive):.5f}")
    assert compute_j(w_star) > compute_j(w_naive)

if __name__ == "__main__":
    run_fisher_lda_demo()
```
