# Stage 3: Reproducing Kernel Hilbert Spaces & Non-Parametric Modeling

**Prerequisites:** Stage 0 (Hilbert Spaces, Riesz Representation), Stage 1 (KKT Duality, Convex Optimization).  
**Primary Corpus Grounding:** Mohri et al. (*Foundations of Machine Learning*), Bishop (*PRML*), *Math-Deep*, Hastie et al. (*ESL*).  
**Core Goal:** Master non-parametric function estimation, infinite-dimensional feature spaces, and Gaussian processes through the functional analysis of Reproducing Kernel Hilbert Spaces (RKHS).

---

## Module 3.1: Positive Definite Kernels & Mercer's Spectral Representation

### 1. Physical Analogy & Intuitive Anchor
In quantum mechanics, a Hamiltonian operator $\hat{H}$ has a spectral decomposition into orthonormal energy eigenstates: $\hat{H} = \sum_n E_n | \psi_n \rangle \langle \psi_n |$, and the propagator $K(x, x') = \langle x | e^{-i\hat{H}t/\hbar} | x' \rangle$ acts as an integral kernel propagating wavefunctions through space: $\psi(x, t) = \int K(x, x') \psi(x', 0) dx'$. In machine learning, a Mercer kernel $K(x, x')$ is an infinite-dimensional generalization of a positive semi-definite matrix, decomposing into an infinite sum of orthonormal eigenfunctions.

### 2. Formal Mathematical Specification
- **Positive Definite Kernel:** A symmetric function $K: \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is positive definite if for any $m \in \mathbb{N}$, any $x_1, \dots, x_m \in \mathcal{X}$, and any $c_1, \dots, c_m \in \mathbb{R}$:
  $$\sum_{i=1}^m \sum_{j=1}^m c_i c_j K(x_i, x_j) \ge 0$$
- **Mercer's Theorem:** Let $\mathcal{X} \subset \mathbb{R}^D$ be compact and let $K \in L^2(\mathcal{X} \times \mathcal{X})$ be a continuous, symmetric, positive definite kernel. Consider the linear integral operator $T_K: L^2(\mathcal{X}) \to L^2(\mathcal{X})$:
  $$(T_K f)(x) = \int_{\mathcal{X}} K(x, x') f(x') dx'$$
  Then there exists an orthonormal basis of $L^2(\mathcal{X})$ consisting of continuous eigenfunctions $\{\psi_n\}_{n=1}^\infty$ with non-negative eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge 0$ such that $K$ admits the uniformly and absolutely convergent spectral expansion:
  $$K(x, x') = \sum_{n=1}^\infty \lambda_n \psi_n(x) \psi_n(x')$$

### 3. Corpus Ingestion Citations
- **Mohri et al. (*Foundations of ML*):** Chapter 5.1–5.2 (*Kernel Methods and Mercer's Theorem*), pp. 103–115. (`mohri_mehryar_afshin_rostamizadeh_and_ameet_talwal`)
- **Math-Deep:** Chapter 14 (*Positive Definite Kernels & Hilbert Spaces*), pp. 450–475. (`math_deeppdf`)

---

## Module 3.2: The Moore-Aronszajn Construction of RKHS & The Reproducing Property

### 1. Physical Analogy & Intuitive Anchor
In Dirac delta distribution calculus, the delta function satisfies the sifting/reproducing property: $f(x) = \int f(x') \delta(x - x') dx'$. However, $\delta(x - x')$ is not a square-integrable function in $L^2$. A Reproducing Kernel Hilbert Space (RKHS) is a refined subspace of well-behaved functions where evaluation at a point $x$ is not a singular distribution, but a bounded, continuous linear functional represented by a smooth kernel $K(\cdot, x)$.

### 2. Formal Mathematical Specification
- **Reproducing Kernel Hilbert Space (RKHS):** A Hilbert space $\mathcal{H}$ of functions on $\mathcal{X}$ where for every $x \in \mathcal{X}$, the point-evaluation functional $L_x: \mathcal{H} \to \mathbb{R}$ defined by $L_x(f) = f(x)$ is continuous (bounded):
  $$|f(x)| \le C_x \|f\|_{\mathcal{H}}, \quad \forall f \in \mathcal{H}$$
- **Riesz Representation in RKHS:** By the Riesz Representation Theorem (Module 0.2), for each $x \in \mathcal{X}$ there exists a unique function $K_x = K(\cdot, x) \in \mathcal{H}$ such that:
  $$f(x) = \langle f, K(\cdot, x) \rangle_{\mathcal{H}}, \quad \forall f \in \mathcal{H} \quad (\textbf{Reproducing Property})$$
- **Moore-Aronszajn Theorem:** For every positive definite kernel $K$ on $\mathcal{X} \times \mathcal{X}$, there exists a *unique* Hilbert space of functions $\mathcal{H}_K$ on $\mathcal{X}$ having $K$ as its reproducing kernel.

### 3. Step-by-Step Derivation: Construction of the Canonical Feature Map & Inner Product
1. Define the linear span of kernel functions:
   $$\mathcal{H}_0 = \left\{ f(\cdot) = \sum_{i=1}^m \alpha_i K(\cdot, x_i) \;\middle|\; m \in \mathbb{N}, \alpha_i \in \mathbb{R}, x_i \in \mathcal{X} \right\}$$
2. For $f = \sum_{i=1}^m \alpha_i K(\cdot, x_i)$ and $g = \sum_{j=1}^n \beta_j K(\cdot, z_j)$, define the candidate inner product:
   $$\langle f, g \rangle_{\mathcal{H}_0} = \sum_{i=1}^m \sum_{j=1}^n \alpha_i \beta_j K(x_i, z_j)$$
3. **Verify the Reproducing Property:**
   $$\langle f, K(\cdot, x) \rangle_{\mathcal{H}_0} = \sum_{i=1}^m \alpha_i K(x_i, x) = f(x)$$
4. **Positive Definiteness:**
   $$\|f\|_{\mathcal{H}_0}^2 = \sum_{i,j} \alpha_i \alpha_j K(x_i, x_j) \ge 0$$
   If $\|f\|_{\mathcal{H}_0} = 0$, then for any $x \in \mathcal{X}$: $|f(x)| = |\langle f, K(\cdot, x) \rangle_{\mathcal{H}_0}| \le \|f\|_{\mathcal{H}_0} \|K(\cdot, x)\|_{\mathcal{H}_0} = 0$, so $f \equiv 0$.
5. Completing $\mathcal{H}_0$ with respect to the induced norm yields the unique RKHS $\mathcal{H}_K$. The canonical feature mapping $\Phi: \mathcal{X} \to \mathcal{H}_K$ is $\Phi(x) = K(\cdot, x)$, satisfying:
   $$\langle \Phi(x), \Phi(x') \rangle_{\mathcal{H}_K} = \langle K(\cdot, x), K(\cdot, x') \rangle_{\mathcal{H}_K} = K(x, x')$$

### 4. Corpus Ingestion Citations
- **Mohri et al. (*Foundations of ML*):** Chapter 5.3 (*Reproducing Kernel Hilbert Spaces*), pp. 115–124. (`mohri_mehryar_afshin_rostamizadeh_and_ameet_talwal`)
- **Bishop (*PRML*):** Chapter 6.1 (*Dual Representations and Kernel Functions*), pp. 291–299. (`bishop_pattern_recognition_and_machine_learning_sp`)

---

## Module 3.3: Support Vector Machines in Dual Wolfe Form & Soft Margins

### 1. Physical Analogy & Intuitive Anchor
An SVM places two rigid boundary plates parallel to each other, pushing inward against the data points. Points lying outside the margins exert zero pressure ($\alpha_i = 0$). Only the data points in direct contact with the plates or penetrating inside (support vectors) compress the boundary, exerting reaction forces $\alpha_i > 0$. The total energy stored in the boundary plates is the dual Wolfe quadratic form.

### 2. Step-by-Step Derivation: From Primal Lagrangian to Dual Quadratic Program
1. **Primal Soft-Margin Problem:**
   $$\min_{\mathbf{w} \in \mathcal{H}, b \in \mathbb{R}, \boldsymbol{\xi} \in \mathbb{R}^N} \frac{1}{2} \|\mathbf{w}\|_{\mathcal{H}}^2 + C \sum_{n=1}^N \xi_n \quad \text{s.t.} \quad y_n (\langle \mathbf{w}, \Phi(\mathbf{x}_n) \rangle + b) \ge 1 - \xi_n, \quad \xi_n \ge 0$$
2. **Lagrangian with Multipliers $\alpha_n \ge 0, \mu_n \ge 0$:**
   $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\xi}, \boldsymbol{\alpha}, \boldsymbol{\mu}) = \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{n=1}^N \xi_n - \sum_{n=1}^N \alpha_n \left[ y_n (\langle \mathbf{w}, \Phi(\mathbf{x}_n) \rangle + b) - 1 + \xi_n \right] - \sum_{n=1}^N \mu_n \xi_n$$
3. **Stationarity Conditions:**
   - $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{w} - \sum_{n=1}^N \alpha_n y_n \Phi(\mathbf{x}_n) = \mathbf{0} \implies \mathbf{w} = \sum_{n=1}^N \alpha_n y_n \Phi(\mathbf{x}_n)$.
   - $\frac{\partial \mathcal{L}}{\partial b} = -\sum_{n=1}^N \alpha_n y_n = 0 \implies \sum_{n=1}^N \alpha_n y_n = 0$.
   - $\frac{\partial \mathcal{L}}{\partial \xi_n} = C - \alpha_n - \mu_n = 0 \implies \alpha_n + \mu_n = C$. Since $\mu_n \ge 0$, this establishes the **box constraint**: $0 \le \alpha_n \le C$.
4. **Substitute Stationarity back into $\mathcal{L}$:**
   $$\mathcal{L} = \frac{1}{2} \left\| \sum_{n=1}^N \alpha_n y_n \Phi(\mathbf{x}_n) \right\|^2 - \sum_{n, m} \alpha_n \alpha_m y_n y_m K(\mathbf{x}_n, \mathbf{x}_m) - b \underbrace{\sum_n \alpha_n y_n}_{0} + \sum_n \alpha_n + \sum_n \underbrace{(C - \alpha_n - \mu_n)}_{0} \xi_n$$
5. **Dual Wolfe Quadratic Program:**
   $$\max_{\boldsymbol{\alpha} \in \mathbb{R}^N} \sum_{n=1}^N \alpha_n - \frac{1}{2} \sum_{n=1}^N \sum_{m=1}^N \alpha_n \alpha_m y_n y_m K(\mathbf{x}_n, \mathbf{x}_m) \quad \text{s.t.} \quad 0 \le \alpha_n \le C, \quad \sum_{n=1}^N \alpha_n y_n = 0$$
6. **Decision Function:**
   $$f(\mathbf{x}) = \text{sign}(\langle \mathbf{w}, \Phi(\mathbf{x}) \rangle + b) = \text{sign}\left( \sum_{n \in \text{SV}} \alpha_n y_n K(\mathbf{x}_n, \mathbf{x}) + b \right)$$

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 7.1 (*Maximum Margin Classifiers*), pp. 325–339. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Hastie et al. (*ESL*):** Chapter 12.2–12.3 (*Support Vector Classifiers and Machines*), pp. 417–426. (`trevor_hastie_robert_tibshirani_jerome_friedman_th`)

---

## Module 3.4: The Representer Theorem & Kernel Ridge Regression

### 1. Physical Analogy & Intuitive Anchor
In electromagnetic boundary value problems, the electric potential $\Phi(\mathbf{r})$ outside conductor surfaces is entirely determined by surface charge distributions $\sigma(\mathbf{r}_i)$ located at the boundaries. Similarly, in an infinite-dimensional RKHS $\mathcal{H}_K$, the minimizer of any regularized empirical risk problem lies strictly in the finite-dimensional span of the data points: $\hat{f} = \sum_{i=1}^N \alpha_i K(\cdot, \mathbf{x}_i)$ (**The Representer Theorem**).

### 2. Formal Mathematical Specification
- **Representer Theorem (Schölkopf, Herbrich, Smola, 2001):** Let $\Omega: [0, \infty) \to \mathbb{R}$ be a strictly monotonically increasing function, and let $L: (\mathcal{X} \times \mathcal{Y} \times \mathbb{R})^N \to \mathbb{R} \cup \{\infty\}$ be an arbitrary loss function. Consider the variational problem:
  $$\min_{f \in \mathcal{H}_K} L(y_1, f(x_1), \dots, y_N, f(x_N)) + \Omega(\|f\|_{\mathcal{H}_K})$$
  Then any minimizer $\hat{f}$ admits a representation of the form:
  $$\hat{f}(x) = \sum_{i=1}^N \alpha_i K(x, x_i), \quad \text{for some } \alpha_1, \dots, \alpha_N \in \mathbb{R}$$

### 3. Step-by-Step Derivation: Geometric Proof via Orthogonal Subspace Projection
1. Let $\mathcal{S} = \text{span}\{ K(\cdot, x_1), \dots, K(\cdot, x_N) \} \subset \mathcal{H}_K$. $\mathcal{S}$ is a finite-dimensional (hence closed) linear subspace.
2. Decompose any $f \in \mathcal{H}_K$ into parallel and orthogonal components (Module 0.2): $f = f_{\parallel} + f_{\perp}$, where $f_{\parallel} \in \mathcal{S}$ and $f_{\perp} \in \mathcal{S}^\perp$.
3. For any training point $x_i \in \{x_1, \dots, x_N\}$:
   $$f(x_i) = \langle f, K(\cdot, x_i) \rangle_{\mathcal{H}_K} = \langle f_{\parallel} + f_{\perp}, K(\cdot, x_i) \rangle = \langle f_{\parallel}, K(\cdot, x_i) \rangle + \underbrace{\langle f_{\perp}, K(\cdot, x_i) \rangle}_{0} = f_{\parallel}(x_i)$$
4. The loss function depends solely on $f(x_i)$, so:
   $$L(y_1, f(x_1), \dots, y_N, f(x_N)) = L(y_1, f_{\parallel}(x_1), \dots, y_N, f_{\parallel}(x_N))$$
   The empirical loss is completely invariant to the orthogonal component $f_{\perp}$.
5. Now evaluate the regularizer: by the Pythagorean theorem in Hilbert spaces:
   $$\|f\|_{\mathcal{H}_K}^2 = \|f_{\parallel} + f_{\perp}\|_{\mathcal{H}_K}^2 = \|f_{\parallel}\|_{\mathcal{H}_K}^2 + \|f_{\perp}\|_{\mathcal{H}_K}^2 \ge \|f_{\parallel}\|_{\mathcal{H}_K}^2$$
6. Since $\Omega$ is strictly monotonically increasing: $\Omega(\|f\|) \ge \Omega(\|f_{\parallel}\|)$, with strict equality if and only if $\|f_{\perp}\| = 0 \implies f_{\perp} \equiv 0$.
7. Therefore, the optimal solution must satisfy $f = f_{\parallel} \in \mathcal{S} \implies \hat{f}(x) = \sum_{i=1}^N \alpha_i K(x, x_i)$.
8. **Kernel Ridge Regression Closed Form:**
   Substituting $f(x) = \sum_i \alpha_i K(x, x_i)$ into $\frac{1}{2} \|\mathbf{y} - \mathbf{K}\boldsymbol{\alpha}\|_2^2 + \frac{\lambda}{2} \boldsymbol{\alpha}^T \mathbf{K} \boldsymbol{\alpha}$:
   $$\boldsymbol{\alpha}^* = (\mathbf{K} + \lambda \mathbf{I})^{-1} \mathbf{y}$$

### 4. Corpus Ingestion Citations
- **Mohri et al. (*Foundations of ML*):** Chapter 5.4 (*The Representer Theorem*), pp. 124–130. (`mohri_mehryar_afshin_rostamizadeh_and_ameet_talwal`)
- **Bishop (*PRML*):** Chapter 6.1 (*Dual Representations and Kernel Ridge Regression*), pp. 293–299. (`bishop_pattern_recognition_and_machine_learning_sp`)

---

## Module 3.5: Gaussian Processes as Non-Parametric Priors over Function Spaces

### 1. Physical Analogy & Intuitive Anchor
A classical string vibrating under thermal fluctuations has a displacement field $u(x)$ governed by a continuous Gaussian random field (the functional analog of an infinite collection of coupled harmonic oscillators). In machine learning, a **Gaussian Process (GP)** places a prior directly over the infinite-dimensional function space $f \sim \mathcal{GP}(m(x), K(x, x'))$. Conditioning on training data yields exact Bayesian posterior predictions without parameterizing weights.

### 2. Step-by-Step Derivation: Joint Gaussian Conditioning & Predictive Distribution
1. Let $f(\mathbf{x}) \sim \mathcal{GP}(0, K(\mathbf{x}, \mathbf{x}'))$. Training targets are $\mathbf{y} = \mathbf{f} + \boldsymbol{\epsilon}$, with $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 \mathbf{I})$.
2. For test inputs $\mathbf{X}_*$, the joint distribution of observed training targets $\mathbf{y}$ and latent test function values $\mathbf{f}_*$ is Gaussian:
   $$\begin{bmatrix} \mathbf{y} \\ \mathbf{f}_* \end{bmatrix} \sim \mathcal{N}\left( \mathbf{0}, \begin{bmatrix} \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2 \mathbf{I} & \mathbf{K}(\mathbf{X}, \mathbf{X}_*) \\ \mathbf{K}(\mathbf{X}_*, \mathbf{X}) & \mathbf{K}(\mathbf{X}_*, \mathbf{X}_*) \end{bmatrix} \right)$$
3. Applying the Gaussian Conditioning Theorem:
   $$\mathbf{f}_* \mid \mathbf{X}, \mathbf{y}, \mathbf{X}_* \sim \mathcal{N}(\boldsymbol{\mu}_*, \boldsymbol{\Sigma}_*)$$
   $$\boldsymbol{\mu}_* = \mathbf{K}(\mathbf{X}_*, \mathbf{X}) \left[ \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2 \mathbf{I} \right]^{-1} \mathbf{y}$$
   $$\boldsymbol{\Sigma}_* = \mathbf{K}(\mathbf{X}_*, \mathbf{X}_*) - \mathbf{K}(\mathbf{X}_*, \mathbf{X}) \left[ \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_n^2 \mathbf{I} \right]^{-1} \mathbf{K}(\mathbf{X}, \mathbf{X}_*)$$
4. Notice that the posterior mean $\boldsymbol{\mu}_*(x_*) = \sum_{i=1}^N \alpha_i K(x_*, x_i)$ with $\boldsymbol{\alpha} = (\mathbf{K} + \sigma_n^2 \mathbf{I})^{-1}\mathbf{y}$ matches the Kernel Ridge Regression solution, while $\boldsymbol{\Sigma}_*$ quantifies exact epistemic uncertainty.

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 6.4 (*Gaussian Processes*), pp. 303–319. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 15 (*Gaussian Processes*), pp. 515–548. (`adaptive_computation_and_machine_learning_kevin_p_`)
