# Stage 0: Mathematical Substrate & Differential Geometry of Machine Learning

**Prerequisites:** Multivariable Calculus, Linear Algebra, Real Analysis.  
**Primary Corpus Grounding:** Calin (*Deep Learning Architectures - A Mathematical Approach*), *Math-Deep*.  
**Core Goal:** Establish the rigorous measure-theoretic, functional-analytic, and differential-geometric language underpinning modern machine learning, replacing intuitive heuristics with formal mathematical structures.

---

## Module 0.1: Measure Spaces, Radon-Nikodym Derivatives, & Image Measures

### 1. Physical Analogy & Intuitive Anchor
In classical continuous mechanics, mass density $\rho(\mathbf{x})$ is defined such that the mass in a volume $V$ is $M(V) = \int_V \rho(\mathbf{x}) d^3x$. Here, mass is a measure $\nu$, volume is the Lebesgue measure $\mu$, and density $\rho = \frac{d\nu}{d\mu}$ is the **Radon-Nikodym derivative**. In probabilistic ML, probability densities $p(\mathbf{x})$ only exist as Radon-Nikodym derivatives with respect to a base reference measure (typically Lebesgue measure on $\mathbb{R}^D$ or counting measure on discrete sets). When distributions concentrate on lower-dimensional submanifolds (the manifold hypothesis), density with respect to ambient Lebesgue measure becomes singular, explaining why naive likelihood estimation fails in high dimensions.

### 2. Formal Mathematical Specification
- **Measurable Space:** A tuple $(E, \mathcal{E})$ where $E$ is a set and $\mathcal{E} \subseteq \mathcal{P}(E)$ is a $\sigma$-algebra containing $\emptyset$, closed under complements and countable unions.
- **Absolute Continuity:** A measure $\nu$ on $(E, \mathcal{E})$ is absolutely continuous with respect to $\mu$ (denoted $\nu \ll \mu$) if for every $A \in \mathcal{E}$, $\mu(A) = 0 \implies \nu(A) = 0$.
- **Radon-Nikodym Theorem:** Let $\mu$ be a $\sigma$-finite measure on $(E, \mathcal{E})$ and $\nu$ be a measure on $(E, \mathcal{E})$ such that $\nu \ll \mu$. Then there exists a non-negative measurable function $p: E \to [0, \infty)$ such that for all $A \in \mathcal{E}$:
  $$\nu(A) = \int_A p(x) d\mu(x)$$
  The function $p$ is denoted $\frac{d\nu}{d\mu}$ and is unique $\mu$-almost everywhere.

### 3. Step-by-Step Derivation: Image Measures & Pushforward Density
Let $(F, \mathcal{F}, \nu)$ and $(E, \mathcal{E})$ be measurable spaces, and let $h: F \to E$ be a measurable transformation.
1. The **image measure** (pushforward) $\mu = h_* \nu$ on $(E, \mathcal{E})$ is defined by:
   $$\mu(B) = \nu(h^{-1}(B)), \quad \forall B \in \mathcal{E}$$
2. For any non-negative measurable test function $f: E \to \mathbb{R}$:
   $$\int_E f(y) d\mu(y) = \int_E f(y) d(h_* \nu)(y) = \int_F f(h(x)) d\nu(x)$$
3. If $F = E = \mathbb{R}^D$, $\nu$ has density $p_X$ w.r.t. Lebesgue measure, and $h$ is a diffeomorphism (smooth bijection with smooth inverse), let $y = h(x) \iff x = h^{-1}(y)$. By the multi-variable substitution theorem:
   $$\int_E f(y) p_Y(y) dy = \int_F f(h(x)) p_X(x) dx = \int_E f(y) p_X(h^{-1}(y)) \left| \det \mathbf{J}_{h^{-1}}(y) \right| dy$$
4. Since this equality holds for all measurable test functions $f$, the Radon-Nikodym derivative of the pushforward measure w.r.t. Lebesgue measure is:
   $$p_Y(y) = p_X(h^{-1}(y)) \cdot \left| \det \mathbf{J}_{h^{-1}}(y) \right| = p_X(x) \cdot \left| \det \mathbf{J}_h(x) \right|^{-1}$$
   This is the exact governing equation of **Normalizing Flows** (Stage 9).

### 4. Corpus Ingestion Citations
- **Calin (*Deep Learning Architectures*):** Appendix C.5 (*Image Measures*), p. 712; Appendix C.7 (*Radon-Nikodym Theorem*), pp. 712–713; Theorem C.7.1, p. 713. (`springer_series_in_the_data_sciences_ovidiu_calin__p0712_001`, `springer_series_in_the_data_sciences_ovidiu_calin__p0713_000`)

### 5. First-Principles Python Lab: Empirical Pushforward Density Verification
```python
import numpy as np

def verify_pushforward_1d():
    """Verify change-of-variables density for y = h(x) = x^3 + x."""
    # Base density: Standard Gaussian p_X(x)
    p_x = lambda x: (1.0 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x**2)
    h = lambda x: x**3 + x
    dh_dx = lambda x: 3 * x**2 + 1  # Jacobian determinant

    # Sample from base distribution
    N = 1_000_000
    x_samples = np.random.normal(0, 1, size=N)
    y_samples = h(x_samples)

    # Test points in target space
    test_x = 0.8
    test_y = h(test_x)
    
    # Analytical pushforward density p_Y(y) = p_X(x) / |dh/dx|
    analytical_p_y = p_x(test_x) / np.abs(dh_dx(test_x))
    
    # Empirical KDE approximation around test_y with bandwidth eps
    eps = 0.05
    empirical_p_y = np.mean((y_samples > test_y - eps) & (y_samples < test_y + eps)) / (2 * eps)
    
    print(f"Analytical p_Y({test_y:.3f}) = {analytical_p_y:.5f}")
    print(f"Empirical  p_Y({test_y:.3f}) = {empirical_p_y:.5f}")
    assert np.isclose(analytical_p_y, empirical_p_y, rtol=0.05)

if __name__ == "__main__":
    verify_pushforward_1d()
```

### 6. Analytical Homework Derivation
Prove that if $\nu_1 \ll \mu$ and $\nu_2 \ll \mu$ with Radon-Nikodym derivatives $p_1 = \frac{d\nu_1}{d\mu}$ and $p_2 = \frac{d\nu_2}{d\mu}$, then the Kullback-Leibler divergence $\mathbb{D}_{\text{KL}}(\nu_1 \parallel \nu_2)$ is independent of the choice of base measure $\mu$, provided $\nu_1 \ll \nu_2$.

### 7. Diagnostic Edge-Case Question
Suppose data in $\mathbb{R}^3$ lies entirely on the 2D surface of a sphere $S^2$. Does the probability distribution possess a Radon-Nikodym derivative with respect to 3D Lebesgue measure? What happens if you evaluate maximum likelihood using a 3D Gaussian mixture model on this dataset?

---

## Module 0.2: Hilbert Spaces, Dual Topologies, & The Riesz Representation Theorem

### 1. Physical Analogy & Intuitive Anchor
In quantum mechanics (Dirac's bra-ket formalism), every physical state is a ket vector $|\psi\rangle$ in a complex Hilbert space $\mathcal{H}$. A measurement functional that assigns an expectation value $\langle \phi | \psi \rangle$ to any state is a continuous linear functional (a "bra" $\langle \phi |$). The **Riesz Representation Theorem** guarantees an isometric anti-isomorphism between the dual space of bra functionals $\mathcal{H}^*$ and the space of ket vectors $\mathcal{H}$. In machine learning, this property ensures that evaluation functionals in function spaces can be represented as inner products with kernel functions: $f(x) = \langle f, K(\cdot, x) \rangle_{\mathcal{H}}$ (Stage 3).

### 2. Formal Mathematical Specification
- **Hilbert Space:** A vector space $\mathcal{V}$ equipped with an inner product $\langle \cdot, \cdot \rangle$ that is complete in the induced metric $d(u, v) = \|u - v\| = \sqrt{\langle u - v, u - v \rangle}$.
- **Riesz Representation Theorem:** Let $\mathcal{H}$ be a real Hilbert space and let $\mathcal{H}^*$ denote its continuous dual space (the space of bounded linear functionals $L: \mathcal{H} \to \mathbb{R}$). For every $L \in \mathcal{H}^*$, there exists a unique vector $v_L \in \mathcal{H}$ such that:
  $$L(u) = \langle u, v_L \rangle_{\mathcal{H}}, \quad \forall u \in \mathcal{H}$$
  Furthermore, the operator norm satisfies $\|L\|_{\mathcal{H}^*} = \|v_L\|_{\mathcal{H}}$.

### 3. Step-by-Step Derivation: Orthogonal Projection on Closed Subspaces
1. Let $\mathcal{M}$ be a closed linear subspace of $\mathcal{H}$, and let $x \in \mathcal{H} \setminus \mathcal{M}$.
2. Define the distance $d = \inf_{m \in \mathcal{M}} \|x - m\|$.
3. By the Parallelogram Law $\|u + v\|^2 + \|u - v\|^2 = 2\|u\|^2 + 2\|v\|^2$, any minimizing sequence $\{m_k\} \subset \mathcal{M}$ is Cauchy:
   $$\|m_j - m_k\|^2 = 2\|x - m_j\|^2 + 2\|x - m_k\|^2 - 4\left\|x - \frac{m_j + m_k}{2}\right\|^2 \le 2d_j^2 + 2d_k^2 - 4d^2 \to 0$$
4. Since $\mathcal{M}$ is complete, $m_k \to m^* \in \mathcal{M}$, yielding a unique minimizer.
5. For any $y \in \mathcal{M}$ and $t \in \mathbb{R}$, the function $\phi(t) = \|x - (m^* + ty)\|^2 \ge \|x - m^*\|^2$ has a global minimum at $t=0$:
   $$\left. \frac{d\phi}{dt} \right|_{t=0} = -2 \langle x - m^*, y \rangle = 0 \implies \langle x - m^*, y \rangle = 0, \quad \forall y \in \mathcal{M}$$
6. Thus, $x - m^* \in \mathcal{M}^\perp$, decomposing every vector uniquely as $x = \mathcal{P}_{\mathcal{M}} x + \mathcal{P}_{\mathcal{M}^\perp} x$. This is the geometric foundation of least-squares projection and kernel feature extraction.

### 4. Corpus Ingestion Citations
- **Math-Deep:** Chapter 4 (*Hilbert Spaces and Projections*), pp. 110–135. (`math_deeppdf`)
- **Calin (*Deep Learning Architectures*):** Chapter 1.3 (*Functional Spaces and Linear Operators*), pp. 25–40. (`springer_series_in_the_data_sciences_ovidiu_calin_`)

---

## Module 0.3: Differential Geometry on Statistical Manifolds & The Fisher Metric

### 1. Physical Analogy & Intuitive Anchor
In general relativity, spacetime is a curved manifold whose geometry is defined by the metric tensor $g_{\mu\nu}$, determining geodesics (paths of freely falling particles). In machine learning, a parameterized family of probability distributions $\mathcal{S} = \{ p(\mathbf{x}; \boldsymbol{\theta}) \mid \boldsymbol{\theta} \in \Theta \subset \mathbb{R}^D \}$ forms a **statistical manifold**. The Euclidean distance between parameter vectors $\|\boldsymbol{\theta}_1 - \boldsymbol{\theta}_2\|^2$ is coordinate-dependent and statistically meaningless. The intrinsic, coordinate-invariant Riemannian metric on $\mathcal{S}$ is the **Fisher Information Metric** $g_{ij}(\boldsymbol{\theta})$ (Chentsov's Theorem).

### 2. Formal Mathematical Specification
- **Statistical Manifold:** The smooth manifold formed by a regular family of probability densities $p(\mathbf{x}; \boldsymbol{\theta})$.
- **Fisher Metric Tensor:**
  $$g_{ij}(\boldsymbol{\theta}) = \mathbb{E}_{p(\mathbf{x}; \boldsymbol{\theta})} \left[ \frac{\partial \ln p(\mathbf{x}; \boldsymbol{\theta})}{\partial \theta^i} \frac{\partial \ln p(\mathbf{x}; \boldsymbol{\theta})}{\partial \theta^j} \right] = \int_{\mathcal{X}} \frac{\partial \ln p(x; \theta)}{\partial \theta^i} \frac{\partial \ln p(x; \theta)}{\partial \theta^j} p(x; \theta) dx$$
- **Chentsov's Uniqueness Theorem:** Up to an arbitrary scalar multiplier, the Fisher Information Metric is the *unique* Riemannian metric on statistical manifolds that is invariant under sufficient statistics transformations and reparameterizations of the sample space.

### 3. Step-by-Step Derivation: Second-Order Taylor Expansion of KL-Divergence
Let $\boldsymbol{\theta}$ and $\boldsymbol{\theta} + d\boldsymbol{\theta}$ be two infinitesimally close distributions.
1. The Kullback-Leibler divergence is:
   $$\mathbb{D}_{\text{KL}}(p_{\boldsymbol{\theta}} \parallel p_{\boldsymbol{\theta} + d\boldsymbol{\theta}}) = \int p(\mathbf{x}; \boldsymbol{\theta}) \ln \frac{p(\mathbf{x}; \boldsymbol{\theta})}{p(\mathbf{x}; \boldsymbol{\theta} + d\boldsymbol{\theta})} d\mathbf{x} = -\int p(\mathbf{x}; \boldsymbol{\theta}) \ln \frac{p(\mathbf{x}; \boldsymbol{\theta} + d\boldsymbol{\theta})}{p(\mathbf{x}; \boldsymbol{\theta})} d\mathbf{x}$$
2. Expand the logarithm $\ln p(\mathbf{x}; \boldsymbol{\theta} + d\boldsymbol{\theta})$ around $\boldsymbol{\theta}$:
   $$\ln p(\mathbf{x}; \boldsymbol{\theta} + d\boldsymbol{\theta}) = \ln p(\mathbf{x}; \boldsymbol{\theta}) + \sum_i \frac{\partial \ln p}{\partial \theta^i} d\theta^i + \frac{1}{2} \sum_{i,j} \frac{\partial^2 \ln p}{\partial \theta^i \partial \theta^j} d\theta^i d\theta^j + \mathcal{O}(\|d\boldsymbol{\theta}\|^3)$$
3. Substitute the expansion into the divergence:
   $$\mathbb{D}_{\text{KL}}(p_{\boldsymbol{\theta}} \parallel p_{\boldsymbol{\theta} + d\boldsymbol{\theta}}) = -\sum_i \left( \int p \frac{\partial \ln p}{\partial \theta^i} d\mathbf{x} \right) d\theta^i - \frac{1}{2} \sum_{i,j} \left( \int p \frac{\partial^2 \ln p}{\partial \theta^i \partial \theta^j} d\mathbf{x} \right) d\theta^i d\theta^j + \mathcal{O}(\|d\boldsymbol{\theta}\|^3)$$
4. Note that the first term vanishes identically:
   $$\int p(\mathbf{x}; \boldsymbol{\theta}) \frac{\partial \ln p(\mathbf{x}; \boldsymbol{\theta})}{\partial \theta^i} d\mathbf{x} = \int \frac{\partial p(\mathbf{x}; \boldsymbol{\theta})}{\partial \theta^i} d\mathbf{x} = \frac{\partial}{\partial \theta^i} \int p(\mathbf{x}; \boldsymbol{\theta}) d\mathbf{x} = \frac{\partial}{\partial \theta^i}(1) = 0$$
5. By differentiating this identity a second time:
   $$\frac{\partial}{\partial \theta^j} \int \frac{\partial p}{\partial \theta^i} d\mathbf{x} = \int \frac{\partial^2 p}{\partial \theta^i \partial \theta^j} d\mathbf{x} = \int p \left( \frac{\partial^2 \ln p}{\partial \theta^i \partial \theta^j} + \frac{\partial \ln p}{\partial \theta^i} \frac{\partial \ln p}{\partial \theta^j} \right) d\mathbf{x} = 0$$
   $$\implies -\mathbb{E} \left[ \frac{\partial^2 \ln p}{\partial \theta^i \partial \theta^j} \right] = \mathbb{E} \left[ \frac{\partial \ln p}{\partial \theta^i} \frac{\partial \ln p}{\partial \theta^j} \right] = g_{ij}(\boldsymbol{\theta})$$
6. Therefore, the infinitesimal Riemannian line element $ds^2$ on the statistical manifold is exactly twice the KL-divergence:
   $$ds^2 = 2 \mathbb{D}_{\text{KL}}(p_{\boldsymbol{\theta}} \parallel p_{\boldsymbol{\theta} + d\boldsymbol{\theta}}) = \sum_{i,j} g_{ij}(\boldsymbol{\theta}) d\theta^i d\theta^j$$

### 4. Corpus Ingestion Citations
- **Calin (*Deep Learning Architectures*):** Chapter 13 (*Fisher Information Metric & Geodesics*), pp. 480–495; Section 13.2 (*Chentsov Theorem and Riemannian Symmetries*), p. 488. (`springer_series_in_the_data_sciences_ovidiu_calin__p0480_001`, `springer_series_in_the_data_sciences_ovidiu_calin__p0488_000`)

---

## Module 0.4: Symplectic Mechanics & Canonical Phase Space Flows

### 1. Physical Analogy & Intuitive Anchor
Hamiltonian mechanics takes place on a **symplectic manifold** $(M, \omega)$, where $\omega = \sum_i dq^i \wedge dp_i$ is a non-degenerate, closed differential 2-form. By **Liouville's Theorem**, Hamiltonian vector fields preserve the phase space volume form $\Omega = \omega^n / n!$. In machine learning, numerical simulation of sampling dynamics (Hamiltonian Monte Carlo, Stage 6) and accelerated optimization flows (Nesterov momentum, Stage 7) require **symplectic integrators** (such as the Verlet/leapfrog scheme). Standard non-symplectic integrators (Euler, Runge-Kutta) introduce artificial energy drift and volume dissipation, breaking detailed balance.

### 2. Formal Mathematical Specification
- **Symplectic Form:** A differential 2-form $\omega$ on manifold $M$ satisfying $d\omega = 0$ (closed) and $\forall v \in T_x M, \omega(v, w) = 0 \; \forall w \implies v = 0$ (non-degenerate).
- **Hamiltonian Vector Field:** For a smooth Hamiltonian function $H: M \to \mathbb{R}$, the unique vector field $X_H$ satisfying $\iota_{X_H} \omega = dH$. In canonical coordinates $(q, p)$:
  $$\dot{q}^i = \frac{\partial H}{\partial p_i}, \quad \dot{p}_i = -\frac{\partial H}{\partial q^i}$$
- **Liouville's Theorem:** Let $\phi_t$ denote the Hamiltonian flow generated by $X_H$. Then the Lie derivative $\mathcal{L}_{X_H} \omega = 0$, implying $\det \left( \frac{\partial \phi_t(q, p)}{\partial (q, p)} \right) = 1$.

### 3. Step-by-Step Derivation: Symplectic Leapfrog / Störmer-Verlet Scheme
Consider $H(q, p) = \frac{1}{2} p^T M^{-1} p + V(q)$.
1. Split the Hamiltonian into kinetic $K(p) = \frac{1}{2} p^T M^{-1} p$ and potential $V(q)$.
2. The exact flow $\phi_t^V$ updates momentum only: $(q, p) \mapsto (q, p - t \nabla V(q))$.
3. The exact flow $\phi_t^K$ updates position only: $(q, p) \mapsto (q + t M^{-1} p, p)$.
4. The symmetric Strang/leapfrog composition for step size $\epsilon$ is:
   $$\Psi_\epsilon = \phi_{\epsilon/2}^V \circ \phi_\epsilon^K \circ \phi_{\epsilon/2}^V$$
5. In explicit update equations:
   $$p\left(t + \frac{\epsilon}{2}\right) = p(t) - \frac{\epsilon}{2} \nabla V(q(t))$$
   $$q(t + \epsilon) = q(t) + \epsilon M^{-1} p\left(t + \frac{\epsilon}{2}\right)$$
   $$p(t + \epsilon) = p\left(t + \frac{\epsilon}{2}\right) - \frac{\epsilon}{2} \nabla V(q(t + \epsilon))$$
6. Each sub-step is a shear mapping with Jacobian determinant equal to 1. Thus $\det(\mathbf{J}_{\Psi_\epsilon}) = 1$ identically, preserving phase volume exactly for all step sizes $\epsilon$.

### 4. Corpus Ingestion Citations
- **Calin (*Deep Learning Architectures*):** Chapter 7 (*Hamiltonian Mechanics and Optimal Control*), pp. 240–265. (`springer_series_in_the_data_sciences_ovidiu_calin_`)
- **Bishop (*PRML*):** Chapter 11.5 (*Hybrid Monte Carlo and Leapfrog Integration*), pp. 570–573. (`bishop_pattern_recognition_and_machine_learning_sp_p0571_000`)

---

## Module 0.5: Convex Analysis & Fenchel-Legendre Duality

### 1. Physical Analogy & Intuitive Anchor
In thermodynamics, transitioning between thermodynamic potentials (e.g., from Internal Energy $U(S, V)$ to Helmholtz Free Energy $F(T, V) = U - TS$, or to Enthalpy $H(S, P) = U + PV$) is executed via the **Legendre transform**. In machine learning, the Fenchel-Legendre dual of a loss or regularizer generates the dual optimization problem, connects maximum likelihood to maximum entropy, and transforms margin constraints into dual support vectors.

### 2. Formal Mathematical Specification
- **Convex Conjugate (Fenchel Transform):** For a function $f: \mathbb{R}^D \to (-\infty, \infty]$, its convex conjugate $f^*: \mathbb{R}^D \to (-\infty, \infty]$ is:
  $$f^*(y) = \sup_{x \in \text{dom}(f)} \left( \langle y, x \rangle - f(x) \right)$$
- **Fenchel-Young Inequality:** For any $x, y$: $\langle y, x \rangle \le f(x) + f^*(y)$, with equality if and only if $y \in \partial f(x)$ (the subdifferential of $f$ at $x$).
- **Biconjugation:** If $f$ is closed and convex, $f^{**} = f$.

### 3. Step-by-Step Derivation: Conjugate of Negative Shannon Entropy
1. Let $f(p) = \sum_{i=1}^K p_i \ln p_i$ on the probability simplex $\Delta^K = \{ p \in \mathbb{R}^K \mid p_i \ge 0, \sum_i p_i = 1 \}$.
2. The conjugate is:
   $$f^*(y) = \sup_{p \in \Delta^K} \left( \sum_{i=1}^K y_i p_i - \sum_{i=1}^K p_i \ln p_i \right)$$
3. Formulate the Lagrangian with constraint $\sum_i p_i = 1$:
   $$\mathcal{L}(p, \lambda) = \sum_{i=1}^K y_i p_i - \sum_{i=1}^K p_i \ln p_i - \lambda \left( \sum_{i=1}^K p_i - 1 \right)$$
4. Set $\frac{\partial \mathcal{L}}{\partial p_i} = y_i - \ln p_i - 1 - \lambda = 0 \implies p_i = e^{y_i - 1 - \lambda}$.
5. Enforce $\sum_i p_i = 1 \implies e^{1+\lambda} = \sum_{i=1}^K e^{y_i} \implies p_i^* = \frac{e^{y_i}}{\sum_j e^{y_j}}$ (**Softmax Operator**).
6. Substitute $p^*$ back into the objective:
   $$f^*(y) = \sum_i y_i \frac{e^{y_i}}{\sum_j e^{y_j}} - \sum_i \frac{e^{y_i}}{\sum_j e^{y_j}} \left( y_i - \ln \sum_j e^{y_j} \right) = \ln \sum_{j=1}^K e^{y_j} \quad (\textbf{LogSumExp})$$
   Thus, the LogSumExp function (the log-partition function of categorical models) is the exact Fenchel-Legendre dual of negative Shannon entropy.

### 4. Corpus Ingestion Citations
- **Math-Deep:** Chapter 50 (*Introduction to Nonlinear Optimization and Dual Conjugates*), pp. 1778–1790. (`math_deeppdf_p1781_000`)
- **Bishop (*PRML*):** Appendix E (*Lagrange Multipliers & Conjugates*), pp. 707–710. (`bishop_pattern_recognition_and_machine_learning_sp`)
