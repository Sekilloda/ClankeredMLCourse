# Stage 5: Variational Inference & Thermodynamic Free Energy

**Prerequisites:** Stage 0 (Convex Analysis), Stage 4 (Exponential Families, Graphical Models).  
**Primary Corpus Grounding:** Bishop (*PRML*), Murphy (*MLaPP*), Tanaka et al. (*Deep Learning and Physics*), Goodfellow et al. (*Deep Learning*).  
**Core Goal:** Master approximate inference for intractable latent variable models by formulating variational bounds as exact thermodynamic free energy minimization.

---

## Module 5.1: The Expectation-Maximization (EM) Algorithm as Free Energy Coordinate Ascent

### 1. Physical Analogy & Intuitive Anchor
In thermodynamics, finding the equilibrium state of a system with unobserved internal degrees of freedom (e.g. molecular microstates) involves minimizing the Helmholtz free energy functional $F[q] = \langle E \rangle_q - TS[q]$. The **EM algorithm** (Neal & Hinton, 1998) is coordinate ascent on the negative variational free energy functional $\mathcal{F}(q, \boldsymbol{\theta})$: the E-step equilibrates the probability distribution over latent microstates ($q^*(\mathbf{z}) = p(\mathbf{z}|\mathbf{x}, \boldsymbol{\theta})$), while the M-step updates macroscopic parameters $\boldsymbol{\theta}$ to minimize expected energy.

### 2. Step-by-Step Derivation: Exact Free Energy Decomposition
Let $\mathbf{x}$ be observed data and $\mathbf{z}$ be latent variables. The marginal log-likelihood is $\ln p(\mathbf{x} \mid \boldsymbol{\theta}) = \ln \sum_{\mathbf{z}} p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta})$.
1. Introduce an arbitrary variational probability distribution $q(\mathbf{z})$ over latent states:
   $$\ln p(\mathbf{x} \mid \boldsymbol{\theta}) = \ln \sum_{\mathbf{z}} q(\mathbf{z}) \frac{p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta})}{q(\mathbf{z})}$$
2. By Jensen's Inequality (since $\ln$ is strictly concave):
   $$\ln p(\mathbf{x} \mid \boldsymbol{\theta}) \ge \sum_{\mathbf{z}} q(\mathbf{z}) \ln \frac{p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta})}{q(\mathbf{z})} \equiv \mathcal{L}_{\text{ELBO}}(q, \boldsymbol{\theta})$$
3. Expand the bound $\mathcal{L}_{\text{ELBO}}(q, \boldsymbol{\theta})$:
   $$\mathcal{L}_{\text{ELBO}}(q, \boldsymbol{\theta}) = \sum_{\mathbf{z}} q(\mathbf{z}) \ln p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta}) - \sum_{\mathbf{z}} q(\mathbf{z}) \ln q(\mathbf{z}) = \mathbb{E}_q [\ln p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta})] + \mathcal{H}[q]$$
   This is the exact negative of Helmholtz Free Energy: $\mathcal{F}_{\text{Helmholtz}} = \langle E \rangle - T S = -\mathcal{L}_{\text{ELBO}}$ with temperature $T=1$.
4. Deconstruct the difference between true log-likelihood and the lower bound:
   $$\ln p(\mathbf{x} \mid \boldsymbol{\theta}) - \mathcal{L}_{\text{ELBO}}(q, \boldsymbol{\theta}) = \sum_{\mathbf{z}} q(\mathbf{z}) \ln p(\mathbf{x} \mid \boldsymbol{\theta}) - \sum_{\mathbf{z}} q(\mathbf{z}) \ln \frac{p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta})}{q(\mathbf{z})} = \sum_{\mathbf{z}} q(\mathbf{z}) \ln \frac{q(\mathbf{z}) p(\mathbf{x} \mid \boldsymbol{\theta})}{p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta})}$$
   Since $p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta}) / p(\mathbf{x} \mid \boldsymbol{\theta}) = p(\mathbf{z} \mid \mathbf{x}, \boldsymbol{\theta})$:
   $$\ln p(\mathbf{x} \mid \boldsymbol{\theta}) = \mathcal{L}_{\text{ELBO}}(q, \boldsymbol{\theta}) + \mathbb{D}_{\text{KL}}(q(\mathbf{z}) \parallel p(\mathbf{z} \mid \mathbf{x}, \boldsymbol{\theta}))$$
5. **Coordinate Ascent Structure of EM:**
   - **E-Step:** Fix $\boldsymbol{\theta}^{(t)}$ and maximize $\mathcal{L}_{\text{ELBO}}(q, \boldsymbol{\theta}^{(t)})$ w.r.t. $q$.
     Since $\ln p(\mathbf{x} \mid \boldsymbol{\theta}^{(t)})$ is constant w.r.t. $q$, maximizing $\mathcal{L}$ is equivalent to setting $\mathbb{D}_{\text{KL}}(q \parallel p) = 0 \implies q^*(\mathbf{z}) = p(\mathbf{z} \mid \mathbf{x}, \boldsymbol{\theta}^{(t)})$. At this point, the bound is tight: $\mathcal{L}_{\text{ELBO}}(q^*, \boldsymbol{\theta}^{(t)}) = \ln p(\mathbf{x} \mid \boldsymbol{\theta}^{(t)})$.
   - **M-Step:** Fix $q^*(\mathbf{z})$ and maximize $\mathcal{L}_{\text{ELBO}}(q^*, \boldsymbol{\theta})$ w.r.t. $\boldsymbol{\theta}$:
     $$\boldsymbol{\theta}^{(t+1)} = \arg\max_{\boldsymbol{\theta}} \sum_{\mathbf{z}} q^*(\mathbf{z}) \ln p(\mathbf{x}, \mathbf{z} \mid \boldsymbol{\theta}) \equiv \arg\max_{\boldsymbol{\theta}} \mathcal{Q}(\boldsymbol{\theta}, \boldsymbol{\theta}^{(t)})$$
   - This guarantees monotonic increase: $\ln p(\mathbf{x} \mid \boldsymbol{\theta}^{(t+1)}) \ge \mathcal{L}(q^*, \boldsymbol{\theta}^{(t+1)}) \ge \mathcal{L}(q^*, \boldsymbol{\theta}^{(t)}) = \ln p(\mathbf{x} \mid \boldsymbol{\theta}^{(t)})$.

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 9.4 (*The EM Algorithm in General*), pp. 450–455. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 11.4 (*The EM Algorithm & Free Energy*), pp. 364–376. (`adaptive_computation_and_machine_learning_kevin_p_`)

---

## Module 5.2: Mean-Field Variational Inference & Factorized Cavity Approximations

### 1. Physical Analogy & Intuitive Anchor
In the mean-field theory of ferromagnetism (Weiss molecular field), the fluctuating neighbor spins surrounding a site $i$ are replaced by an effective continuous external magnetic field $B_{\text{eff}} = J \sum_j \langle s_j \rangle$. In **Mean-Field Variational Inference**, the true intractable joint posterior $p(\mathbf{z} \mid \mathbf{x})$ is approximated by a completely factorized variational distribution:
$$q(\mathbf{z}) = \prod_{j=1}^M q_j(z_j)$$
Variational optimization yields self-consistent mean-field update equations that directly match the Weiss self-consistency relation $\langle s_i \rangle = \tanh(\beta B_{\text{eff}})$.

### 2. Step-by-Step Derivation: General Mean-Field Coordinate Update Equation
1. Restrict $q(\mathbf{z}) = \prod_j q_j(z_j)$. Substitute into the ELBO:
   $$\mathcal{L}_{\text{ELBO}}(q) = \int \prod_j q_j(z_j) \left[ \ln p(\mathbf{x}, \mathbf{z}) - \sum_k \ln q_k(z_k) \right] d\mathbf{z}$$
2. Isolate the coordinate distribution $q_j(z_j)$ from all other factors $q_{-j} = \prod_{i \neq j} q_i(z_i)$:
   $$\mathcal{L}_{\text{ELBO}}(q_j) = \int q_j(z_j) \left( \int \ln p(\mathbf{x}, \mathbf{z}) \prod_{i \neq j} q_i(z_i) d\mathbf{z}_{-j} \right) dz_j - \int q_j(z_j) \ln q_j(z_j) dz_j + \text{const}$$
3. Define the **effective cavity potential** (expectation over all variables except $z_j$):
   $$\ln \tilde{p}(\mathbf{x}, z_j) \equiv \mathbb{E}_{q_{-j}} [\ln p(\mathbf{x}, \mathbf{z})] = \int \ln p(\mathbf{x}, \mathbf{z}) \prod_{i \neq j} q_i(z_i) d\mathbf{z}_{-j}$$
4. Rewrite $\mathcal{L}_{\text{ELBO}}(q_j)$ in terms of this effective potential:
   $$\mathcal{L}_{\text{ELBO}}(q_j) = \int q_j(z_j) \ln \frac{\tilde{p}(\mathbf{x}, z_j)}{q_j(z_j)} dz_j + \text{const} = -\mathbb{D}_{\text{KL}}(q_j(z_j) \parallel \tilde{p}(\mathbf{x}, z_j)) + \text{const}$$
5. Maximizing w.r.t. $q_j$ sets the KL divergence to zero:
   $$\ln q_j^*(z_j) = \mathbb{E}_{q_{-j}} [\ln p(\mathbf{x}, \mathbf{z})] + \text{const} \implies q_j^*(z_j) = \frac{\exp\left( \mathbb{E}_{q_{-j}} [\ln p(\mathbf{x}, \mathbf{z})] \right)}{\int \exp\left( \mathbb{E}_{q_{-j}} [\ln p(\mathbf{x}, \mathbf{z}')] \right) dz_j'}$$
   This is the universal **Coordinate Ascent Variational Inference (CAVI)** update formula.

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 10.1 (*Variational Inference & Factorized Distributions*), pp. 462–472. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 4.2 (*Mean-Field Approximations & Variational Bounds*), pp. 68–78. (`deep_learning_and_physics_2021`)

---

## Module 5.3: Black-Box Variational Inference & Stochastic Gradient Estimators

### 1. Physical Analogy & Intuitive Anchor
When evaluating energy gradients through a stochastic path integral $\nabla_{\boldsymbol{\phi}} \mathbb{E}_{q_{\boldsymbol{\phi}}}[f(\mathbf{z})]$, moving the gradient operator inside the expectation is non-trivial because the sampling measure itself depends on parameters $\boldsymbol{\phi}$. In physics, this is solved either by response theory (score function estimator) or by coordinate changes that pull the randomness into an invariant background heat bath (the pathwise derivative / reparameterization trick).

### 2. Formal Mathematical Comparison: Score Function vs. Reparameterization
- **Score Function Estimator (REINFORCE / Likelihood Ratio):**
  $$\nabla_{\boldsymbol{\phi}} \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})} [f(\mathbf{z})] = \int f(\mathbf{z}) \nabla_{\boldsymbol{\phi}} q_{\boldsymbol{\phi}}(\mathbf{z}) d\mathbf{z} = \int f(\mathbf{z}) \left( \frac{\nabla_{\boldsymbol{\phi}} q_{\boldsymbol{\phi}}(\mathbf{z})}{q_{\boldsymbol{\phi}}(\mathbf{z})} \right) q_{\boldsymbol{\phi}}(\mathbf{z}) d\mathbf{z} = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})} \left[ f(\mathbf{z}) \nabla_{\boldsymbol{\phi}} \ln q_{\boldsymbol{\phi}}(\mathbf{z}) \right]$$
  *Properties:* Universal (applies to discrete variables), but exhibits massive variance scaling as $O(D)$.
- **Pathwise Reparameterization Estimator (Kingma & Welling, 2013):**
  Express $\mathbf{z} = g_{\boldsymbol{\phi}}(\boldsymbol{\epsilon})$ where $\boldsymbol{\epsilon} \sim p(\boldsymbol{\epsilon})$ has zero parameter dependence:
  $$\nabla_{\boldsymbol{\phi}} \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z})} [f(\mathbf{z})] = \nabla_{\boldsymbol{\phi}} \mathbb{E}_{p(\boldsymbol{\epsilon})} [f(g_{\boldsymbol{\phi}}(\boldsymbol{\epsilon}))] = \mathbb{E}_{p(\boldsymbol{\epsilon})} \left[ \nabla_{\mathbf{z}} f(\mathbf{z}) \cdot \nabla_{\boldsymbol{\phi}} g_{\boldsymbol{\phi}}(\boldsymbol{\epsilon}) \right]$$
  *Properties:* Requires differentiable paths, but exhibits exceptionally low variance, enabling the training of **Variational Autoencoders** (Stage 9).

### 3. Corpus Ingestion Citations
- **Bishop & Bishop (*Deep Learning: Foundations*):** Chapter 15.2 (*Stochastic Gradient Variational Bayes & Reparameterization*), pp. 585–596. (`christopher_m_bishop_hugh_bishop_deep_learning__fo`)
- **Murphy (*MLaPP*):** Chapter 21.4 (*Variational Inference in Non-Conjugate Models*), pp. 750–762. (`adaptive_computation_and_machine_learning_kevin_p_`)
