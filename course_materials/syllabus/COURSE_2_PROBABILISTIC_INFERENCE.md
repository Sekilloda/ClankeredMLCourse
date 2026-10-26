# Course 2: Probabilistic Inference & Graphical Models

**Level:** Advanced Theoretical (Physics Graduate Level)  
**Target Learner:** Physicist with background in Equilibrium Statistical Mechanics, Partition Functions, and Thermodynamics.  
**Pedagogical Objective:** Unify probabilistic graphical models, latent variable estimation, and approximate inference with the mathematics of Gibbs ensembles, Helmholtz free energy, and Hamiltonian phase space mechanics.  
**Corpus Evidence Base:** Grounded in `machinlenin_kb` via Bishop (*PRML*), Murphy (*MLaPP*), Tanaka et al. (*Deep Learning and Physics*), and Goodfellow et al. (*Deep Learning*).

---

## Module 1: Exponential Families, Maximum Entropy, & Information Geometry

### 1.1 Conceptual Framework & Physics Analogy
In equilibrium statistical mechanics, the canonical distribution $p(x) = \frac{1}{Z} e^{-\beta H(x)}$ is the unique distribution that maximizes information entropy subject to an expected energy constraint $\langle H \rangle = E$. All canonical exponential families in ML are maximum entropy distributions under linear expectation constraints. The parameter space possesses a natural Riemannian geometry where the metric tensor is the Fisher Information Matrix:
$$g_{ij}(\boldsymbol{\theta}) = \mathbb{E}_{p(\mathbf{x}|\boldsymbol{\theta})} \left[ \frac{\partial \ln p}{\partial \theta^i} \frac{\partial \ln p}{\partial \theta^j} \right] = -\mathbb{E} \left[ \frac{\partial^2 \ln p}{\partial \theta^i \partial \theta^j} \right]$$

### 1.2 Learning Objectives
1. Define the general canonical exponential family and identify natural parameters, sufficient statistics, and the log-partition function $A(\boldsymbol{\theta})$.
2. Prove that the gradient and Hessian of the log-partition function yield the mean and covariance of sufficient statistics: $\nabla A(\boldsymbol{\theta}) = \mathbb{E}[\mathbf{u}(\mathbf{x})]$ and $\nabla^2 A(\boldsymbol{\theta}) = \text{Cov}[\mathbf{u}(\mathbf{x})]$.
3. Derive the Fisher Information Metric and formulate Amari's Natural Gradient Descent: $\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{F}^{-1} \nabla_{\boldsymbol{\theta}} \mathcal{L}$.

### 1.3 Key Textbook Source Citations
- **Bishop (*PRML*):** Chapter 2.4 (*The Exponential Family*), pp. 113–126. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 9.2 (*The Exponential Family*), pp. 281–290. (`adaptive_computation_and_machine_learning_kevin_p_`)
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 2 (*Statistical Mechanics & Maximum Entropy*), pp. 25–40. (`deep_learning_and_physics_2021`)

---

## Module 2: Markov Random Fields, Gibbs States, & The Ising Equivalence

### 2.1 Conceptual Framework & Physics Analogy
A Markov Random Field (MRF) over undirected graphs with cliques $\mathcal{C}$ factorizes as:
$$p(\mathbf{x}) = \frac{1}{Z} \prod_{C \in \mathcal{C}} \psi_C(\mathbf{x}_C) = \frac{1}{Z} \exp\left( -\sum_{C} E_C(\mathbf{x}_C) \right)$$
By the **Hammersley-Clifford Theorem**, any strictly positive distribution satisfying local Markov conditional independencies is equivalent to a Gibbs-Boltzmann distribution with energy $E(\mathbf{x}) = \sum_C E_C(\mathbf{x}_C)$. The binary pairwise MRF is mathematically identical to the lattice Ising spin model in statistical physics.

### 2.2 Learning Objectives
1. State and prove the Hammersley-Clifford Theorem connecting graph separation to factorized Gibbs energies.
2. Differentiate between directed graphical models (Bayesian Networks, d-separation) and undirected models (Markov Networks).
3. Compute exact partition functions on tree-structured graphs via the Sum-Product Algorithm (Belief Propagation / Transfer Matrix method).

### 2.3 Key Textbook Source Citations
- **Bishop (*PRML*):** Chapter 8.3–8.4 (*Markov Random Fields & Exact Inference / Sum-Product*), pp. 383–418. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 19 (*Undirected Graphical Models / Markov Random Fields*), Chapter 20 (*Exact Inference*), pp. 661–712. (`adaptive_computation_and_machine_learning_kevin_p_`)
- **Goodfellow et al. (*Deep Learning*):** Chapter 16 (*Structured Probabilistic Models for Deep Learning*), pp. 556–585. (`ian_goodfellow_yoshua_bengio_aaron_courville_deep_`)

---

## Module 3: Expectation-Maximization (EM) as Free Energy Coordinate Ascent

### 3.1 Conceptual Framework & Physics Analogy
In physics, calculating equilibrium macrostates involves minimizing the Helmholtz free energy over variational probability distributions. The EM algorithm is not a heuristic two-step recipe; it is exact coordinate ascent on the variational free energy functional:
$$\mathcal{F}(q, \boldsymbol{\theta}) = \sum_{\mathbf{z}} q(\mathbf{z}) \ln \frac{p(\mathbf{x}, \mathbf{z} | \boldsymbol{\theta})}{q(\mathbf{z})} = \ln p(\mathbf{x}|\boldsymbol{\theta}) - \mathbb{D}_{\text{KL}}(q(\mathbf{z}) \parallel p(\mathbf{z}|\mathbf{x}, \boldsymbol{\theta}))$$
- **E-Step:** Maximize $\mathcal{F}$ w.r.t. $q$ while fixing $\boldsymbol{\theta}$ $\implies q^*(\mathbf{z}) = p(\mathbf{z}|\mathbf{x}, \boldsymbol{\theta})$ (sets $\mathbb{D}_{\text{KL}} = 0$).
- **M-Step:** Maximize $\mathcal{F}$ w.r.t. $\boldsymbol{\theta}$ while fixing $q$ $\implies \boldsymbol{\theta}^* = \arg\max_{\boldsymbol{\theta}} \mathbb{E}_{q}[\ln p(\mathbf{x}, \mathbf{z}|\boldsymbol{\theta})]$.

### 3.2 Key Textbook Source Citations
- **Bishop (*PRML*):** Chapter 9.4 (*The EM Algorithm in General & Variational Formulation*), pp. 450–455. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 11.4 (*The EM Algorithm & Variational Bounds*), pp. 364–376. (`adaptive_computation_and_machine_learning_kevin_p_`)

---

## Module 4: Mean-Field Variational Inference & The Evidence Lower Bound (ELBO)

### 4.1 Conceptual Framework & Physics Analogy
When calculating partition functions of strongly coupled spin systems, exact integration is NP-hard. Physicists apply the **mean-field approximation**, replacing fluctuating neighbor interactions with an effective external mean field $q(\mathbf{x}) = \prod_i q_i(x_i)$. In variational inference, this yields coordinate update equations that directly match mean-field self-consistency relations:
$$\ln q_j^*(\mathbf{z}_j) = \mathbb{E}_{i \neq j} [\ln p(\mathbf{x}, \mathbf{z})] + \text{const}$$

### 4.2 Key Textbook Source Citations
- **Bishop (*PRML*):** Chapter 10.1–10.2 (*Variational Inference & Factorized Distributions*), pp. 462–486. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 21.1–21.3 (*Variational Inference / Mean Field*), pp. 731–748. (`adaptive_computation_and_machine_learning_kevin_p_`)
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 4 (*Variational Methods & Free Energy*), pp. 65–82. (`deep_learning_and_physics_2021`)

---

## Module 5: Markov Chain Monte Carlo & Hamiltonian Monte Carlo (HMC)

### 5.1 Conceptual Framework & Physics Analogy
Standard random-walk Metropolis-Hastings suffers from diffusive behavior: exploring distance $R$ takes $O(R^2)$ steps due to random backtracking. **Hamiltonian Monte Carlo (HMC)** solves this by introducing fictitious momentum auxiliary variables $\mathbf{r} \sim \mathcal{N}(\mathbf{0}, \mathbf{M})$ and simulating Hamiltonian dynamical trajectories:
$$H(\mathbf{z}, \mathbf{r}) = U(\mathbf{z}) + K(\mathbf{r}) = -\ln p(\mathbf{z}, \mathbf{x}) + \frac{1}{2} \mathbf{r}^T \mathbf{M}^{-1} \mathbf{r}$$
$$\frac{d\mathbf{z}}{dt} = \frac{\partial H}{\partial \mathbf{r}} = \mathbf{M}^{-1}\mathbf{r}, \quad \frac{d\mathbf{r}}{dt} = -\frac{\partial H}{\partial \mathbf{z}} = \nabla_{\mathbf{z}} \ln p(\mathbf{z}, \mathbf{x})$$
The trajectory preserves phase space volume (Liouville's theorem) and energy ($dH/dt = 0$). Numerical integration is executed using the **symplectic leapfrog algorithm**, which maintains exact reversibility and volume preservation.

### 5.2 Key Textbook Source Citations
- **Bishop (*PRML*):** Chapter 11.1–11.5 (*Sampling Methods & Hybrid/Hamiltonian Monte Carlo*), pp. 523–573. (`bishop_pattern_recognition_and_machine_learning_sp_p0571_000`)
- **Murphy (*MLaPP*):** Chapter 24.1–24.4 (*MCMC & Hamiltonian Monte Carlo*), pp. 837–860. (`adaptive_computation_and_machine_learning_kevin_p_`)
