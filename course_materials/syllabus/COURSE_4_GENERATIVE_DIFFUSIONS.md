# Course 4: Non-Equilibrium Generative Modeling (Diffusions)

**Level:** Research / Advanced Graduate (Physics Graduate Level)  
**Target Learner:** Physicist with background in Non-Equilibrium Statistical Mechanics, Stochastic Processes, Brownian Motion, and Langevin Equations.  
**Pedagogical Objective:** Formulate modern generative modeling (Score-Based Diffusion Models, Normalizing Flows, and VAEs) as non-equilibrium stochastic processes, time-reversed stochastic differential equations (SDEs), and probability conservation laws.  
**Corpus Evidence Base:** Grounded in `machinlenin_kb` via Tanaka et al. (*Deep Learning and Physics*), Prince (*Understanding Deep Learning*), Goodfellow et al. (*Deep Learning*), and ArXiv Foundation Reviews.

---

## Module 1: Energy-Based Models (EBMs) & Contrastive Divergence

### 1.1 Conceptual Framework & Physics Analogy
An Energy-Based Model specifies a density via an unnormalized scalar energy function $E_{\boldsymbol{\theta}}(\mathbf{x})$:
$$p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}}{Z(\boldsymbol{\theta})}, \quad Z(\boldsymbol{\theta}) = \int e^{-E_{\boldsymbol{\theta}}(\mathbf{x})} d\mathbf{x}$$
The log-likelihood gradient reveals the physical competition between the **clamped data phase** (positive phase) and the **free thermodynamic equilibrium phase** (negative phase):
$$\nabla_{\boldsymbol{\theta}} \ln p_{\boldsymbol{\theta}}(\mathbf{x}) = -\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x}) + \mathbb{E}_{p_{\boldsymbol{\theta}}} \left[ \nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x}') \right]$$
Because computing the negative phase expectation requires sampling from the intractable thermal state, **Contrastive Divergence (CD)** runs short MCMC chains initialized at data points, mirroring non-equilibrium thermodynamic quenching.

### 1.2 Textbook Source Citations
- **Goodfellow et al. (*Deep Learning*):** Chapter 18 (*Confronting the Partition Function*), pp. 605–630. (`ian_goodfellow_yoshua_bengio_aaron_courville_deep_`)
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 5 (*Restricted Boltzmann Machines and Spin Glasses*), pp. 85–110. (`deep_learning_and_physics_2021`)

---

## Module 2: Variational Autoencoders & The Reparameterization Gradient

### 2.1 Conceptual Framework & Physics Analogy
In classical statistical physics, computing observables over continuous fluctuating fields requires path integrals. When optimizing the variational lower bound (ELBO):
$$\mathcal{L}_{\text{ELBO}}(\boldsymbol{\theta}, \boldsymbol{\phi}; \mathbf{x}) = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})} \left[ \ln p_{\boldsymbol{\theta}}(\mathbf{x}|\mathbf{z}) \right] - \mathbb{D}_{\text{KL}}\left( q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x}) \parallel p(\mathbf{z}) \right)$$
Backpropagating through the stochastic sampling expectation $\mathbf{z} \sim q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})$ creates high-variance gradient estimators. The **reparameterization trick** rewrites the stochastic variable as a deterministic coordinate transformation driven by invariant noise:
$$\mathbf{z} = \mathbf{g}_{\boldsymbol{\phi}}(\mathbf{x}, \boldsymbol{\epsilon}) = \boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x}) + \boldsymbol{\sigma}_{\boldsymbol{\phi}}(\mathbf{x}) \odot \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
This allows reverse-mode differentiation directly through the expectation, mirroring pathwise derivatives in stochastic calculus.

### 2.2 Textbook Source Citations
- **Bishop & Bishop (*Deep Learning: Foundations*):** Chapter 15 (*Variational Autoencoders*), pp. 580–615. (`christopher_m_bishop_hugh_bishop_deep_learning__fo`)
- **Prince (*Understanding Deep Learning*):** Chapter 17 (*Variational Autoencoders*), pp. 310–335. (`understanding_deep_learning_simon_pricepdf`)

---

## Module 3: Normalizing Flows & Change-of-Variables Conservation Laws

### 3.1 Conceptual Framework & Physics Analogy
In fluid mechanics, the continuity equation $\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{v}) = 0$ guarantees mass conservation under coordinate transformations. In **Normalizing Flows**, a complex probability density is constructed by pushing forward a simple base measure $p_0(\mathbf{z})$ through a chain of invertible diffeomorphisms $\mathbf{x} = \mathbf{f}_K \circ \dots \circ \mathbf{f}_1(\mathbf{z})$:
$$p_X(\mathbf{x}) = p_Z(\mathbf{f}^{-1}(\mathbf{x})) \cdot \left| \det \mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x}) \right| = p_Z(\mathbf{z}) \cdot \left| \det \mathbf{J}_{\mathbf{f}}(\mathbf{z}) \right|^{-1}$$
Architectures like RealNVP utilize triangular Jacobian matrices where the determinant evaluates in $O(D)$ time as the product of diagonal elements, maintaining exact tractability.

### 3.2 Textbook Source Citations
- **Prince (*Understanding Deep Learning*):** Chapter 16 (*Normalizing Flows*), pp. 280–308. (`understanding_deep_learning_simon_pricepdf`)
- **Calin (*Deep Learning Architectures*):** Chapter 6 (*Diffeomorphisms & Manifold Volumes*), pp. 180–210. (`springer_series_in_the_data_sciences_ovidiu_calin_`)

---

## Module 4: Langevin Dynamics & Denoising Score Matching

### 4.1 Conceptual Framework & Physics Analogy
Brownian motion of a colloidal particle in a potential $V(\mathbf{x})$ is governed by the **overdamped Langevin equation**:
$$d\mathbf{x}_t = -\nabla V(\mathbf{x}_t) dt + \sqrt{2D} d\mathbf{W}_t$$
Its stationary equilibrium distribution is the Boltzmann distribution $p(\mathbf{x}) \propto e^{-V(\mathbf{x})/D}$. The drift force $-\nabla V(\mathbf{x}) = D \nabla_{\mathbf{x}} \ln p(\mathbf{x})$ is called the **Stein score function**. In **Score Matching**, a neural network $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})$ is trained to approximate this gradient without evaluating the intractable normalizing constant $Z$:
$$\mathcal{L}_{\text{DSM}}(\boldsymbol{\theta}) = \mathbb{E}_{q(\mathbf{x}_0) q(\mathbf{x}_t | \mathbf{x}_0)} \left[ \left\| \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) - \nabla_{\mathbf{x}_t} \ln q(\mathbf{x}_t | \mathbf{x}_0) \right\|_2^2 \right]$$

### 4.2 Textbook Source Citations
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 6 (*Langevin Dynamics & Score Matching*), pp. 120–145. (`deep_learning_and_physics_2021`)
- **Prince (*Understanding Deep Learning*):** Chapter 18 (*Diffusion Models*), pp. 340–375. (`understanding_deep_learning_simon_pricepdf`)

---

## Module 5: Continuous Diffusion SDEs & The Reverse-Time Fokker-Planck Equation

### 5.1 Conceptual Framework & Physics Analogy
Consider the forward stochastic process adding continuous Gaussian noise to data:
$$d\mathbf{x} = \mathbf{f}(\mathbf{x}, t) dt + g(t) d\mathbf{w}$$
The density evolution $\rho(\mathbf{x}, t)$ obeys the **Fokker-Planck (forward Kolmogorov) equation**:
$$\frac{\partial \rho}{\partial t} = -\nabla_{\mathbf{x}} \cdot (\mathbf{f} \rho) + \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}}^2 \rho$$
By Anderson's Time-Reversal Theorem (1982), the reverse-time process running from pure Gaussian noise at $t=T$ back to data at $t=0$ is also a diffusion process running backwards in time:
$$d\mathbf{x} = \left[ \mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}} \ln p_t(\mathbf{x}) \right] dt + g(t) d\bar{\mathbf{w}}$$
Generating data is physically equivalent to running entropy production in reverse by supplying the learned thermodynamic force $\nabla_{\mathbf{x}} \ln p_t(\mathbf{x})$. Furthermore, there exists a deterministic **Probability Flow ODE** sharing identical marginal trajectories:
$$\frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}} \ln p_t(\mathbf{x})$$

### 5.2 Textbook Source Citations
- **Prince (*Understanding Deep Learning*):** Chapter 18.5–18.9 (*Continuous-Time Diffusion SDEs*), pp. 360–385. (`understanding_deep_learning_simon_pricepdf`)
- **ArXiv 2310.20360v1:** Section 4 (*Foundations of Diffusion Thermodynamics*), pp. 140–180. (`231020360v1pdf`)
