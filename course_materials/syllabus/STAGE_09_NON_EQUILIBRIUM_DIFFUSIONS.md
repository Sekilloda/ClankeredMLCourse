# Stage 9: Non-Equilibrium Generative Modeling & Diffusion SDEs

**Prerequisites:** Stage 0 (Measure Spaces, Pushforwards), Stage 5 (Variational Inference), Stage 6 (Langevin Dynamics, MCMC), Stage 8 (Neural ODEs).  
**Primary Corpus Grounding:** Tanaka et al. (*Deep Learning and Physics*), Prince (*Understanding Deep Learning*), Bishop & Bishop (*Deep Learning: Foundations*), ArXiv Foundation Reviews (2310.20360v1).  
**Core Goal:** Unify generative deep learning with non-equilibrium statistical thermodynamics, Itô stochastic calculus, time-reversed stochastic differential equations (SDEs), and probability flow ODEs.

---

## Module 9.1: Energy-Based Models (EBMs) & Contrastive Divergence

### 1. Physical Analogy & Intuitive Anchor
An Energy-Based Model specifies an unnormalized Boltzmann density $p_{\boldsymbol{\theta}}(\mathbf{x}) = \frac{1}{Z(\boldsymbol{\theta})} e^{-E_{\boldsymbol{\theta}}(\mathbf{x})}$. Evaluating log-likelihood gradients requires taking expectations over the intractable partition function $Z(\boldsymbol{\theta})$. This gradient is the thermodynamic difference between the **clamped data phase** (energy computed at empirical samples) and the **free equilibrium phase** (energy averaged over thermal equilibrium microstates):
$$\nabla_{\boldsymbol{\theta}} \ln p_{\boldsymbol{\theta}}(\mathbf{x}) = \underbrace{-\nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x})}_{\text{Positive Phase}} + \underbrace{\mathbb{E}_{\mathbf{x}' \sim p_{\boldsymbol{\theta}}} \left[ \nabla_{\boldsymbol{\theta}} E_{\boldsymbol{\theta}}(\mathbf{x}') \right]}_{\text{Negative Phase}}$$
**Contrastive Divergence (CD)** avoids running MCMC chains to thermal equilibrium by executing only $k$ steps of Langevin/Gibbs sampling starting from data points, mirroring non-equilibrium thermodynamic quenching.

### 2. Corpus Ingestion Citations
- **Goodfellow et al. (*Deep Learning*):** Chapter 18 (*Confronting the Partition Function*), pp. 605–630. (`ian_goodfellow_yoshua_bengio_aaron_courville_deep_`)
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 5 (*Restricted Boltzmann Machines and Spin Glasses*), pp. 85–110. (`deep_learning_and_physics_2021`)

---

## Module 9.2: Variational Autoencoders (VAEs) & The Reparameterization Trick

### 1. Physical Analogy & Intuitive Anchor
A Variational Autoencoder maps a data distribution $p_{\text{data}}(\mathbf{x})$ into an invariant Gaussian base state $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ via an encoder $q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})$, and reconstructs it via a decoder $p_{\boldsymbol{\theta}}(\mathbf{x}|\mathbf{z})$. To backpropagate through the stochastic sampling step $\mathbf{z} \sim q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x})$, the **pathwise reparameterization trick** isolates the stochasticity into an external heat bath $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$:
$$\mathbf{z} = \boldsymbol{\mu}_{\boldsymbol{\phi}}(\mathbf{x}) + \boldsymbol{\sigma}_{\boldsymbol{\phi}}(\mathbf{x}) \odot \boldsymbol{\epsilon}$$
This converts stochastic sampling into a deterministic coordinate transformation, allowing reverse-mode automatic differentiation directly through the Evidence Lower Bound.

### 2. Step-by-Step Derivation: Gaussian Latent ELBO Closed Form
1. The ELBO for sample $\mathbf{x}_i$ is:
   $$\mathcal{L}(\boldsymbol{\theta}, \boldsymbol{\phi}; \mathbf{x}_i) = \mathbb{E}_{q_{\boldsymbol{\phi}}(\mathbf{z}|\mathbf{x}_i)} \left[ \ln p_{\boldsymbol{\theta}}(\mathbf{x}_i \mid \mathbf{z}) \right] - \mathbb{D}_{\text{KL}}\left( q_{\boldsymbol{\phi}}(\mathbf{z} \mid \mathbf{x}_i) \parallel p(\mathbf{z}) \right)$$
2. Let $p(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I})$ and $q_{\boldsymbol{\phi}}(\mathbf{z} \mid \mathbf{x}_i) = \mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2))$.
3. The KL divergence between two Gaussians has an exact analytical closed form:
   $$\mathbb{D}_{\text{KL}}\left( \mathcal{N}(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2)) \parallel \mathcal{N}(\mathbf{0}, \mathbf{I}) \right) = \frac{1}{2} \int \left[ -\sum_{j=1}^J \ln \sigma_j^2 - J + \sum_{j=1}^J \frac{(z_j - \mu_j)^2}{\sigma_j^2} + \sum_{j=1}^J z_j^2 \right] q(\mathbf{z}) d\mathbf{z}$$
   $$\mathbb{D}_{\text{KL}} = -\frac{1}{2} \sum_{j=1}^J \left( 1 + \ln \sigma_j^2 - \mu_j^2 - \sigma_j^2 \right)$$
4. The reconstruction term $\mathbb{E}_{q_{\boldsymbol{\phi}}} [\ln p_{\boldsymbol{\theta}}(\mathbf{x}_i \mid \mathbf{z})]$ is approximated with a single Monte Carlo draw $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ using the reparameterized coordinate $\mathbf{z} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$.

### 3. Corpus Ingestion Citations
- **Bishop & Bishop (*Deep Learning: Foundations*):** Chapter 15 (*Variational Autoencoders*), pp. 580–615. (`christopher_m_bishop_hugh_bishop_deep_learning__fo`)
- **Prince (*Understanding Deep Learning*):** Chapter 17 (*Variational Autoencoders*), pp. 310–335. (`understanding_deep_learning_simon_pricepdf`)

---

## Module 9.3: Normalizing Flows & Invertible Diffeomorphic Conservation

### 1. Physical Analogy & Intuitive Anchor
In continuous fluid mechanics, the continuity equation $\frac{\partial \rho}{\partial t} + \nabla \cdot (\rho \mathbf{v}) = 0$ ensures mass conservation. In **Normalizing Flows**, an unknown data density $p_X(\mathbf{x})$ is constructed by pushing forward a simple Gaussian measure $p_Z(\mathbf{z})$ through a smooth invertible diffeomorphism $\mathbf{x} = \mathbf{f}(\mathbf{z})$:
$$p_X(\mathbf{x}) = p_Z(\mathbf{f}^{-1}(\mathbf{x})) \cdot \left| \det \mathbf{J}_{\mathbf{f}^{-1}}(\mathbf{x}) \right|$$
To evaluate exact log-likelihoods in $\mathcal{O}(D)$ time, architectures like RealNVP design **coupling layers** where the Jacobian is triangular, reducing the determinant to the product of diagonal elements.

### 2. Step-by-Step Derivation: RealNVP Affine Coupling Layer
1. Partition input $\mathbf{x} \in \mathbb{R}^D$ into two components: $\mathbf{x}_{1:d}$ and $\mathbf{x}_{d+1:D}$.
2. The transformation forward pass is:
   $$\mathbf{y}_{1:d} = \mathbf{x}_{1:d}$$
   $$\mathbf{y}_{d+1:D} = \mathbf{x}_{d+1:D} \odot \exp(s(\mathbf{x}_{1:d})) + t(\mathbf{x}_{1:d})$$
   where $s, t: \mathbb{R}^d \to \mathbb{R}^{D-d}$ are arbitrary deep neural networks (which do not need to be invertible!).
3. The Jacobian matrix of this transformation is block lower triangular:
   $$\mathbf{J}_{\mathbf{f}}(\mathbf{x}) = \begin{bmatrix} \mathbf{I}_d & \mathbf{0} \\ \frac{\partial \mathbf{y}_{d+1:D}}{\partial \mathbf{x}_{1:d}} & \text{diag}(\exp(s(\mathbf{x}_{1:d}))) \end{bmatrix}$$
4. The determinant of a block triangular matrix is the product of its diagonal blocks:
   $$\det \mathbf{J}_{\mathbf{f}}(\mathbf{x}) = \det(\mathbf{I}_d) \cdot \det(\text{diag}(\exp(s(\mathbf{x}_{1:d})))) = \prod_{j=1}^{D-d} \exp(s(\mathbf{x}_{1:d})_j) = \exp\left( \sum_{j=1}^{D-d} s(\mathbf{x}_{1:d})_j \right)$$
5. The exact log-determinant evaluates in $\mathcal{O}(D)$ time without computing matrix inverses:
   $$\ln \left| \det \mathbf{J}_{\mathbf{f}}(\mathbf{x}) \right| = \sum_{j=1}^{D-d} s(\mathbf{x}_{1:d})_j$$

### 3. Corpus Ingestion Citations
- **Prince (*Understanding Deep Learning*):** Chapter 16 (*Normalizing Flows*), pp. 280–308. (`understanding_deep_learning_simon_pricepdf`)
- **Calin (*Deep Learning Architectures*):** Chapter 6 (*Diffeomorphisms & Manifold Volumes*), pp. 180–210. (`springer_series_in_the_data_sciences_ovidiu_calin_`)

---

## Module 9.4: Langevin Dynamics, Score Matching, & The Stein Score

### 1. Physical Analogy & Intuitive Anchor
Consider colloidal Brownian particles diffusing in an external force field $\mathbf{F}(\mathbf{x}) = -\nabla V(\mathbf{x})$. The stationary probability density is Boltzmann: $p(\mathbf{x}) = \frac{1}{Z} e^{-V(\mathbf{x})}$. The force $\mathbf{F}(\mathbf{x}) = \nabla_{\mathbf{x}} \ln p(\mathbf{x})$ is called the **Stein Score Function**. Notice a profound mathematical fact:
$$\nabla_{\mathbf{x}} \ln p(\mathbf{x}) = \nabla_{\mathbf{x}} \ln \left( \frac{\tilde{p}(\mathbf{x})}{Z} \right) = \nabla_{\mathbf{x}} \ln \tilde{p}(\mathbf{x}) - \underbrace{\nabla_{\mathbf{x}} \ln Z}_{0} = \nabla_{\mathbf{x}} \ln \tilde{p}(\mathbf{x})$$
The intractable normalizing constant $Z$ vanishes completely! **Score Matching** trains a neural network $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) \approx \nabla_{\mathbf{x}} \ln p(\mathbf{x})$ directly, bypassing partition functions entirely.

### 2. Step-by-Step Derivation: Hyvärinen Score Matching via Integration by Parts
1. We seek a model $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})$ minimizing expected Fisher divergence to the true score $\nabla_{\mathbf{x}} \ln p(\mathbf{x})$:
   $$\mathcal{J}(\boldsymbol{\theta}) = \frac{1}{2} \int p(\mathbf{x}) \|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}) - \nabla_{\mathbf{x}} \ln p(\mathbf{x})\|_2^2 d\mathbf{x}$$
2. Expand the squared norm:
   $$\mathcal{J}(\boldsymbol{\theta}) = \int p(\mathbf{x}) \left[ \frac{1}{2} \|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\|_2^2 - \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})^T \nabla_{\mathbf{x}} \ln p(\mathbf{x}) \right] d\mathbf{x} + \text{const}$$
3. Analyze the cross-term $\int p(\mathbf{x}) s_j(\mathbf{x}) \frac{\partial \ln p(\mathbf{x})}{\partial x_j} d\mathbf{x} = \int s_j(\mathbf{x}) \frac{\partial p(\mathbf{x})}{\partial x_j} d\mathbf{x}$.
4. Apply multi-variable integration by parts:
   $$\int s_j(\mathbf{x}) \frac{\partial p(\mathbf{x})}{\partial x_j} d\mathbf{x} = \underbrace{\left. s_j(\mathbf{x}) p(\mathbf{x}) \right|_{-\infty}^\infty}_{0 \text{ (boundary condition)}} - \int p(\mathbf{x}) \frac{\partial s_j(\mathbf{x})}{\partial x_j} d\mathbf{x}$$
5. Substituting this result back into the objective:
   $$\mathcal{J}(\boldsymbol{\theta}) = \mathbb{E}_{p(\mathbf{x})} \left[ \frac{1}{2} \|\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})\|_2^2 + \text{Tr}(\nabla_{\mathbf{x}} \mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x})) \right] \quad (\textbf{Hyvärinen Score Matching})$$
   This objective depends solely on expectations over empirical data $p(\mathbf{x})$ and requires no knowledge of the true score or partition function.

### 3. Corpus Ingestion Citations
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 6.1 (*Langevin Dynamics and Score Matching*), pp. 120–135. (`deep_learning_and_physics_2021`)
- **Bishop & Bishop (*Deep Learning: Foundations*):** Chapter 16 (*Score-Based Diffusion Models*), pp. 605–620. (`christopher_m_bishop_hugh_bishop_deep_learning__fo_p0607_000`, `christopher_m_bishop_hugh_bishop_deep_learning__fo_p0616_000`)

---

## Module 9.5: Reverse-Time Diffusion SDEs & The Fokker-Planck Duality

### 1. Physical Analogy & Intuitive Anchor
The Second Law of Thermodynamics states that isolated systems evolve forward in time with non-decreasing entropy ($\Delta S \ge 0$). A forward diffusion process gradually degrades structured data into high-entropy Gaussian thermal noise: $d\mathbf{x} = \mathbf{f}(\mathbf{x}, t) dt + g(t) d\mathbf{w}$. By **Anderson's Time-Reversal Theorem (1982)**, if one supplies the continuous thermodynamic score force $\nabla_{\mathbf{x}} \ln p_t(\mathbf{x})$, the process can be reversed in time from $t=T$ to $t=0$, creating macroscopic order out of pure thermal chaos.

### 2. Step-by-Step Derivation: Anderson Reverse-Time SDE & Probability Flow ODE
1. Consider the forward Itô Stochastic Differential Equation (SDE):
   $$d\mathbf{x} = \mathbf{f}(\mathbf{x}, t) dt + g(t) d\mathbf{w}$$
2. The probability density $\rho(\mathbf{x}, t) = p_t(\mathbf{x})$ evolves according to the **Fokker-Planck (Forward Kolmogorov) equation**:
   $$\frac{\partial p_t(\mathbf{x})}{\partial t} = -\sum_{i=1}^D \frac{\partial}{\partial x_i} [f_i(\mathbf{x}, t) p_t(\mathbf{x})] + \frac{1}{2} g(t)^2 \sum_{i=1}^D \frac{\partial^2 p_t(\mathbf{x})}{\partial x_i^2}$$
3. Express the second-order diffusion term in divergence form:
   $$\frac{1}{2} g(t)^2 \nabla^2 p_t = \frac{1}{2} g(t)^2 \nabla \cdot (\nabla p_t) = \nabla \cdot \left( \frac{1}{2} g(t)^2 p_t \nabla \ln p_t \right)$$
4. Substitute into Fokker-Planck:
   $$\frac{\partial p_t}{\partial t} = -\nabla \cdot \left( \left[ \mathbf{f}(\mathbf{x}, t) - \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}} \ln p_t(\mathbf{x}) \right] p_t(\mathbf{x}) \right)$$
5. This is identical to a continuity equation $\frac{\partial p_t}{\partial t} + \nabla \cdot (p_t \mathbf{v}_t) = 0$ with velocity field:
   $$\mathbf{v}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2} g(t)^2 \nabla_{\mathbf{x}} \ln p_t(\mathbf{x})$$
   This yields the deterministic **Probability Flow ODE** (Song et al., 2021) sharing identical marginal trajectories to the diffusion process!
6. **Anderson's Reverse-Time SDE:**
   Let $\bar{t} = T - t$ run backward in time. The reverse-time stochastic trajectory is given by:
   $$d\mathbf{x} = \left[ \mathbf{f}(\mathbf{x}, t) - g(t)^2 \nabla_{\mathbf{x}} \ln p_t(\mathbf{x}) \right] dt + g(t) d\bar{\mathbf{w}}$$
   where $d\bar{\mathbf{w}}$ is a standard Brownian motion running backward in time from $t=T$ to $0$.
   Generating data consists of initializing $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ and numerically integrating the reverse SDE back to $t=0$ using the learned neural score $\mathbf{s}_{\boldsymbol{\theta}}(\mathbf{x}_t, t) \approx \nabla_{\mathbf{x}_t} \ln p_t(\mathbf{x}_t)$.

### 3. Corpus Ingestion Citations
- **Prince (*Understanding Deep Learning*):** Chapter 18 (*Diffusion Models: SDE Formulations*), pp. 345–380. (`understanding_deep_learning_simon_pricepdf`)
- **ArXiv 2310.20360v1:** Section 4 (*Foundations of Diffusion Thermodynamics*), pp. 140–180. (`231020360v1pdf`)
