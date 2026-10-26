# Stage 4: Probabilistic Graphical Models & Information Geometry

**Prerequisites:** Stage 0 (Differential Geometry on Statistical Manifolds, Fenchel Duality), Stage 1 (Decision Theory).  
**Primary Corpus Grounding:** Bishop (*PRML*), Murphy (*MLaPP*), Tanaka et al. (*Deep Learning and Physics*), Goodfellow et al. (*Deep Learning*).  
**Core Goal:** Unify conditional independence, high-dimensional probability factorizations, and information-geometric Riemannian metrics with the statistical mechanics of Gibbs-Boltzmann lattice models.

---

## Module 4.1: Exponential Families & The Log-Partition Generating Functional

### 1. Physical Analogy & Intuitive Anchor
In the canonical ensemble of equilibrium statistical thermodynamics, the partition function $Z(\beta) = \sum_s e^{-\beta E_s}$ is the fundamental generating function of all macroscopic observables. Derivatives of the free energy $\ln Z$ generate thermodynamic expectations: $\frac{\partial \ln Z}{\partial (-\beta)} = \langle E \rangle$ and $\frac{\partial^2 \ln Z}{\partial (-\beta)^2} = \langle E^2 \rangle - \langle E \rangle^2 = C_V T^2$ (heat capacity / energy variance). In machine learning, **Exponential Families** are the statistical continuation of canonical Gibbs distributions, where the log-partition function $A(\boldsymbol{\theta})$ serves as the cumulant generating function.

### 2. Formal Mathematical Specification
- **Canonical Exponential Family:** A family of distributions on $\mathcal{X}$ parameterized by natural parameters $\boldsymbol{\theta} \in \Theta \subset \mathbb{R}^D$:
  $$p(\mathbf{x} \mid \boldsymbol{\theta}) = h(\mathbf{x}) \exp\left( \boldsymbol{\theta}^T \mathbf{u}(\mathbf{x}) - A(\boldsymbol{\theta}) \right)$$
  where $\mathbf{u}(\mathbf{x})$ is the vector of sufficient statistics, $h(\mathbf{x})$ is the base measure, and $A(\boldsymbol{\theta})$ is the log-partition function (free energy):
  $$A(\boldsymbol{\theta}) = \ln \int_{\mathcal{X}} h(\mathbf{x}) \exp(\boldsymbol{\theta}^T \mathbf{u}(\mathbf{x})) d\mathbf{x}$$

### 3. Step-by-Step Derivation: Mean & Covariance via Derivatives of $A(\boldsymbol{\theta})$
1. **First Derivative (Expectation of Sufficient Statistics):**
   $$\nabla_{\boldsymbol{\theta}} A(\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \ln \int h(\mathbf{x}) e^{\boldsymbol{\theta}^T \mathbf{u}(\mathbf{x})} d\mathbf{x} = \frac{\int h(\mathbf{x}) \mathbf{u}(\mathbf{x}) e^{\boldsymbol{\theta}^T \mathbf{u}(\mathbf{x})} d\mathbf{x}}{\int h(\mathbf{x}) e^{\boldsymbol{\theta}^T \mathbf{u}(\mathbf{x})} d\mathbf{x}} = \int \mathbf{u}(\mathbf{x}) p(\mathbf{x} \mid \boldsymbol{\theta}) d\mathbf{x} = \mathbb{E}[\mathbf{u}(\mathbf{x})]$$
   The gradient of the log-partition function maps natural parameters $\boldsymbol{\theta}$ to mean parameters $\boldsymbol{\mu} = \mathbb{E}[\mathbf{u}(\mathbf{x})]$.
2. **Second Derivative (Covariance Matrix):**
   $$\nabla_{\boldsymbol{\theta}}^2 A(\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \left( \mathbb{E}[\mathbf{u}(\mathbf{x})] \right) = \nabla_{\boldsymbol{\theta}} \left( \frac{\int \mathbf{u} h e^{\boldsymbol{\theta}^T \mathbf{u}} d\mathbf{x}}{e^{A(\boldsymbol{\theta})}} \right)$$
   Using the quotient rule:
   $$\nabla_{\boldsymbol{\theta}}^2 A(\boldsymbol{\theta}) = \frac{\int \mathbf{u} \mathbf{u}^T h e^{\boldsymbol{\theta}^T \mathbf{u}} d\mathbf{x}}{e^{A(\boldsymbol{\theta})}} - \frac{\left( \int \mathbf{u} h e^{\boldsymbol{\theta}^T \mathbf{u}} d\mathbf{x} \right) \left( e^{A(\boldsymbol{\theta})} \nabla A(\boldsymbol{\theta}) \right)^T}{\left( e^{A(\boldsymbol{\theta})} \right)^2} = \mathbb{E}[\mathbf{u}\mathbf{u}^T] - \mathbb{E}[\mathbf{u}] \mathbb{E}[\mathbf{u}]^T = \text{Cov}[\mathbf{u}(\mathbf{x})]$$
3. Because the covariance matrix is positive semi-definite ($\text{Cov}[\mathbf{u}] \succeq 0$), the log-partition function $A(\boldsymbol{\theta})$ is strictly convex (provided sufficient statistics are linearly independent).
4. **Fenchel Dual of $A(\boldsymbol{\theta})$ is Negative Entropy:**
   The convex conjugate $A^*(\boldsymbol{\mu}) = \sup_{\boldsymbol{\theta}} (\boldsymbol{\theta}^T \boldsymbol{\mu} - A(\boldsymbol{\theta})) = -H[p_{\boldsymbol{\theta}(\boldsymbol{\mu})}]$, yielding the Legendre duality between natural and expectation parameters.

### 4. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 2.4 (*The Exponential Family*), pp. 113–120. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 9.2 (*The Exponential Family: Definition and Properties*), pp. 281–290. (`adaptive_computation_and_machine_learning_kevin_p_`)

---

## Module 4.2: The Fisher Information Metric & Amari Natural Gradients

### 1. Physical Analogy & Intuitive Anchor
In standard Euclidean gradient descent, parameter updates step in the steepest direction defined by Euclidean distance $\|\Delta \boldsymbol{\theta}\|^2 = \sum_i (\Delta \theta_i)^2$. However, scaling a parameter by $10^6$ artificially changes Euclidean distance while leaving the underlying physical probability distribution unchanged. In **Natural Gradient Descent** (Amari, 1998), the distance metric is defined directly on the statistical manifold using the Riemannian Fisher tensor $ds^2 = d\boldsymbol{\theta}^T \mathbf{F}(\boldsymbol{\theta}) d\boldsymbol{\theta} \approx 2 \mathbb{D}_{\text{KL}}(p_{\boldsymbol{\theta}} \parallel p_{\boldsymbol{\theta} + d\boldsymbol{\theta}})$.

### 2. Step-by-Step Derivation: Steepest Descent on the Riemannian Manifold
1. We seek the direction $d\boldsymbol{\theta}$ that minimizes loss $\mathcal{L}(\boldsymbol{\theta} + d\boldsymbol{\theta}) \approx \mathcal{L}(\boldsymbol{\theta}) + \nabla \mathcal{L}^T d\boldsymbol{\theta}$ subject to a fixed Riemannian KL step size $d\boldsymbol{\theta}^T \mathbf{F} d\boldsymbol{\theta} = \epsilon^2$.
2. Formulate the Lagrangian:
   $$\mathcal{L}_{\text{opt}}(d\boldsymbol{\theta}, \lambda) = \nabla \mathcal{L}^T d\boldsymbol{\theta} + \lambda (d\boldsymbol{\theta}^T \mathbf{F} d\boldsymbol{\theta} - \epsilon^2)$$
3. Differentiate w.r.t. $d\boldsymbol{\theta}$ and set to zero:
   $$\nabla \mathcal{L} + 2\lambda \mathbf{F} d\boldsymbol{\theta} = \mathbf{0} \implies d\boldsymbol{\theta} = -\frac{1}{2\lambda} \mathbf{F}^{-1} \nabla \mathcal{L}$$
4. Absorbing $\frac{1}{2\lambda}$ into learning rate $\eta$:
   $$\boldsymbol{\theta}_{t+1} = \boldsymbol{\theta}_t - \eta \mathbf{F}(\boldsymbol{\theta}_t)^{-1} \nabla_{\boldsymbol{\theta}} \mathcal{L}(\boldsymbol{\theta}_t) \quad (\textbf{Amari Natural Gradient})$$
5. For canonical exponential families, $\mathbf{F}(\boldsymbol{\theta}) = \nabla^2 A(\boldsymbol{\theta}) = \text{Cov}[\mathbf{u}(\mathbf{x})]$. Natural gradient updates step directly along the inverse covariance of sufficient statistics, eliminating plateau-slowing ill-conditioning.

### 3. Corpus Ingestion Citations
- **Calin (*Deep Learning Architectures*):** Chapter 13.1 (*Natural Gradient Descent on Statistical Manifolds*), pp. 480–485. (`springer_series_in_the_data_sciences_ovidiu_calin__p0480_001`)
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 2.3 (*Information Geometry & Natural Gradients*), pp. 35–42. (`deep_learning_and_physics_2021`)

---

## Module 4.3: Directed Graphical Models, Conditional Independence, & d-Separation

### 1. Physical Analogy & Intuitive Anchor
In causal physics, events in the past influence the future through light-cone boundaries. If a wave propagates from source $A$ through medium $B$ to sensor $C$, conditioning on the state of medium $B$ completely blocks information flow between $A$ and $C$ (conditional independence $A \perp C \mid B$). **Directed Acyclic Graphs (Bayesian Networks)** encode these causal factorization structures, with **d-separation** determining whether a path between random variables is active or blocked.

### 2. Formal Mathematical Specification
- **Bayesian Network Factorization:** For a DAG $G = (V, E)$, the joint distribution factorizes over parent sets $\text{pa}(i)$:
  $$p(x_1, \dots, x_D) = \prod_{i=1}^D p(x_i \mid \mathbf{x}_{\text{pa}(i)})$$
- **d-Separation Criterion:** A path between nodes $A$ and $B$ is blocked by conditioning set $C$ if:
  1. The path contains a **chain** ($i \to m \to j$) or a **fork** ($i \leftarrow m \to j$) and $m \in C$.
  2. The path contains a **collider / v-structure** ($i \to m \leftarrow j$) and neither $m$ nor any of its descendants belongs to $C$.
- If all paths between $A$ and $B$ are blocked given $C$, then $A$ and $B$ are d-separated: $A \perp B \mid C$.

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 8.1–8.2 (*Bayesian Networks and Conditional Independence / d-Separation*), pp. 360–383. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 10 (*Directed Graphical Models (Bayes Nets)*), pp. 307–340. (`adaptive_computation_and_machine_learning_kevin_p_`)

---

## Module 4.4: Markov Random Fields & The Hammersley-Clifford Equivalence to Ising Models

### 1. Physical Analogy & Intuitive Anchor
The 2D Ising model of ferromagnetism has Hamiltonian $H(\mathbf{s}) = -J \sum_{\langle i, j \rangle} s_i s_j - h \sum_i s_i$ with spins $s_i \in \{-1, +1\}$. The probability of a state is the Boltzmann factor $p(\mathbf{s}) \propto e^{-\beta H(\mathbf{s})}$. An undirected **Markov Random Field (MRF)** is the exact mathematical abstraction of this lattice system. The **Hammersley-Clifford Theorem** guarantees that any probability distribution where the conditional probability of a node depends only on its spatial neighbors is rigorously identical to a Gibbs-Boltzmann distribution over graph cliques.

### 2. Formal Mathematical Specification
- **Local Markov Property:** For an undirected graph $G = (V, E)$, $p(x_i \mid \mathbf{x}_{V \setminus \{i\}}) = p(x_i \mid \mathbf{x}_{\text{ne}(i)})$, where $\text{ne}(i) = \{ j \in V \mid (i, j) \in E \}$.
- **Hammersley-Clifford Theorem (1971):** A strictly positive probability distribution $p(\mathbf{x}) > 0$ satisfies the Markov conditional independence properties of an undirected graph $G$ if and only if it factorizes over the maximal cliques $\mathcal{C}$ of $G$:
  $$p(\mathbf{x}) = \frac{1}{Z} \prod_{C \in \mathcal{C}} \psi_C(\mathbf{x}_C) = \frac{1}{Z} \exp\left( -\sum_{C \in \mathcal{C}} E_C(\mathbf{x}_C) \right)$$
  where $\psi_C(\mathbf{x}_C) = \exp(-E_C(\mathbf{x}_C)) > 0$ are potential functions and $Z = \sum_{\mathbf{x}} \exp(-\sum_C E_C(\mathbf{x}_C))$ is the thermodynamic partition function.

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 8.3 (*Markov Random Fields*), pp. 383–393. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 19 (*Undirected Graphical Models*), pp. 661–685. (`adaptive_computation_and_machine_learning_kevin_p_`)
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 8 (*Detection of Phase Transitions by Machines: The Ising Model*), pp. 146–160. (`mathematical_physics_studies_akinori_tanaka_akio_t_p0146_000`)

---

## Module 4.5: Exact Inference via The Sum-Product Algorithm & Junction Trees

### 1. Physical Analogy & Intuitive Anchor
Computing the 1D Ising model partition function is solved analytically via the **transfer matrix method**: factorizing the global sum into a sequential product of 2x2 matrix contractions. On tree-structured graphical models, the **Sum-Product Algorithm (Belief Propagation)** is the exact generalization of transfer matrices, propagating local message vectors through edges in $O(N)$ time. On loopy graphs, the **Junction Tree Algorithm** clusters nodes into maximal cliques of a triangulated chordal graph, where exact inference complexity scales with the exponential of the tree-width.

### 2. Step-by-Step Derivation: Message Passing on Factor Graphs
1. A factor graph expresses $p(\mathbf{x}) = \frac{1}{Z} \prod_s f_s(\mathbf{x}_s)$.
2. The marginal at node $x$ is: $p(x) = \sum_{\mathbf{x} \setminus \{x\}} p(\mathbf{x}) \propto \prod_{s \in \text{ne}(x)} \mu_{f_s \to x}(x)$.
3. **Factor-to-Variable Message:**
   $$\mu_{f_s \to x}(x) = \sum_{\mathbf{x}_s \setminus \{x\}} f_s(\mathbf{x}_s) \prod_{y \in \text{ne}(f_s) \setminus \{x\}} \mu_{y \to f_s}(y)$$
4. **Variable-to-Factor Message:**
   $$\mu_{x \to f_s}(x) = \prod_{l \in \text{ne}(x) \setminus \{f_s\}} \mu_{f_l \to x}(x)$$
5. On tree graphs, scheduling messages from leaves to a chosen root and back to leaves computes exact marginals for all $N$ variables in $O(N)$ operations.

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 8.4 (*Exact Inference in Graphical Models / The Sum-Product Algorithm*), pp. 393–418. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 20 (*Exact Inference for Graphical Models*), pp. 687–715. (`adaptive_computation_and_machine_learning_kevin_p_`)
