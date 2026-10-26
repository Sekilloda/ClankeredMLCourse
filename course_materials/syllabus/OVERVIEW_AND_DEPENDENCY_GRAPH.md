# Physics-Scaffolded Machine Learning Curriculum: Master Syllabus & Dependency Graph

**Target Learner:** Theoretical Physics MSc Graduate  
**Goal:** Build a rigorous, mathematically comprehensive foundation in modern machine learning and deep learning, leveraging analytical mechanics, statistical thermodynamics, differential geometry, and dynamical systems as cognitive anchors.  
**Corpus Evidence Base:** Grounded in 33,823 verified vector chunks from 24 textbooks (~14,305 pages) indexed in `kb_storage/chroma` (Collection: `machinlenin_kb`).

---

## 1. Pedagogical Architecture: The Physics-to-ML Conceptual Bridge

Rather than treating machine learning algorithms as black-box heuristics or disjoint collections of optimization tricks, this curriculum demonstrates that modern statistical learning and deep neural networks are continuous evolutions of physical principles:

```
┌──────────────────────────────────────────────┐          ┌──────────────────────────────────────────────┐
│          PHYSICAL PRINCIPLE                  │          │          MACHINE LEARNING ANALOG             │
├──────────────────────────────────────────────┼──────────┼──────────────────────────────────────────────┤
│ 1. Gibbs-Boltzmann Canonical Ensemble        │  ─────>  │ Maximum Entropy & Probabilistic Classifiers  │
│    P(x) = (1/Z) exp(-E(x)/kT)                │          │ Softmax distributions, Log-linear models     │
├──────────────────────────────────────────────┼──────────┼──────────────────────────────────────────────┤
│ 2. Helmholtz Variational Free Energy         │  ─────>  │ Evidence Lower Bound (ELBO)                  │
│    F[q] = <E>_q - T S[q] >= F_true           │          │ Variational Inference & EM coordinate ascent │
├──────────────────────────────────────────────┼──────────┼──────────────────────────────────────────────┤
│ 3. Principle of Least Action & Lagrangians   │  ─────>  │ Constrained Optimization & Convex Duality    │
│    S = \int L dt,  \delta S = 0              │          │ Support Vector Machines & KKT multipliers    │
├──────────────────────────────────────────────┼──────────┼──────────────────────────────────────────────┤
│ 4. Symplectic Dynamics & Dissipative Flows   │  ─────>  │ Momentum SGD & Continuous Optimization       │
│    \dot{q} = \partial H / \partial p         │          │ Neural ODEs, Loss surface geometry           │
├──────────────────────────────────────────────┼──────────┼──────────────────────────────────────────────┤
│ 5. Langevin Dynamics & Fokker-Planck Eqn.    │  ─────>  │ Score-Based Diffusion Models (DDPMs)         │
│    dx = -\nabla V dt + \sqrt{2D} dW          │          │ Reverse-time SDEs & Denoising score matching │
├──────────────────────────────────────────────┼──────────┼──────────────────────────────────────────────┤
│ 6. Differential Geometry & Metric Tensors    │  ─────>  │ Information Geometry & Natural Gradients     │
│    ds^2 = g_{ij} dx^i dx^j                   │          │ Fisher Information Metric & Amari gradients  │
├──────────────────────────────────────────────┼──────────┼──────────────────────────────────────────────┤
│ 7. Gauge Symmetries & Noether's Theorem      │  ─────>  │ Geometric Deep Learning & Equivariance       │
│    Continuous symmetry -> Conserved current  │          │ SO(3) & SE(3) Equivariant Graph Networks     │
└──────────────────────────────────────────────┴──────────┴──────────────────────────────────────────────┘
```

---

## 2. Five-Course Curriculum Dependency Graph

The 5-course sequence proceeds from foundational measure-theoretic and geometric statistical learning, through probabilistic inference, into deep representation dynamics, and culminates in non-equilibrium diffusion models and dynamical control.

```mermaid
flowchart TD
    subgraph Prereqs ["Mathematical Physics Prerequisite Substrate"]
        P1["Multivariate Calculus & Differential Forms"]
        P2["Hilbert Spaces & Spectral Decomposition"]
        P3["Classical & Hamiltonian Mechanics"]
        P4["Equilibrium Statistical Mechanics (Gibbs Ensembles)"]
    end

    subgraph Course1 ["Course 1: Statistical Foundations & Geometric Learning"]
        C1M1["Module 1.1: Empirical Risk & Bias-Variance Decomposition"]
        C1M2["Module 1.2: Convex Optimization & Karush-Kuhn-Tucker Duality"]
        C1M3["Module 1.3: Support Vector Machines in Dual Lagrangian Form"]
        C1M4["Module 1.4: Reproducing Kernel Hilbert Spaces (RKHS)"]
        C1M5["Module 1.5: Statistical Learning Theory & Rademacher Complexity"]
    end

    subgraph Course2 ["Course 2: Probabilistic Inference & Graphical Models"]
        C2M1["Module 2.1: Exponential Families & Information Geometry"]
        C2M2["Module 2.2: Markov Random Fields & The Ising Model Equivalence"]
        C2M3["Module 2.3: Expectation-Maximization as Free Energy Coordinate Ascent"]
        C2M4["Module 2.4: Mean-Field Variational Inference & ELBO"]
        C2M5["Module 2.5: MCMC & Hamiltonian Monte Carlo (Symplectic Leapfrog)"]
    end

    subgraph Course3 ["Course 3: Deep Representation & Optimization Dynamics"]
        C3M1["Module 3.1: Backpropagation as Reverse-Mode Autodiff"]
        C3M2["Module 3.2: Loss Landscape Geometry & Escaping Saddle Points"]
        C3M3["Module 3.3: Neural Ordinary Differential Equations (Continuous Depth)"]
        C3M4["Module 3.4: Attention Algebra as All-to-All Particle Systems"]
        C3M5["Module 3.5: Implicit Regularization & Double Descent"]
    end

    subgraph Course4 ["Course 4: Non-Equilibrium Generative Modeling"]
        C4M1["Module 4.1: Energy-Based Models & Contrastive Divergence"]
        C4M2["Module 4.2: Variational Autoencoders & Reparameterization Gradients"]
        C4M3["Module 4.3: Normalizing Flows & Change-of-Variables Jacobians"]
        C4M4["Module 4.4: Langevin Dynamics & Denoising Score Matching"]
        C4M5["Module 4.5: Continuous Diffusion SDEs & Reverse-Time Fokker-Planck"]
    end

    subgraph Course5 ["Course 5: Reinforcement Learning & Dynamical Control"]
        C5M1["Module 5.1: Markov Decision Processes as Discrete Dynamical Systems"]
        C5M2["Module 5.2: Bellman Optimality & Banach Fixed-Point Contractions"]
        C5M3["Module 5.3: Policy Gradients & The REINFORCE Theorem"]
        C5M4["Module 5.4: Actor-Critic Architectures & TD Learning"]
        C5M5["Module 5.5: Hamilton-Jacobi-Bellman PDEs & Continuous Optimal Control"]
    end

    P1 & P2 --> Course1
    P4 --> Course2
    P3 --> Course1 & Course3 & Course5

    Course1 --> Course2
    Course2 --> Course3
    Course3 --> Course4
    Course3 --> Course5
```

---

## 3. Comprehensive Textbook Concordance

The curriculum draws verified, exact citations from the 24 ingested volumes in ChromaDB (`kb_storage/chroma`):

| Course Domain | Primary Textbook Source | Document ID in ChromaDB | Key Addressed Topics |
|---|---|---|---|
| **Statistical Foundations** | Trevor Hastie et al., *Elements of Statistical Learning* | `trevor_hastie_robert_tibshirani_jerome_friedman_th` | Bias-variance tradeoff, regularization ($L_1$/$L_2$), kernel smoothers, risk bounds. |
| **Statistical Learning Theory** | Mehryar Mohri et al., *Foundations of Machine Learning* | `mohri_mehryar_afshin_rostamizadeh_and_ameet_talwal` | PAC learning, Rademacher complexity, VC dimension, uniform convergence. |
| **Mathematical Learning** | Shai Shalev-Shwartz, *Understanding Machine Learning* | `understanding_machine_learning_theory_algorithmspd` | Convex risk minimization, surrogate loss functions, stability proofs. |
| **Geometric & Manifold Learning** | Ovidiu Calin, *Deep Learning Architectures* | `springer_series_in_the_data_sciences_ovidiu_calin_` | Manifold optimization, metric tensors, differential forms, Lie bracket symmetries. |
| **Probabilistic ML** | Christopher Bishop, *Pattern Recognition & Machine Learning* | `bishop_pattern_recognition_and_machine_learning_sp` | Conjugate priors, EM algorithm, Bishop linear models, Variational Bayes. |
| **Bayesian Inference** | Kevin P. Murphy, *Machine Learning: A Probabilistic Perspective* | `adaptive_computation_and_machine_learning_kevin_p_` | Directed/undirected graphical models, d-separation, exact inference, belief propagation. |
| **Deep Learning Foundations** | Ian Goodfellow et al., *Deep Learning* | `ian_goodfellow_yoshua_bengio_aaron_courville_deep_` | Backprop calculus, universal approximation, partition function bounds. |
| **Modern Deep Learning** | Simon Prince, *Understanding Deep Learning* | `understanding_deep_learning_simon_pricepdf` | Transformers, self-attention algebra, diffusion models, flow matching. |
| **Physics & Deep Learning** | Akinori Tanaka et al., *Deep Learning and Physics* | `deep_learning_and_physics_2021` | AdS/CFT, renormalization group, score matching, Fokker-Planck dynamics, Ising lattice models. |
| **Mathematical Deep Learning** | *Mathematical Deep Learning (math-deep)* | `math_deeppdf` | Nonlinear optimization, KKT conditions, RKHS duals, gradient flows. |
| **Reinforcement Learning** | Richard Sutton & Andrew Barto, *Reinforcement Learning* | `reinforcement_learning_an_introduction_richard_sut` | Bellman optimality, dynamic programming, TD($\lambda$), policy gradients. |

---

## 4. Course Syllabus Document Links

Detailed weekly lesson plans, derivations, exercises, and ChromaDB chunk citations are documented in:

1. [Course 1: Statistical Foundations & Geometric Learning](COURSE_1_STATISTICAL_FOUNDATIONS.md)
2. [Course 2: Probabilistic Inference & Graphical Models](COURSE_2_PROBABILISTIC_INFERENCE.md)
3. [Course 3: Deep Representation & Optimization Dynamics](COURSE_3_DEEP_REPRESENTATION.md)
4. [Course 4: Non-Equilibrium Generative Modeling (Diffusions)](COURSE_4_GENERATIVE_DIFFUSIONS.md)
5. [Course 5: Reinforcement Learning & Dynamical Control](COURSE_5_REINFORCEMENT_LEARNING.md)

---

## 5. Comprehensive Multi-Stage Master Curriculum (10 Stages, 50 Modules)

For an unconstrained, deeply rigorous exploration of the full 24-textbook corpus (~14,305 pages), the master curriculum is articulated across 10 progressive stages:

- **[Master Curriculum Architecture & Global Roadmap](MASTER_CURRICULUM_ARCHITECTURE.md)**
- **[Stage 0: Mathematical Substrate & Differential Geometry](STAGE_00_MATHEMATICAL_SUBSTRATE.md)** (Measure spaces, Radon-Nikodym, Hilbert spaces, symplectic forms, Fenchel duality)
- **[Stage 1: Statistical Foundations & Decision Geometry](STAGE_01_STATISTICAL_FOUNDATIONS.md)** (Decision theory, Bayes optimal classifiers, bias-variance thermodynamics, KKT duality, Fisher LDA)
- **[Stage 2: Statistical Learning Theory & Generalization Bounds](STAGE_02_LEARNING_THEORY_GENERALIZATION.md)** (PAC learnability, Rademacher complexity, VC dimension, algorithmic stability, double descent)
- **[Stage 3: Reproducing Kernel Hilbert Spaces & Non-Parametric Modeling](STAGE_03_KERNEL_METHODS_RKHS.md)** (Mercer spectral expansions, Moore-Aronszajn RKHS, SVM Wolfe duals, Gaussian Processes)
- **[Stage 4: Probabilistic Graphical Models & Information Geometry](STAGE_04_PROBABILISTIC_GRAPHICAL_MODELS.md)** (Exponential families, Fisher Riemannian metric, Hammersley-Clifford Ising equivalence, Belief Propagation)
- **[Stage 5: Variational Inference & Thermodynamic Free Energy](STAGE_05_VARIATIONAL_INFERENCE_THERMODYNAMICS.md)** (EM free energy coordinate ascent, mean-field cavity fields, ELBO, CAVI, Black-box VI)
- **[Stage 6: Markov Chain Monte Carlo & Symplectic Phase Space Sampling](STAGE_06_MCMC_HAMILTONIAN_DYNAMICS.md)** (Detailed balance, Metropolis-Hastings, HMC, symplectic leapfrog integrators, NUTS)
- **[Stage 7: Optimization Dynamics & Loss Surface Topography](STAGE_07_OPTIMIZATION_LOSS_SURFACES.md)** (Continuous gradient flows, damped harmonic oscillators, high-dimensional saddles, Wigner semicircles, SGD Langevin diffusion, Adam)
- **[Stage 8: Deep Representation Dynamics & Attention Algebra](STAGE_08_DEEP_REPRESENTATIONS_TRANSFORMERS.md)** (Universal approximation, reverse autodiff Pontryagin adjoints, gauge equivariance, Transformers as particle ensembles, Neural ODEs)
- **[Stage 9: Non-Equilibrium Generative Modeling & Diffusion SDEs](STAGE_09_NON_EQUILIBRIUM_DIFFUSIONS.md)** (Energy-based models, VAEs, normalizing flows, Langevin score matching, reverse-time Fokker-Planck SDEs)
- **[Stage 10: Reinforcement Learning & Continuous Optimal Control](STAGE_10_REINFORCEMENT_LEARNING_CONTROL.md)** (MDPs as dynamical systems, Bellman contractions, policy gradient theorems, Actor-Critic, Hamilton-Jacobi-Bellman PDEs)

