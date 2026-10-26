# Course 1: Statistical Foundations & Geometric Learning

**Level:** Foundational (Physics Graduate Level)  
**Target Learner:** Physicist with background in Classical Mechanics, Vector Calculus, and Linear Algebra.  
**Pedagogical Objective:** Formulate supervised learning, empirical risk, and generalization not as empirical heuristics, but as variational problems on functional spaces and constrained geometric optimization.  
**Corpus Evidence Base:** Grounded in `machinlenin_kb` via Hastie et al. (*ESL*), Bishop (*PRML*), Mohri et al. (*Foundations of ML*), Calin (*Deep Learning Architectures*), and *Math-Deep*.

---

## Module 1: Empirical Risk Minimization & The Energetic Bias-Variance Decomposition

### 1.1 Conceptual Framework & Physics Analogy
In classical thermodynamics, free energy decomposes into internal energy and entropy ($F = U - T S$). Analogously, the expected generalization error under a squared-error loss decomposes into:
$$\mathbb{E}_{\mathcal{D}} \left[ (y - \hat{f}(x; \mathcal{D}))^2 \right] = \underbrace{\text{Bias}^2(\hat{f}(x))}_{\text{Systematic error}} + \underbrace{\text{Var}(\hat{f}(x))}_{\text{Thermal/sample fluctuations}} + \underbrace{\sigma^2}_{\text{Irreducible noise}}$$
Overfitting corresponds to a "low-temperature" state where the model freezes into the accidental fluctuations of the training sample $\mathcal{D}$, destroying generalization.

### 1.2 Learning Objectives
1. Derive the three-term Bias-Variance decomposition from first principles for arbitrary estimators.
2. Formulate Empirical Risk Minimization (ERM) as the sample average approximation of functional expected loss.
3. Prove that ordinary least squares (OLS) is the Best Linear Unbiased Estimator (Gauss-Markov Theorem).

### 1.3 Key Mathematical Derivations
- **Bias-Variance Expansion:**
  Let $y = f(x) + \epsilon$ with $\mathbb{E}[\epsilon] = 0$ and $\text{Var}(\epsilon) = \sigma^2$.
  $$\mathbb{E}_{\mathcal{D}} \left[ (\hat{f}(x) - y)^2 \right] = \left( \mathbb{E}_{\mathcal{D}}[\hat{f}(x)] - f(x) \right)^2 + \mathbb{E}_{\mathcal{D}} \left[ (\hat{f}(x) - \mathbb{E}_{\mathcal{D}}[\hat{f}(x)])^2 \right] + \sigma^2$$
- **Normal Equations via Matrix Calculus:**
  $$\mathcal{L}(\mathbf{w}) = \frac{1}{2N} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 \implies \nabla_{\mathbf{w}} \mathcal{L} = \frac{1}{N} \mathbf{X}^T (\mathbf{X}\mathbf{w} - \mathbf{y}) = \mathbf{0} \implies \mathbf{w}^* = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

### 1.4 Textbook Source Citations
- **Hastie, Tibshirani, Friedman (*ESL*):** Chapter 2.4 (*Statistical Decision Theory*), Chapter 7.2–7.3 (*Bias, Variance and Model Complexity*), pp. 219–223. (`trevor_hastie_robert_tibshirani_jerome_friedman_th`)
- **Bishop (*PRML*):** Chapter 1.5 (*Decision Theory*), Chapter 3.1–3.2 (*Linear Basis Function Models & Bias-Variance Decomposition*), pp. 147–152. (`bishop_pattern_recognition_and_machine_learning_sp`)

---

## Module 2: Convex Optimization & Karush-Kuhn-Tucker (KKT) Lagrangian Duality

### 2.1 Conceptual Framework & Physics Analogy
In classical mechanics, holonomic constraints $g_i(q) = 0$ and unilateral constraints $h_j(q) \le 0$ are solved via Lagrange multipliers $\lambda_i, \mu_j$. The multipliers represent the physical constraint forces required to keep a particle on the manifold. In machine learning, KKT multipliers enforce classification margins and parameter bounds ($L_1$/$L_2$ balls).

### 2.2 Learning Objectives
1. State the primal and dual forms of convex optimization problems.
2. Prove the Karush-Kuhn-Tucker (KKT) necessary and sufficient optimality conditions.
3. Formulate the Lagrange dual function and prove weak and strong duality (Slater's condition).

### 2.3 Key Mathematical Derivations
- **Primal Problem:**
  $$\min_{\mathbf{w}} f_0(\mathbf{w}) \quad \text{s.t.} \quad f_i(\mathbf{w}) \le 0 \; (i=1,\dots,m), \quad h_j(\mathbf{w}) = 0 \; (j=1,\dots,p)$$
- **Lagrangian & Dual Function:**
  $$\mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f_0(\mathbf{w}) + \sum_{i=1}^m \lambda_i f_i(\mathbf{w}) + \sum_{j=1}^p \nu_j h_j(\mathbf{w}), \quad g(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{w}} \mathcal{L}(\mathbf{w}, \boldsymbol{\lambda}, \boldsymbol{\nu})$$
- **KKT Conditions:**
  $$\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}, \quad f_i(\mathbf{w}^*) \le 0, \quad \lambda_i^* \ge 0, \quad \lambda_i^* f_i(\mathbf{w}^*) = 0 \quad (\text{Complementary Slackness})$$

### 2.4 Textbook Source Citations
- **Math-Deep:** Chapter 50 (*Introduction to Nonlinear Optimization*), pp. 1775–1785. (`math_deeppdf`)
- **Calin (*Deep Learning Architectures*):** Chapter 2 (*Optimization on Manifolds*), pp. 45–60. (`springer_series_in_the_data_sciences_ovidiu_calin_`)
- **Bishop (*PRML*):** Appendix E (*Lagrange Multipliers*), pp. 707–710. (`bishop_pattern_recognition_and_machine_learning_sp`)

---

## Module 3: Support Vector Machines & The Dual Lagrangian Representation

### 3.1 Conceptual Framework & Physics Analogy
The maximum-margin hyperplane is the mechanical equilibrium of two opposing rigid plates compressing a set of elastic springs located at the closest data points (the support vectors). Only points with non-zero constraint forces ($\alpha_n > 0$) determine the decision boundary.

### 3.2 Learning Objectives
1. Formulate the hard-margin and soft-margin SVM optimization problems.
2. Derive the Wolfe dual maximization problem using KKT conditions.
3. Explain why the dual solution depends strictly on inner products $\langle \mathbf{x}_i, \mathbf{x}_j \rangle$, enabling the kernel trick.

### 3.3 Key Mathematical Derivations
- **Primal Soft-Margin SVM:**
  $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{n=1}^N \xi_n \quad \text{s.t.} \quad t_n (\mathbf{w}^T \phi(\mathbf{x}_n) + b) \ge 1 - \xi_n, \quad \xi_n \ge 0$$
- **Wolfe Dual Formulation:**
  $$\max_{\boldsymbol{\alpha}} \sum_{n=1}^N \alpha_n - \frac{1}{2} \sum_{n=1}^N \sum_{m=1}^N \alpha_n \alpha_m t_n t_m k(\mathbf{x}_n, \mathbf{x}_m) \quad \text{s.t.} \quad 0 \le \alpha_n \le C, \quad \sum_{n=1}^N \alpha_n t_n = 0$$

### 3.4 Textbook Source Citations
- **Bishop (*PRML*):** Chapter 7.1 (*Maximum Margin Classifiers*), pp. 325–339. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Hastie et al. (*ESL*):** Chapter 12.2–12.3 (*Support Vector Classifiers & Machines*), pp. 417–426. (`trevor_hastie_robert_tibshirani_jerome_friedman_th`)

---

## Module 4: Reproducing Kernel Hilbert Spaces (RKHS) & Mercer's Theorem

### 4.1 Conceptual Framework & Physics Analogy
In quantum mechanics, a state vector $|\psi\rangle$ is represented in continuous coordinates through the completeness relation $\int |x\rangle \langle x| dx = \mathbb{I}$, with inner products given by kernel propagators $K(x, x') = \langle x | x' \rangle$. In machine learning, Mercer kernels construct infinite-dimensional Hilbert spaces where non-linear boundaries become linear hyperplanes.

### 4.2 Learning Objectives
1. Define positive semi-definite kernels and formulate Mercer's Theorem.
2. State and prove the Moore-Aronszajn Theorem establishing the uniqueness of an RKHS for a positive definite kernel.
3. Prove the Riesz Representation Theorem and the Reproducing Property: $\langle f, K(\cdot, x) \rangle_{\mathcal{H}} = f(x)$.
4. Prove the Representer Theorem showing that empirical minimizers are finite linear combinations of kernel evaluations.

### 4.3 Textbook Source Citations
- **Mohri et al. (*Foundations of Machine Learning*):** Chapter 5 (*Kernel Methods*), Chapter 6 (*Rademacher Complexity and Margin Bounds*), pp. 103–138. (`mohri_mehryar_afshin_rostamizadeh_and_ameet_talwal`)
- **Bishop (*PRML*):** Chapter 6.1–6.2 (*Kernel Methods & Dual Representations*), pp. 291–303. (`bishop_pattern_recognition_and_machine_learning_sp`)

---

## Module 5: Statistical Learning Theory & Generalization Bounds

### 5.1 Learning Objectives
1. Formalize Probably Approximately Correct (PAC) learnability.
2. Define Rademacher Complexity and derive uniform deviation generalization bounds:
   $$R(h) \le \hat{R}_S(h) + 2 \mathcal{R}_S(\mathcal{H}) + 3 \sqrt{\frac{\ln(2/\delta)}{2m}}$$
3. Connect VC-dimension, growth functions, and Sauer's Lemma to degrees of freedom in physical models.

### 5.2 Textbook Source Citations
- **Mohri et al. (*Foundations of ML*):** Chapter 2–3 (*PAC Model & Rademacher Complexity*), pp. 11–64. (`mohri_mehryar_afshin_rostamizadeh_and_ameet_talwal`)
- **Shalev-Shwartz & Ben-David (*Understanding ML*):** Chapter 3–6 (*ERM, PAC, Non-Uniform Learnability, VC Dimension*), pp. 29–78. (`understanding_machine_learning_theory_algorithmspd`)
