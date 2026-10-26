# Physics-Scaffolded Machine Learning: A First-Principles Graduate Curriculum

[![Curriculum](https://img.shields.io/badge/Curriculum-11%20Stages%20(100%25%20Complete)-success.svg)](CHANGELOG.md)
[![Pages](https://img.shields.io/badge/Total%20Pages-1%2C223%20Pages%20(99%20PDFs)-blue.svg)](#curriculum-architecture--stage-breakdown)
[![Labs](https://img.shields.io/badge/Interactive%20Labs-11%20Jupyter%20Notebooks%20(100%25%20Verified)-green.svg)](#interactive-computational-laboratories)
[![Compiler](https://img.shields.io/badge/LaTeX%20Compiler-Tectonic%20(XeTeX)-purple.svg)](#compilation--build-system)
[![License](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)

An exhaustive, publication-grade, source-grounded Machine Learning curriculum specifically engineered and scaffolded for an MSc/PhD graduate in Theoretical Physics.

Rather than treating modern machine learning algorithms as black-box empirical heuristics, this curriculum rigorously grounds every mathematical object in classical analytical mechanics, statistical thermodynamics, symplectic phase space geometry, non-equilibrium fluctuation theorems, dissipative dynamical systems, and Feynman path integrals.

---

## Curriculum Architecture & Stage Breakdown

The curriculum spans **11 Stages (Stage 0 to Stage 10)**, totaling **1,223 pages across 99 vector PDF documents** and **11 interactive Jupyter notebook laboratories**.

Each stage follows an uncompromising pedagogical standard:
1. **5 Exhaustive Lecture Treatises** (strictly 15–25 pages each), containing self-contained, unabridged first-principles derivations.
2. **1 Analytical Problem Set** featuring advanced multi-part theoretical problems.
3. **1 Complete Solution Set** providing step-by-step master proofs with zero skipped algebra.
4. **1 3-Hour Comprehensive Doctoral Qualifying Examination** (100 points).
5. **1 Official Examination Solution Guide & Rubric** with itemized criteria for partial credit.
6. **1 Interactive Jupyter Notebook Laboratory** verifying theoretical theorems against numerical simulations with 100% passing assertions and populated live outputs.

| Stage | Title | Focus & Physical Scaffold | Documents | Total Pages | Lab Topic |
|---|---|---|---|---|---|
| **0** | **Mathematical Substrate** | Measure theory, Radon-Nikodym, Hilbert spaces, RKHS, statistical manifolds, Fisher metric, symplectic mechanics, convex analysis. | 9 PDFs | 121 Pages | Measure theory & symplectic phase flows |
| **1** | **Statistical Foundations** | Decision theory, Bayes risk, Neyman-Pearson, bias-variance, Gauss-Markov, OLS geometry, KKT duality, Fisher discriminant. | 9 PDFs | 104 Pages | Decision boundaries & LDA geometry |
| **2** | **Learning Theory & Generalization** | PAC learnability, Rademacher complexity, VC dimension, Sauer's lemma, algorithmic stability, benign overfitting, double descent. | 9 PDFs | 110 Pages | Generalization bounds & double descent |
| **3** | **Kernel Methods & RKHS** | Mercer's theorem, Moore-Aronszajn RKHS construction, SVM dual quadratic programs, Representer theorem, Gaussian processes. | 9 PDFs | 114 Pages | Kernel ridge regression & GP regression |
| **4** | **Probabilistic Graphical Models** | Markov random fields, Hammersley-Clifford, d-separation, Bayes ball, sum-product belief propagation, junction tree algorithm. | 9 PDFs | 98 Pages | Exact inference & Loopy BP |
| **5** | **Variational Inference & Thermodynamics** | Variational principles, Helmholtz free energy, mean-field theory, coordinate ascent (CAVI), natural gradient VI, stochastic VI. | 9 PDFs | 105 Pages | Mean-field CAVI on Gaussian mixtures |
| **6** | **MCMC & Symplectic Dynamics** | Detailed balance, Metropolis-Hastings, Hamiltonian Monte Carlo (HMC), symplectic leapfrog integrators, shadow Hamiltonians, NUTS. | 9 PDFs | 107 Pages | Leapfrog integrators & HMC phase space |
| **7** | **Optimization & Loss Surfaces** | Gradient flows, damped oscillators, saddles, random matrices, Wigner semicircles, SGD as Langevin diffusion, adaptive preconditioning. | 9 PDFs | 109 Pages | Saddle-point escapes & Adam dynamics |
| **8** | **Deep Representations & Transformers** | Universal approximation, reverse-mode autodiff, Pontryagin adjoints, geometric deep learning, gauge equivariance, attention algebra, Neural ODEs. | 9 PDFs | 109 Pages | Telgarsky depth separation & Neural ODEs |
| **9** | **Non-Equilibrium Diffusions** | Energy-based models, contrastive divergence, VAEs, pathwise gradients, normalizing flows, score matching, reverse-time diffusion SDEs. | 9 PDFs | 125 Pages | Denoising score matching & VP-SDEs |
| **10** | **Reinforcement Learning & Control** | Dissipative MDPs, Bellman contractions, TD($\lambda$), offline equivalence, policy gradient theorems, TRPO, PPO, continuous HJB PDEs, LQR, path integral control. | 9 PDFs | 121 Pages | Contraction ratios, TD equivalence & MPPI |
| **TOTAL** | **Complete Curriculum** | **Stages 0 through 10** | **99 PDFs** | **1,223 Pages** | **11 Interactive Labs** |

---

## Repository Directory Structure

```
physics-ml-curriculum/
├── compile_materials.sh             # Automated compilation script for all 99 LaTeX documents
├── requirements.txt                 # Python dependencies for laboratories and tools
├── README.md                        # Master curriculum guide and syllabus
├── CHANGELOG.md                     # Version release history
├── .gitignore                       # Clean repository filter (LaTeX aux files, caches)
├── tools/
│   ├── compile_latex.py             # Multi-stage Tectonic LaTeX build orchestrator
│   ├── deep_audit_markdown.py       # Markdown syntax leak scanner for .tex files
│   └── generate_lab_*.py            # First-principles laboratory generators
└── course_materials/
    ├── syllabus/                    # Detailed syllabi and pedagogical roadmaps
    ├── stage_00_mathematical_substrate/
    ├── stage_01_statistical_foundations/
    ├── stage_02_learning_theory_generalization/
    ├── stage_03_kernel_methods_rkhs/
    ├── stage_04_probabilistic_graphical_models/
    ├── stage_05_variational_inference_thermodynamics/
    ├── stage_06_mcmc_hamiltonian_dynamics/
    ├── stage_07_optimization_loss_surfaces/
    ├── stage_08_deep_representations_transformers/
    ├── stage_09_non_equilibrium_diffusions/
    └── stage_10_reinforcement_learning_control/
        ├── lectures/                # 5 exhaustive treatises (15–25 pages each, .tex and .pdf)
        ├── problem_sets/            # Analytical problem set (.tex and .pdf)
        │   └── solutions/           # Unabridged step-by-step master solution set (.tex and .pdf)
        ├── exams/                   # 3-hour doctoral qualifying examination (.tex and .pdf)
        │   └── solutions/           # Official scoring rubric and complete solutions (.tex and .pdf)
        └── notebooks/               # Executable first-principles laboratory (.ipynb)
```

---

## Quickstart & Build Instructions

### 1. Prerequisites
- **LaTeX Compiler:** [Tectonic](https://tectonic-typesetting.github.io/) (modern, self-contained XeTeX engine):
  ```bash
  # macOS (Homebrew)
  brew install tectonic

  # Linux (Ubuntu/Debian)
  curl --proto '=https' --tlsv1.2 -fsSL https://drop-sh.fullyjustified.net | sh
  ```
- **Python Environment:** Python 3.10+ with scientific computing dependencies:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  pip install -r requirements.txt
  ```

### 2. Compiling the Course Materials
The repository includes an automated compilation engine that discovers all 99 LaTeX documents, builds them in parallel or sequentially, and strictly purges all intermediate auxiliary files (`.aux`, `.log`, `.out`, `.toc`, etc.):
```bash
./compile_materials.sh
```
To compile a specific stage (e.g., Stage 10):
```bash
./compile_materials.sh --stage stage_10_reinforcement_learning_control
```

### 3. Running the Interactive Laboratories
Launch Jupyter Notebook to explore the interactive coding labs:
```bash
jupyter notebook course_materials/
```
All notebooks are fully executed and populated with live figures, convergence verification tables, and numerical assertion checks.

---

## Pedagogical Standard & Mathematical Rigor

Every document in this repository adheres to five non-negotiable principles:
1. **Uncompromised Mathematical Completeness:** Every derivation starts from foundational axioms (measure spaces, variational calculus, Hamiltonian dynamics) and proceeds step-by-step without hand-waving or phrases such as "it can be shown that".
2. **Physical Isomorphisms:** Machine learning concepts are presented as realizations of physical principles:
   - *Regularization* $\leftrightarrow$ Minimum energy dissipation & harmonic potential wells.
   - *Loss Surfaces* $\leftrightarrow$ High-dimensional disordered potential energy landscapes.
   - *Markov Decision Processes* $\leftrightarrow$ Discrete dissipative dynamical systems.
   - *Score Matching & Diffusion* $\leftrightarrow$ Non-equilibrium time-reversal Langevin SDEs.
   - *Optimal Control* $\leftrightarrow$ Hamilton-Jacobi analytical mechanics & Feynman path integrals.
3. **Length & Depth:** Every lecture note is a full 15–25 page graduate treatise (average across curriculum: 17.5 pages per lecture).
4. **Zero Markdown Leakage:** All `.tex` sources are strictly audited with AST regex checkers to ensure pristine mathematical typesetting.
5. **Clean Directory Maintenance:** The repository strictly preserves only `.tex`, `.pdf`, and `.ipynb` files, ensuring a clean, distraction-free reading and development experience.

---

## License

This curriculum is distributed under the MIT License. You are free to read, study, compile, fork, and build upon these materials for educational and scientific research purposes.
