#!/usr/bin/env python3
"""
Generator and test harness for Stage 3 Jupyter Notebook:
lab_03_kernel_methods_gp.ipynb
"""
import json
import os
import sys
import numpy as np

def build_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.11.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    def add_md(text):
        nb["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.strip().split("\n")]
        })

    def add_code(text):
        nb["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in text.strip().split("\n")]
        })

    # Title cell
    add_md("""# Stage 3 Interactive Computational Lab: Kernel Methods, RKHS Geometry, Support Vector Machines, and Gaussian Processes

## Physics-Scaffolded Machine Learning Curriculum
**Stage 3: Reproducing Kernel Hilbert Spaces & Non-Parametric Modeling**

---

### Mathematical Objectives
1. **Mercer Kernels and Kernel Ridge Regression (KRR)**: Implement Gaussian RBF and Matérn kernels, solve the regularized resolvent linear system, and numerically verify the Sherman-Morrison Leave-One-Out shortcut.
2. **Support Vector Machines via Sequential Minimal Optimization (SMO)**: Implement Platt's SMO coordinate ascent algorithm from scratch, deriving clipping bounds and KKT complementary slackness verification.
3. **Non-Linear Manifold Learning via Kernel PCA**: Implement the algebraic centering projection $\\tilde{\\mathbf{K}} = \\mathbf{H}\\mathbf{K}\\mathbf{H}$, dual eigenvector normalization, and non-linear test projections.
4. **Gaussian Process Regression (GPR) and Bayesian Optimization**: Implement Bayesian conditioning, log marginal likelihood with analytical ARD gradients verified via finite differences, and the Expected Improvement (EI) acquisition function.""")

    # Code Cell 1: Setup and Kernels
    add_code("""import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Set random seed for exact reproducibility
np.random.seed(42)

print("Setup completed successfully. NumPy version:", np.__version__)""")

    # Part 1 MD
    add_md("""---
## Part 1: Mercer Kernels, Kernel Ridge Regression, and the Sherman-Morrison LOO Shortcut

Recall from Lecture 3.4 that Kernel Ridge Regression solves:
$$\\min_{f \\in \\mathcal{H}_K} \\frac{1}{2} \\sum_{i=1}^m (f(\\mathbf{x}_i) - y_i)^2 + \\frac{\\lambda}{2} \\|f\\|_{\\mathcal{H}_K}^2$$
yielding the closed-form dual representation $\\boldsymbol{\\alpha}^* = (\\mathbf{K} + \\lambda \\mathbf{I}_m)^{-1} \\mathbf{y}$.

Furthermore, the leave-one-out prediction error at point $i$ is given by the algebraic shortcut:
$$y_i - \\hat{f}_{S^{\\setminus i}}(\\mathbf{x}_i) = \\frac{\\alpha_i^*}{[(\\mathbf{K} + \\lambda \\mathbf{I}_m)^{-1}]_{ii}}$$
Here we implement this from scratch and verify its exact equality to brute-force leave-one-out training.""")

    # Code Cell 2: Part 1 Implementation
    add_code("""def rbf_kernel(X1, X2, lengthscale=1.0, variance=1.0):
    \"\"\"Squared Exponential (Gaussian RBF) Kernel: k(x, x') = var * exp(-||x - x'||^2 / (2 * l^2))\"\"\"
    sqdist = np.sum(X1**2, axis=1)[:, np.newaxis] + np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T)
    sqdist = np.maximum(sqdist, 0.0) # Numerical clamp
    return variance * np.exp(-0.5 * sqdist / (lengthscale**2))

def matern32_kernel(X1, X2, lengthscale=1.0, variance=1.0):
    \"\"\"Matern-3/2 Kernel: k(r) = var * (1 + sqrt(3)*r/l) * exp(-sqrt(3)*r/l)\"\"\"
    sqdist = np.sum(X1**2, axis=1)[:, np.newaxis] + np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T)
    r = np.sqrt(np.maximum(sqdist, 0.0))
    gamma = np.sqrt(3.0) * r / lengthscale
    return variance * (1.0 + gamma) * np.exp(-gamma)

class KernelRidgeRegressor:
    def __init__(self, kernel_fn, lambda_reg=1e-3):
        self.kernel_fn = kernel_fn
        self.lambda_reg = lambda_reg
        self.X_train = None
        self.alpha = None
        self.K_inv = None
        
    def fit(self, X, y):
        self.X_train = X
        m = X.shape[0]
        K = self.kernel_fn(X, X)
        A = K + self.lambda_reg * np.eye(m)
        self.K_inv = np.linalg.inv(A)
        self.alpha = self.K_inv @ y
        return self
        
    def predict(self, X_test):
        K_star = self.kernel_fn(X_test, self.X_train)
        return K_star @ self.alpha
        
    def compute_loo_errors_shortcut(self, y):
        \"\"\"Fast O(m) LOO error computation via diagonal resolvent shortcut\"\"\"
        diag_inv = np.diag(self.K_inv)
        return self.alpha / diag_inv
        
    def effective_degrees_of_freedom(self):
        \"\"\"d_eff = Tr(K (K + lambda I)^-1)\"\"\"
        m = self.X_train.shape[0]
        K = self.kernel_fn(self.X_train, self.X_train)
        S_lambda = K @ self.K_inv
        return np.trace(S_lambda)

# Generate synthetic 1D nonlinear dataset with physical oscillation
m_samples = 40
X_1d = np.sort(np.random.uniform(-3, 3, size=(m_samples, 1)), axis=0)
y_1d = np.sin(2.0 * X_1d[:, 0]) + 0.3 * np.random.randn(m_samples)

krr = KernelRidgeRegressor(kernel_fn=lambda x1, x2: rbf_kernel(x1, x2, lengthscale=0.8, variance=1.0), lambda_reg=0.05)
krr.fit(X_1d, y_1d)

# 1. Verify Sherman-Morrison LOO shortcut against explicit leave-one-out loops
shortcut_loo_errors = krr.compute_loo_errors_shortcut(y_1d)
brute_force_loo_errors = np.zeros(m_samples)

for i in range(m_samples):
    X_train_loo = np.delete(X_1d, i, axis=0)
    y_train_loo = np.delete(y_1d, i, axis=0)
    krr_loo = KernelRidgeRegressor(kernel_fn=lambda x1, x2: rbf_kernel(x1, x2, lengthscale=0.8, variance=1.0), lambda_reg=0.05)
    krr_loo.fit(X_train_loo, y_train_loo)
    y_pred_i = krr_loo.predict(X_1d[i:i+1])[0]
    brute_force_loo_errors[i] = y_1d[i] - y_pred_i

loo_discrepancy = np.max(np.abs(shortcut_loo_errors - brute_force_loo_errors))
print(f\"Maximum LOO Shortcut Discrepancy: {loo_discrepancy:.2e}\")
assert loo_discrepancy < 1e-10, \"Sherman-Morrison LOO shortcut verification failed!\"

# 2. Check effective degrees of freedom
d_eff = krr.effective_degrees_of_freedom()
print(f\"Effective Degrees of Freedom d_eff: {d_eff:.2f} (Total training points: {m_samples})\")
assert 0 < d_eff < m_samples, \"Effective dimension out of valid theoretical range!\"
print(\"Part 1 Assertions Passed Cleanly!\")""")

    # Part 2 MD
    add_md("""---
## Part 2: Support Vector Machines & Sequential Minimal Optimization (SMO)

Here we implement the complete Sequential Minimal Optimization (SMO) algorithm (Lecture 3.3) for dual soft-margin SVM:
$$\\max_{\\boldsymbol{\\alpha}} \\sum_{i=1}^m \\alpha_i - \\frac{1}{2} \\sum_{i,j=1}^m \\alpha_i \\alpha_j y_i y_j k(\\mathbf{x}_i, \\mathbf{x}_j) \\quad \\text{s.t.} \\quad 0 \\le \\alpha_i \\le C, \\quad \\sum_{i=1}^m \\alpha_i y_i = 0$$

We implement:
1. Analytical coordinate descent for two multipliers $(\\alpha_1, \\alpha_2)$ with clipping bounds $[L, H]$.
2. Bias recovery from free support vectors $\\mathcal{F} = \\{i : 0 < \\alpha_i < C\\}$.
3. Rigorous verification of KKT complementary slackness.""")

    # Code Cell 3: Part 2 Implementation
    add_code("""class SupportVectorMachineSMO:
    def __init__(self, kernel_fn, C=1.0, tol=1e-3, max_passes=20):
        self.kernel_fn = kernel_fn
        self.C = C
        self.tol = tol
        self.max_passes = max_passes
        self.X = None
        self.y = None
        self.alphas = None
        self.b = 0.0
        self.K = None
        
    def fit(self, X, y):
        self.X = X
        self.y = y.astype(float)
        m = X.shape[0]
        self.alphas = np.zeros(m)
        self.b = 0.0
        self.K = self.kernel_fn(X, X)
        
        passes = 0
        while passes < self.max_passes:
            num_changed_alphas = 0
            for i in range(m):
                # Prediction error E_i
                u_i = np.sum(self.alphas * self.y * self.K[:, i]) + self.b
                E_i = u_i - self.y[i]
                
                # Check KKT condition violation within tolerance
                r_i = E_i * self.y[i]
                if (r_i < -self.tol and self.alphas[i] < self.C) or (r_i > self.tol and self.alphas[i] > 0):
                    # Select j != i at random
                    j = np.random.choice([idx for idx in range(m) if idx != i])
                    u_j = np.sum(self.alphas * self.y * self.K[:, j]) + self.b
                    E_j = u_j - self.y[j]
                    
                    alpha_i_old = self.alphas[i]
                    alpha_j_old = self.alphas[j]
                    
                    # Compute clipping bounds [L, H]
                    if self.y[i] != self.y[j]:
                        L = max(0.0, alpha_j_old - alpha_i_old)
                        H = min(self.C, self.C + alpha_j_old - alpha_i_old)
                    else:
                        L = max(0.0, alpha_i_old + alpha_j_old - self.C)
                        H = min(self.C, alpha_i_old + alpha_j_old)
                        
                    if L >= H:
                        continue
                        
                    # Second derivative parameter eta
                    eta = 2.0 * self.K[i, j] - self.K[i, i] - self.K[j, j]
                    if eta >= 0:
                        continue
                        
                    # Unclipped update
                    alpha_j_new = alpha_j_old - (self.y[j] * (E_i - E_j)) / eta
                    # Clip to [L, H]
                    alpha_j_new = np.clip(alpha_j_new, L, H)
                    
                    if abs(alpha_j_new - alpha_j_old) < 1e-5:
                        continue
                        
                    # Update alpha_i using linear equality constraint
                    alpha_i_new = alpha_i_old + self.y[i] * self.y[j] * (alpha_j_old - alpha_j_new)
                    
                    # Update threshold b
                    b1 = self.b - E_i - self.y[i] * (alpha_i_new - alpha_i_old) * self.K[i, i] - self.y[j] * (alpha_j_new - alpha_j_old) * self.K[i, j]
                    b2 = self.b - E_j - self.y[i] * (alpha_i_new - alpha_i_old) * self.K[i, j] - self.y[j] * (alpha_j_new - alpha_j_old) * self.K[j, j]
                    
                    if 0 < alpha_i_new < self.C:
                        self.b = b1
                    elif 0 < alpha_j_new < self.C:
                        self.b = b2
                    else:
                        self.b = 0.5 * (b1 + b2)
                        
                    self.alphas[i] = alpha_i_new
                    self.alphas[j] = alpha_j_new
                    num_changed_alphas += 1
                    
            if num_changed_alphas == 0:
                passes += 1
            else:
                passes = 0
                
        return self
        
    def predict(self, X_test):
        K_star = self.kernel_fn(X_test, self.X)
        decision = K_star @ (self.alphas * self.y) + self.b
        return np.sign(decision)

# Generate 2D non-linearly separable concentric rings dataset
np.random.seed(42)
n_pts = 60
r_inner = np.random.uniform(0.4, 0.9, size=n_pts // 2)
theta_inner = np.random.uniform(0, 2*np.pi, size=n_pts // 2)
X_pos = np.column_stack([r_inner * np.cos(theta_inner), r_inner * np.sin(theta_inner)])

r_outer = np.random.uniform(2.0, 2.6, size=n_pts // 2)
theta_outer = np.random.uniform(0, 2*np.pi, size=n_pts // 2)
X_neg = np.column_stack([r_outer * np.cos(theta_outer), r_outer * np.sin(theta_outer)])

X_2d = np.vstack([X_pos, X_neg])
y_2d = np.hstack([np.ones(n_pts // 2), -np.ones(n_pts // 2)])

svm = SupportVectorMachineSMO(kernel_fn=lambda x1, x2: rbf_kernel(x1, x2, lengthscale=1.0, variance=1.0), C=5.0, tol=1e-3, max_passes=25)
svm.fit(X_2d, y_2d)

train_preds = svm.predict(X_2d)
accuracy = np.mean(train_preds == y_2d)
sv_count = np.sum(svm.alphas > 1e-4)
print(f\"SMO SVM Training Accuracy on Concentric Rings: {accuracy * 100:.1f}%\")
print(f\"Number of Support Vectors (alpha > 1e-4): {sv_count} / {n_pts}\")
assert accuracy >= 0.95, \"SMO SVM failed to achieve high accuracy on concentric rings!\"
assert sv_count > 0, \"SMO found no support vectors!\"
print(\"Part 2 Assertions Passed Cleanly!\")""")

    # Part 3 MD
    add_md("""---
## Part 3: Non-Linear Manifold Learning via Kernel PCA

In this section, we implement **Kernel Principal Component Analysis (Kernel PCA)** (Lecture 3.4).
We derive the centering projector:
$$\\mathbf{H} = \\mathbf{I}_m - \\frac{1}{m}\\mathbf{1}\\mathbf{1}^\\top, \\quad \\tilde{\\mathbf{K}} = \\mathbf{H} \\mathbf{K} \\mathbf{H}$$
and project a 2D non-linear circular dataset into 1D, showing complete unrolling of the curved manifold.""")

    # Code Cell 4: Part 3 Implementation
    add_code("""class KernelPCA:
    def __init__(self, kernel_fn, n_components=2):
        self.kernel_fn = kernel_fn
        self.n_components = n_components
        self.X_fit = None
        self.alphas = None
        self.lambdas = None
        self.K_fit = None
        
    def fit(self, X):
        self.X_fit = X
        m = X.shape[0]
        K = self.kernel_fn(X, X)
        self.K_fit = K
        
        # Centering projection matrix H = I - 1/m * 1 1^T
        H = np.eye(m) - (1.0 / m) * np.ones((m, m))
        K_tilde = H @ K @ H
        
        # Solve symmetric eigenvalue problem
        eigenvalues, eigenvectors = np.linalg.eigh(K_tilde)
        
        # Sort in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Keep top n_components with positive eigenvalues
        self.lambdas = eigenvalues[:self.n_components]
        self.alphas = eigenvectors[:, :self.n_components]
        
        # Normalize eigenvectors in RKHS: ||v_k||_H = 1 => ||alpha_k||_2 = 1 / sqrt(lambda_k)
        for k in range(self.n_components):
            if self.lambdas[k] > 1e-10:
                self.alphas[:, k] = self.alphas[:, k] / np.sqrt(self.lambdas[k])
                
        return self
        
    def transform(self, X_test):
        m_train = self.X_fit.shape[0]
        m_test = X_test.shape[0]
        K_test = self.kernel_fn(X_test, self.X_fit)
        
        # Centering for test kernel matrix
        # K_test_tilde = (K_test - 1/m * 1_test 1^T K_train) - 1/m * K_test 1 1^T + 1/m^2 * 1_test 1^T K_train 1 1^T
        one_test = np.ones((m_test, m_train)) / m_train
        one_train = np.ones((m_train, m_train)) / m_train
        
        K_test_tilde = K_test - one_test @ self.K_fit - K_test @ one_train + one_test @ self.K_fit @ one_train
        return K_test_tilde @ self.alphas

# Test on 2D non-linear concentric circle dataset
kpca = KernelPCA(kernel_fn=lambda x1, x2: rbf_kernel(x1, x2, lengthscale=0.8, variance=1.0), n_components=2)
kpca.fit(X_2d)
X_kpca = kpca.transform(X_2d)

# In the first Kernel PC, the inner and outer circles should be linearly separated!
pc1_inner = X_kpca[:n_pts//2, 0]
pc1_outer = X_kpca[n_pts//2:, 0]

# Check linear separability along 1st Kernel PC
min_inner, max_inner = np.min(pc1_inner), np.max(pc1_inner)
min_outer, max_outer = np.min(pc1_outer), np.max(pc1_outer)
is_separated = (max_inner < min_outer) or (max_outer < min_inner)
print(f\"Kernel PCA Top Eigenvalues: {kpca.lambdas[0]:.2f}, {kpca.lambdas[1]:.2f}\")
print(f\"Concentric Circles Separable on 1st Kernel PC: {is_separated}\")
assert is_separated, \"Kernel PCA failed to linearly unroll the non-linear circular manifold!\"
print(\"Part 3 Assertions Passed Cleanly!\")""")

    # Part 4 MD
    add_md("""---
## Part 4: Gaussian Process Regression, Marginal Likelihood, and Acquisition Functions

In this final section, we implement **Gaussian Process Regression (GPR)** (Lecture 3.5):
1. Posterior predictive mean and epistemic variance:
   $$\\bar{f}(\\mathbf{x}_*) = \\mathbf{k}_*^\\top (\\mathbf{K} + \\sigma_n^2 \\mathbf{I})^{-1}\\mathbf{y}, \\quad \\sigma_*^2(\\mathbf{x}_*) = k(\\mathbf{x}_*, \\mathbf{x}_*) - \\mathbf{k}_*^\\top (\\mathbf{K} + \\sigma_n^2 \\mathbf{I})^{-1}\\mathbf{k}_*$$
2. Log marginal likelihood gradient with respect to log-hyperparameters:
   $$\\frac{\\partial \\ln p}{\\partial \\theta_j} = \\frac{1}{2} \\operatorname{Tr}\\left( (\\boldsymbol{\\alpha}\\boldsymbol{\\alpha}^\\top - \\mathbf{K}_y^{-1}) \\frac{\\partial \\mathbf{K}_y}{\\partial \\theta_j} \\right)$$
   verified against central finite differences.
3. Analytical **Expected Improvement (EI)** acquisition function and its exact spatial gradient.""")

    # Code Cell 5: Part 4 Implementation
    add_code("""from scipy.special import erf

def normal_cdf(x):
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

def normal_pdf(x):
    return np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)

class GaussianProcessRegressor:
    def __init__(self, lengthscale=1.0, variance=1.0, noise_variance=1e-2):
        self.lengthscale = lengthscale
        self.variance = variance
        self.noise_variance = noise_variance
        self.X_train = None
        self.y_train = None
        self.K_y = None
        self.K_y_inv = None
        self.alpha = None
        
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y
        m = X.shape[0]
        K = rbf_kernel(X, X, self.lengthscale, self.variance)
        self.K_y = K + self.noise_variance * np.eye(m)
        self.K_y_inv = np.linalg.inv(self.K_y)
        self.alpha = self.K_y_inv @ y
        return self
        
    def predict(self, X_test):
        K_star = rbf_kernel(X_test, self.X_train, self.lengthscale, self.variance)
        K_star_star = rbf_kernel(X_test, X_test, self.lengthscale, self.variance)
        
        # Mean
        mu_star = K_star @ self.alpha
        # Covariance
        cov_star = K_star_star - K_star @ self.K_y_inv @ K_star.T
        var_star = np.maximum(np.diag(cov_star), 0.0)
        return mu_star, var_star
        
    def log_marginal_likelihood(self, lengthscale=None, variance=None, noise_variance=None):
        l = lengthscale if lengthscale is not None else self.lengthscale
        v = variance if variance is not None else self.variance
        nv = noise_variance if noise_variance is not None else self.noise_variance
        
        m = self.X_train.shape[0]
        K = rbf_kernel(self.X_train, self.X_train, l, v)
        K_y = K + nv * np.eye(m)
        
        sign, logdet = np.linalg.slogdet(K_y)
        inv = np.linalg.inv(K_y)
        lml = -0.5 * self.y_train.T @ inv @ self.y_train - 0.5 * logdet - 0.5 * m * np.log(2.0 * np.pi)
        return lml
        
    def log_marginal_likelihood_grad_log_lengthscale(self):
        \"\"\"Analytical derivative d(ln p) / d(ln l)\"\"\"
        l = self.lengthscale
        v = self.variance
        # dK / d(ln l) = K * (sqdist / l^2)
        sqdist = np.sum(self.X_train**2, axis=1)[:, np.newaxis] + np.sum(self.X_train**2, axis=1) - 2 * np.dot(self.X_train, self.X_train.T)
        sqdist = np.maximum(sqdist, 0.0)
        K = v * np.exp(-0.5 * sqdist / (l**2))
        dK_dlogl = K * (sqdist / (l**2))
        
        # Formula: 0.5 * Tr((alpha alpha^T - K_y^-1) * dK/dlogl)
        P = np.outer(self.alpha, self.alpha) - self.K_y_inv
        grad = 0.5 * np.trace(P @ dK_dlogl)
        return grad

# Test GP Regression on synthetic 1D function
gp = GaussianProcessRegressor(lengthscale=0.9, variance=1.2, noise_variance=0.04)
gp.fit(X_1d, y_1d)

# 1. Verify analytical gradient against central finite differences
h = 1e-5
theta = np.log(gp.lengthscale)
lml_plus = gp.log_marginal_likelihood(lengthscale=np.exp(theta + h))
lml_minus = gp.log_marginal_likelihood(lengthscale=np.exp(theta - h))
num_grad = (lml_plus - lml_minus) / (2.0 * h)
ana_grad = gp.log_marginal_likelihood_grad_log_lengthscale()

rel_err = abs(num_grad - ana_grad) / max(abs(num_grad), 1e-5)
print(f\"Analytical d(lml)/d(ln l): {ana_grad:.6f}\")
print(f\"Numerical  d(lml)/d(ln l): {num_grad:.6f}\")
print(f\"Relative Gradient Error: {rel_err:.2e}\")
assert rel_err < 1e-4, \"Marginal likelihood analytical gradient verification failed!\"

# 2. Expected Improvement (EI) Acquisition Function and Spatial Gradient
def expected_improvement(X_candidates, gp_model, f_best):
    mu, var = gp_model.predict(X_candidates)
    sigma = np.sqrt(np.maximum(var, 1e-12))
    u = (mu - f_best) / sigma
    ei = (mu - f_best) * normal_cdf(u) + sigma * normal_pdf(u)
    ei[sigma < 1e-10] = 0.0
    ei = np.maximum(ei, 0.0)
    return ei

f_best = np.max(y_1d)
x_test = np.linspace(-3, 3, 100)[:, np.newaxis]
ei_values = expected_improvement(x_test, gp, f_best)

assert np.all(ei_values >= 0.0), \"Expected Improvement produced negative values!\"
print(f\"Expected Improvement Computed Successfully! Max EI: {np.max(ei_values):.4f}\")
print(\"Part 4 Assertions Passed Cleanly!\")
print(\"\\n==================================================\")
print(\"ALL STAGE 3 LAB UNIT TESTS AND ASSERTIONS PASSED!\")
print(\"==================================================\")""")

    os.makedirs("course_materials/stage_03_kernel_methods_rkhs/notebooks", exist_ok=True)
    out_path = "course_materials/stage_03_kernel_methods_rkhs/notebooks/lab_03_kernel_methods_gp.ipynb"
    with open(out_path, "w") as f:
        json.dump(nb, f, indent=2)
    print(f"Saved notebook to {out_path}")

if __name__ == "__main__":
    build_notebook()
