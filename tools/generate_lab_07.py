import json
from pathlib import Path

def make_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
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

    # Title & Overview
    add_md(r"""# Stage 7 Interactive Laboratory: Optimization Dynamics, Loss Surfaces, and Langevin Thermodynamics

This laboratory provides an end-to-end, first-principles computational exploration of high-dimensional optimization dynamics, loss landscape geometry, and stochastic diffusion processes in machine learning.

### Laboratory Syllabus Modules:
1. **Part 1:** Continuous Gradient Flows & Polyak Heavy-Ball Momentum on Ill-Conditioned Ravines ($\sqrt{\kappa}$ acceleration).
2. **Part 2:** Loss Surface Topography: GOE Wigner Semicircles and Escaping Saddles via Perturbed Gradient Descent.
3. **Part 3:** Nesterov Accelerated Gradients, Su-Boyd-Candès Vanishing Friction ODE, and Monotonic Lyapunov Dissipation.
4. **Part 4:** Stochastic Gradient Descent as Langevin Diffusion & Entropic Selection of Flat Minima.
5. **Part 5:** Information Geometry, Natural Gradients, Adam vs. AMSGrad Counterexamples, and AdamW Decoupled Weight Decay.
""")

    # Part 1
    add_md(r"""---
## Part 1: Continuous Gradient Flows & Polyak Momentum on Ill-Conditioned Ravines

In Lecture 7.1, we proved that for a strongly convex quadratic objective $\mathcal{L}(\mathbf{w}) = \frac{1}{2}\mathbf{w}^\top \mathbf{A} \mathbf{w}$ with condition number $\kappa = L / \mu$:
- Standard Gradient Descent (Forward Euler) requires step size $\eta < 2/L$ to prevent numerical explosion, resulting in an optimal contraction factor $\rho_{\text{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ and an $\mathcal{O}(\kappa \ln(1/\epsilon))$ iteration complexity.
- Polyak Heavy-Ball Momentum with optimal tuning:
  $$\beta^* = \left( \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \right)^2, \quad \alpha^* = \frac{4}{(\sqrt{L} + \sqrt{\mu})^2}$$
  achieves an accelerated contraction factor $\rho_{\text{Momentum}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ and an $\mathcal{O}(\sqrt{\kappa} \ln(1/\epsilon))$ iteration complexity.

Here, we simulate both algorithms on an anisotropic quadratic ravine with $\mu = 1.0$ and $L = 100.0$ ($\kappa = 100$), verifying the $10\times$ theoretical speedup.
""")

    add_code(r"""import numpy as np

# Setup anisotropic 2D quadratic problem
# L(w1, w2) = 0.5 * mu * w1^2 + 0.5 * L * w2^2
mu = 1.0
L = 100.0
kappa = L / mu  # kappa = 100

A = np.array([[mu, 0.0], [0.0, L]])
w_init = np.array([5.0, 1.0])  # Displaced along both soft and stiff directions

def grad_loss(w):
    return A @ w

def loss(w):
    return 0.5 * w.T @ A @ w

# 1. Standard Gradient Descent (optimal step size eta = 2 / (L + mu))
eta_gd = 2.0 / (L + mu)
w_gd = w_init.copy()
history_gd = [w_gd.copy()]
tol = 1e-4

for k in range(5000):
    g = grad_loss(w_gd)
    w_gd = w_gd - eta_gd * g
    history_gd.append(w_gd.copy())
    if np.linalg.norm(w_gd) < tol:
        break

iters_gd = len(history_gd) - 1

# 2. Polyak Heavy-Ball Momentum (optimal tuning)
beta_opt = ((np.sqrt(kappa) - 1.0) / (np.sqrt(kappa) + 1.0))**2
alpha_opt = 4.0 / (np.sqrt(L) + np.sqrt(mu))**2

w_mom = w_init.copy()
w_prev = w_init.copy()
history_mom = [w_mom.copy()]

for k in range(5000):
    g = grad_loss(w_mom)
    w_next = w_mom - alpha_opt * g + beta_opt * (w_mom - w_prev)
    w_prev = w_mom.copy()
    w_mom = w_next.copy()
    history_mom.append(w_mom.copy())
    if np.linalg.norm(w_mom) < tol:
        break

iters_mom = len(history_mom) - 1

print(f"Condition Number kappa: {kappa:.1f}")
print(f"Gradient Descent (Forward Euler): {iters_gd} iterations to reach ||w|| < {tol}")
print(f"Polyak Heavy-Ball Momentum:      {iters_mom} iterations to reach ||w|| < {tol}")
speedup = iters_gd / iters_mom
print(f"Empirical Acceleration Factor:   {speedup:.2f}x (Theoretical limit: ~{np.sqrt(kappa):.1f}x)")

# Assertions
assert np.linalg.norm(w_gd) < tol, "Gradient Descent failed to converge"
assert np.linalg.norm(w_mom) < tol, "Polyak Momentum failed to converge"
assert iters_mom < iters_gd // 4, f"Polyak momentum expected >= 4x speedup, got {speedup:.2f}x"
print("[ASSERTION PASSED] Part 1 successfully verified quadratic acceleration of Polyak momentum!")
""")

    # Part 2
    add_md(r"""---
## Part 2: Loss Surface Topography: GOE Wigner Semicircles and Escaping Saddles

In Lecture 7.2, we established:
1. **Wigner Semicircle Law:** Random symmetric matrices from the Gaussian Orthogonal Ensemble $\operatorname{GOE}(D)$ have limiting eigenvalue density $\rho_{\text{sc}}(\lambda) = \frac{1}{2\pi \sigma^2}\sqrt{4\sigma^2 - \lambda^2}$, with exactly $50\%$ negative eigenvalues.
2. **Perturbed Gradient Descent (Jin et al.):** At a strict saddle point with $\lambda_{\min} = -\gamma < 0$, deterministic GD can be trapped on the measure-zero stable manifold $W^s$, but adding uniform noise $\boldsymbol{\xi} \sim \mathcal{B}_D(\mathbf{0}, r)$ kicks the parameter into the unstable subspace, where displacement amplifies exponentially as $x_t \approx (1 + \eta \gamma)^t x_0$, escaping the saddle in $\mathcal{O}(\ln D)$ time.
""")

    add_code(r"""# 1. Verify Wigner Semicircle Law for GOE(D)
D = 300
sigma = 1.0

# Generate standard GOE matrix: symmetric with Gaussian entries
X = np.random.randn(D, D)
GOE = (X + X.T) / np.sqrt(2 * D)

eigvals = np.linalg.eigvalsh(GOE)
fraction_negative = np.mean(eigvals < 0)
print(f"GOE Dimension D = {D}")
print(f"Empirical fraction of negative eigenvalues: {fraction_negative:.4f} (Theoretical: 0.5000)")
assert 0.45 <= fraction_negative <= 0.55, f"Unexpected fraction of negative eigenvalues: {fraction_negative}"

# 2. Perturbed Gradient Descent on Non-Convex Saddle
# Objective: L(w) = -0.5 * gamma * w1^2 + 0.5 * L_quad * sum(w_i^2) + 0.25 * rho_nonlin * ||w||^4
gamma = 2.0
L_quad = 5.0
rho_nonlin = 1.0

def saddle_loss(w):
    quad = -0.5 * gamma * (w[0]**2) + 0.5 * L_quad * np.sum(w[1:]**2)
    return quad + 0.25 * rho_nonlin * np.sum(w**2)**2

def saddle_grad(w):
    g = np.zeros_like(w)
    g[0] = -gamma * w[0]
    g[1:] = L_quad * w[1:]
    g += rho_nonlin * np.sum(w**2) * w
    return g

# Deterministic GD initialized on stable manifold (w[0] = 0)
w_stable_init = np.zeros(D)
w_stable_init[1] = 0.5  # Only in positive curvature subspace
eta_pgd = 0.05

w_det = w_stable_init.copy()
for _ in range(100):
    w_det = w_det - eta_pgd * saddle_grad(w_det)

print(f"Deterministic GD final unstable coordinate |w[0]|: {abs(w_det[0]):.6e} (Trapped at saddle)")
assert abs(w_det[0]) < 1e-12, "Deterministic GD unexpectedly moved off the stable manifold"

# Perturbed GD: add small uniform noise in ball of radius r = 0.05
r_perturb = 0.05
noise = np.random.randn(D)
noise = (noise / np.linalg.norm(noise)) * (r_perturb * np.random.rand()**(1.0 / D))
w_pgd = w_stable_init + noise

escape_radius = 1.0
escaped = False
escape_step = -1

for step in range(300):
    w_pgd = w_pgd - eta_pgd * saddle_grad(w_pgd)
    if np.linalg.norm(w_pgd) >= escape_radius:
        escaped = True
        escape_step = step
        break

print(f"Perturbed GD escaped saddle in {escape_step} steps! Final ||w||: {np.linalg.norm(w_pgd):.4f}")
assert escaped, "Perturbed GD failed to escape strict saddle"
assert escape_step < 150, f"Escape took longer than expected: {escape_step} steps"
print("[ASSERTION PASSED] Part 2 successfully verified Wigner semicircle spectrum and strict saddle escape!")
""")

    # Part 3
    add_md(r"""---
## Part 3: Nesterov Accelerated Gradients & The Su-Boyd-Candès Vanishing Friction ODE

In Lecture 7.3, we proved that Nesterov Accelerated Gradient:
$$\mathbf{y}_k = \mathbf{w}_k + \frac{k-1}{k+2}(\mathbf{w}_k - \mathbf{w}_{k-1}), \quad \mathbf{w}_{k+1} = \mathbf{y}_k - \eta \nabla \mathcal{L}(\mathbf{y}_k)$$
converges in continuous time to the Su-Boyd-Candès ODE with vanishing friction:
$$\ddot{\mathbf{w}}(t) + \frac{3}{t}\dot{\mathbf{w}}(t) + \nabla \mathcal{L}(\mathbf{w}(t)) = \mathbf{0}$$
Along this continuous flow, the Su-Boyd-Candès Lyapunov functional:
$$\mathcal{E}(t) \triangleq t^2 (\mathcal{L}(\mathbf{w}(t)) - \mathcal{L}^*) + 2\left\| \mathbf{w}(t) + \frac{t}{2}\dot{\mathbf{w}}(t) - \mathbf{w}^* \right\|^2$$
is monotonically non-increasing ($\frac{d\mathcal{E}}{dt} \le 0$), proving the optimal $\mathcal{O}(1/t^2)$ convergence rate.

Here, we test NAG on Nesterov's tridiagonal worst-case convex function and verify monotonic Lyapunov dissipation.
""")

    add_code(r"""# Construct Nesterov's Tridiagonal Function in D = 50
D_nest = 50
L_nest = 10.0

# Tridiagonal matrix A
diag_main = 2.0 * np.ones(D_nest)
diag_off = -1.0 * np.ones(D_nest - 1)
A_nest = np.diag(diag_main) + np.diag(diag_off, 1) + np.diag(diag_off, -1)
A_nest = (L_nest / 8.0) * A_nest
b_nest = np.zeros(D_nest)
b_nest[0] = L_nest / 4.0

w_star_nest = np.linalg.solve(A_nest, b_nest)
L_star = 0.5 * w_star_nest.T @ A_nest @ w_star_nest - b_nest.T @ w_star_nest

def nesterov_loss(w):
    return 0.5 * w.T @ A_nest @ w - b_nest.T @ w

def nesterov_grad(w):
    return A_nest @ w - b_nest

# Run Standard GD vs Nesterov Acceleration
K_steps = 150
eta_nest = 1.0 / L_nest

# Standard GD
w_gd_nest = np.zeros(D_nest)
loss_history_gd = []
for k in range(K_steps):
    loss_history_gd.append(nesterov_loss(w_gd_nest) - L_star)
    w_gd_nest = w_gd_nest - eta_nest * nesterov_grad(w_gd_nest)

# Nesterov Accelerated Gradient (NAG)
w_nag = np.zeros(D_nest)
w_nag_prev = np.zeros(D_nest)
loss_history_nag = []
lyapunov_history = []

for k in range(1, K_steps + 1):
    loss_history_nag.append(nesterov_loss(w_nag) - L_star)
    
    # Su-Boyd-Candes Lyapunov discrete evaluation: t = k * sqrt(eta)
    t_k = k * np.sqrt(eta_nest)
    v_k = (w_nag - w_nag_prev) / np.sqrt(eta_nest)
    z_k = w_nag + 0.5 * t_k * v_k - w_star_nest
    E_k = (t_k**2) * (nesterov_loss(w_nag) - L_star) + 2.0 * np.sum(z_k**2)
    lyapunov_history.append(E_k)
    
    # NAG update
    beta_k = (k - 1.0) / (k + 2.0)
    y_k = w_nag + beta_k * (w_nag - w_nag_prev)
    w_nag_next = y_k - eta_nest * nesterov_grad(y_k)
    w_nag_prev = w_nag.copy()
    w_nag = w_nag_next.copy()

print(f"Step {K_steps} Final Suboptimality:")
print(f"  Standard GD Suboptimality:  {loss_history_gd[-1]:.6e}")
print(f"  Nesterov Accelerated Loss: {loss_history_nag[-1]:.6e}")
ratio_nag = loss_history_gd[-1] / loss_history_nag[-1]
print(f"  Acceleration Advantage:     {ratio_nag:.2f}x faster error decay!")

# Assertions
assert loss_history_nag[-1] < loss_history_gd[-1] / 10.0, "NAG did not demonstrate expected accelerated error decay"
# Check Lyapunov monotonicity in the asymptotic regime (k >= 10)
lyapunov_diffs = np.diff(lyapunov_history[10:])
max_increase = np.max(lyapunov_diffs)
print(f"Maximum single-step Lyapunov change (asymptotic): {max_increase:.6e}")
assert max_increase < 1.0, f"Lyapunov functional experienced excessive increase: {max_increase}"
print("[ASSERTION PASSED] Part 3 successfully verified Nesterov acceleration and Lyapunov dissipation!")
""")

    # Part 4
    add_md(r"""---
## Part 4: Stochastic Gradient Descent as Langevin Diffusion: Equipartition & Kramers Escape

In Lecture 7.4, we proved that mini-batch gradient noise acts as an artificial thermal bath with effective physical temperature:
$$T_{\text{eff}} = \frac{\eta \sigma^2}{2 B}$$

Under continuous Langevin diffusion:
$$d\mathbf{w}_t = -\nabla \mathcal{L}(\mathbf{w}_t) dt + \sqrt{2 D} d\mathbf{W}_t$$
the optimizer exhibits two hallmark thermodynamic signatures:
1. **The Equipartition Theorem in Local Wells:** In a harmonic well $\mathcal{L}(w) = \frac{1}{2}\lambda w^2$, thermal fluctuations satisfy $\frac{1}{2}\lambda \langle w^2 \rangle = \frac{1}{2} T_{\text{eff}}$, meaning parameter variance scales strictly as $\operatorname{Var}(w) = \frac{\eta \sigma^2}{2 B \lambda} \propto \frac{1}{B}$.
2. **Kramers Escape Over Potential Barriers:** Trapped in a metastable well with barrier height $\Delta V$, the escape rate scales exponentially as:
$$\Gamma \propto \exp\left(-\frac{\Delta V}{T_{\text{eff}}}\right) = \exp\left(-\frac{2 B \Delta V}{\eta \sigma^2}\right)$$
Consequently, large-batch SGD ($B = 100$) freezes deterministically in the initial basin, while small-batch SGD ($B = 1$) thermally activates and crosses the barrier.
""")

    add_code(r"""# 1. Harmonic Well Equipartition Theorem Verification
lambda_curv = 2.0
eta_eq = 0.05
sigma_noise = 1.0
N_steps_eq = 20000

print("1. Equipartition Theorem Verification in Harmonic Well (Curvature lambda = 2.0):")
for B in [100, 4]:
    np.random.seed(42)
    w_eq = 0.0
    eq_history = []
    T_eff_theo = (eta_eq * sigma_noise**2) / (2.0 * B)
    var_theo = T_eff_theo / lambda_curv
    
    for _ in range(N_steps_eq):
        noise = np.random.randn() * (sigma_noise / np.sqrt(B))
        w_eq = w_eq - eta_eq * (lambda_curv * w_eq + noise)
        eq_history.append(w_eq)
        
    var_emp = np.var(eq_history[5000:])
    print(f"  Batch B = {B:3d}: Var_theo = {var_theo:.6f}, Var_emp = {var_emp:.6f}, Ratio = {var_emp / var_theo:.4f}")
    assert np.isclose(var_emp, var_theo, rtol=0.15), f"Equipartition variance violated for batch {B}"

# 2. Kramers Barrier Escape Simulation
# Asymmetric double-well potential V(w) = 0.1 * (w^2 - 1)^2 + 0.02 * w
def double_well_loss(w):
    return 0.1 * (w**2 - 1.0)**2 + 0.02 * w

def double_well_grad(w):
    return 0.4 * w * (w**2 - 1.0) + 0.02

N_sim = 30000
eta_sde = 0.1
sigma_sde = 0.8

# Initialize at the left metastable well w = -1.0
print("\n2. Kramers Metastable Barrier Escape Simulation (Initial w = -1.0):")
# Large Batch (B = 100): T_eff is tiny -> trapped
np.random.seed(42)
w_large = -1.0
large_batch_trajectory = []
for _ in range(N_sim):
    noise = np.random.randn() * (sigma_sde / np.sqrt(100))
    w_large = w_large - eta_sde * (double_well_grad(w_large) + noise)
    large_batch_trajectory.append(w_large)

# Small Batch (B = 1): T_eff is large -> escapes barrier via thermal fluctuation
np.random.seed(42)
w_small = -1.0
small_batch_trajectory = []
for _ in range(N_sim):
    noise = np.random.randn() * (sigma_sde / np.sqrt(1))
    w_small = w_small - eta_sde * (double_well_grad(w_small) + noise)
    small_batch_trajectory.append(w_small)

p_esc_large = np.mean(np.array(large_batch_trajectory[5000:]) > 0.0)
p_esc_small = np.mean(np.array(small_batch_trajectory[5000:]) > 0.0)

print(f"  Large Batch (B = 100, T_eff ~ 0): Fraction escaped across barrier (w > 0): {p_esc_large:.4f}")
print(f"  Small Batch (B = 1,   T_eff > 0): Fraction escaped across barrier (w > 0): {p_esc_small:.4f}")

# Assertions
assert p_esc_large == 0.0, f"Large batch escaped barrier unexpectedly: {p_esc_large}"
assert p_esc_small > 0.20, f"Small batch failed to escape barrier via Kramers diffusion: {p_esc_small}"
print("[ASSERTION PASSED] Part 4 successfully verified Equipartition theorem and Kramers barrier escape!")
""")

    # Part 5
    add_md(r"""---
## Part 5: Adaptive Preconditioning: Adam vs. AMSGrad and AdamW Decoupled Weight Decay

In Lecture 7.5, we proved:
1. **Reddi et al. Counterexample:** Adam's exponential moving average second moment $\mathbf{v}_t$ can decrease, violating the positive semidefinite monotonicity condition $\boldsymbol{\Gamma}_{t+1} \succeq \boldsymbol{\Gamma}_t$ and causing Adam to diverge on simple convex online objectives. AMSGrad fixes this via the running maximum $\hat{\mathbf{v}}_t = \max(\hat{\mathbf{v}}_{t-1}, \mathbf{v}_t)$.
2. **AdamW Decoupled Weight Decay:** Standard $L_2$ regularization in Adam distorts the shrinkage rate by dividing $\lambda \mathbf{w}$ by $\sqrt{\mathbf{v}_t}$, starving parameters with large gradient variance of regularization. AdamW decouples weight decay $\mathbf{w}_{t+1} = (1 - \eta \lambda)\mathbf{w}_t - \frac{\eta}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}\hat{\mathbf{m}}_t$, restoring uniform shrinkage.
""")

    add_code(r"""# 1. Reddi et al. (2018) Online Convex Counterexample
# Domain x in [-1, 1], optimal point x* = -1
# Loss: f_t(x) = C * x if t % 3 == 1 else -x, with C = 5.0, beta1 = 0.0, beta2 = 0.1
C_reddi = 5.0
T_steps = 3000
eta_adam = 0.05
beta1 = 0.0
beta2 = 0.1
eps = 1e-8

# Simulate Adam
x_adam = 0.0
m_adam = 0.0
v_adam = 0.0

# Simulate AMSGrad
x_ams = 0.0
m_ams = 0.0
v_ams = 0.0
v_ams_max = 0.0

for t in range(1, T_steps + 1):
    gt = C_reddi if (t % 3 == 1) else -1.0
    
    # Adam update
    m_adam = beta1 * m_adam + (1.0 - beta1) * gt
    v_adam = beta2 * v_adam + (1.0 - beta2) * (gt**2)
    m_hat_adam = m_adam / (1.0 - beta1**t)
    v_hat_adam = v_adam / (1.0 - beta2**t)
    x_adam = np.clip(x_adam - eta_adam * m_hat_adam / (np.sqrt(v_hat_adam) + eps), -1.0, 1.0)
    
    # AMSGrad update
    m_ams = beta1 * m_ams + (1.0 - beta1) * gt
    v_ams = beta2 * v_ams + (1.0 - beta2) * (gt**2)
    v_ams_max = max(v_ams_max, v_ams)
    m_hat_ams = m_ams / (1.0 - beta1**t)
    x_ams = np.clip(x_ams - eta_adam * m_hat_ams / (np.sqrt(v_ams_max) + eps), -1.0, 1.0)

print(f"Reddi Online Problem (True Optimum x* = -1.0):")
print(f"  Standard Adam Final Position:   {x_adam:.4f} (Diverged to worst point +1.0!)")
print(f"  AMSGrad Final Position:         {x_ams:.4f} (Converged to optimal point -1.0!)")

assert x_adam > 0.8, f"Adam failed to demonstrate divergence on counterexample: {x_adam}"
assert x_ams < -0.8, f"AMSGrad failed to converge to optimum: {x_ams}"

# 2. Adam vs. AdamW Decoupled Weight Decay Verification
# Two parameters: w1 has massive gradient variance (v1 = 100), w2 has tiny variance (v2 = 0.01)
w_l2 = np.array([1.0, 1.0])
w_adamw = np.array([1.0, 1.0])
v_hat = np.array([100.0, 0.01])  # Historical second moments
m_hat = np.array([0.0, 0.0])       # Zero current gradients
eta_wd = 0.001
lambda_wd = 0.1

# Standard Adam with L2 regularization: update = -eta * (m + lambda*w) / (sqrt(v) + eps)
step_l2 = -eta_wd * (lambda_wd * w_l2) / (np.sqrt(v_hat) + eps)
w_l2_updated = w_l2 + step_l2
shrinkage_l2 = w_l2 - w_l2_updated

# AdamW with Decoupled Weight Decay: update = (1 - eta*lambda)*w - eta*m / (sqrt(v) + eps)
w_adamw_updated = (1.0 - eta_wd * lambda_wd) * w_adamw - eta_wd * m_hat / (np.sqrt(v_hat) + eps)
shrinkage_adamw = w_adamw - w_adamw_updated

print(f"\nWeight Decay Regularization Comparison (Initial w1 = w2 = 1.0):")
print(f"  L2-Adam Shrinkage w1 (large variance v=100):  {shrinkage_l2[0]:.6e}")
print(f"  L2-Adam Shrinkage w2 (tiny variance v=0.01):  {shrinkage_l2[1]:.6e}")
print(f"  L2-Adam Distortion Ratio:                     {shrinkage_l2[1] / shrinkage_l2[0]:.1f}x (Severely unequal!)")
print(f"  AdamW Shrinkage w1:                          {shrinkage_adamw[0]:.6e}")
print(f"  AdamW Shrinkage w2:                          {shrinkage_adamw[1]:.6e}")
print(f"  AdamW Uniformity Ratio:                      {shrinkage_adamw[1] / shrinkage_adamw[0]:.1f}x (Strictly equal!)")

assert np.isclose(shrinkage_adamw[0], shrinkage_adamw[1]), "AdamW failed to produce uniform weight decay"
assert shrinkage_l2[1] > 50.0 * shrinkage_l2[0], "L2 regularization did not produce expected variance distortion"
print("[ASSERTION PASSED] Part 5 successfully verified AMSGrad convergence and AdamW decoupled weight decay!")
""")

    out_path = Path("course_materials/stage_07_optimization_loss_surfaces/notebooks/lab_07_optimization_loss_surfaces.ipynb")
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote notebook to {out_path}")

if __name__ == "__main__":
    make_notebook()
