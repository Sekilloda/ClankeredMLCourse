# Stage 6: Markov Chain Monte Carlo & Symplectic Phase Space Sampling

**Prerequisites:** Stage 0 (Symplectic Mechanics, Leapfrog Integrator), Stage 4 (Markov Random Fields).  
**Primary Corpus Grounding:** Bishop (*PRML*), Murphy (*MLaPP*), Tanaka et al. (*Deep Learning and Physics*).  
**Core Goal:** Master exact sampling from complex, unnormalized probability distributions by simulating Hamiltonian dynamical flows and symplectic phase space trajectories.

---

## Module 6.1: Ergodicity, Detailed Balance, & Metropolis-Hastings

### 1. Physical Analogy & Intuitive Anchor
In statistical physics, the **Ergodic Hypothesis** states that time averages along a trajectory equal microstate ensemble averages: $\lim_{T \to \infty} \frac{1}{T} \int_0^T A(x(t)) dt = \langle A \rangle_{\text{ensemble}}$. To construct a discrete-time Markov chain whose stationary distribution converges to a desired target $p(x) = \frac{1}{Z} e^{-E(x)}$, we enforce the microscopic **Detailed Balance condition** (microscopic reversibility): the probability flux from state $x$ to state $x'$ must exactly equal the reverse flux from $x'$ to $x$.

### 2. Formal Mathematical Specification
- **Markov Transition Kernel:** $T(x \to x') = \mathbb{P}(X_{t+1} = x' \mid X_t = x)$.
- **Stationary Distribution:** $\pi(x')$ is invariant if $\sum_x \pi(x) T(x \to x') = \pi(x')$.
- **Detailed Balance (Microscopic Reversibility):**
  $$p(x) T(x \to x') = p(x') T(x' \to x), \quad \forall x, x'$$
  Summing both sides over $x$ yields $\sum_x p(x) T(x \to x') = p(x') \sum_x T(x' \to x) = p(x')$, proving that detailed balance is a sufficient condition for $p(x)$ to be the stationary distribution.

### 3. Step-by-Step Derivation: Metropolis-Hastings Acceptance Ratio
1. Decompose the transition kernel into a proposal step $q(x' \mid x)$ and an acceptance probability $\alpha(x, x')$:
   $$T(x \to x') = q(x' \mid x) \alpha(x, x'), \quad \text{for } x' \neq x$$
2. Substitute into the detailed balance condition:
   $$p(x) q(x' \mid x) \alpha(x, x') = p(x') q(x \mid x') \alpha(x', x)$$
3. Rearrange the ratio of acceptance probabilities:
   $$\frac{\alpha(x, x')}{\alpha(x', x)} = \frac{p(x') q(x \mid x')}{p(x) q(x' \mid x)}$$
4. To maximize exploration efficiency, set the larger acceptance probability to 1:
   $$\alpha(x, x') = \min\left( 1, \frac{p(x') q(x \mid x')}{p(x) q(x' \mid x)} \right) \quad (\textbf{Metropolis-Hastings Rule})$$
5. Notice that if $p(x) = \frac{\tilde{p}(x)}{Z}$, the unknown normalizing constant $Z$ cancels completely: $\frac{p(x')}{p(x)} = \frac{\tilde{p}(x')}{\tilde{p}(x)}$.

### 4. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 11.1–11.2 (*Basic Sampling Algorithms and Metropolis-Hastings*), pp. 528–542. (`bishop_pattern_recognition_and_machine_learning_sp`)
- **Murphy (*MLaPP*):** Chapter 24.1–24.3 (*MCMC & Metropolis-Hastings*), pp. 837–852. (`adaptive_computation_and_machine_learning_kevin_p_`)

---

## Module 6.2: Hamiltonian Monte Carlo (HMC) & Phase Space Auxiliaries

### 1. Physical Analogy & Intuitive Anchor
Standard random-walk Metropolis-Hastings suffers from diffusive motion: exploring distance $R$ requires $O(R^2)$ steps due to frequent random back-tracking. In high dimensions, random proposals step off the narrow typical set where probability mass concentrates, causing acceptance rates to plummet exponentially. **Hamiltonian Monte Carlo (HMC)** solves this by lifting position space $\mathbf{q} \in \mathbb{R}^D$ into a $2D$-dimensional phase space $(\mathbf{q}, \mathbf{p})$ by introducing physical momentum variables $\mathbf{p} \sim \mathcal{N}(\mathbf{0}, \mathbf{M})$. By simulating energy-conserving Hamiltonian orbits, HMC traverses vast distances across typical sets in $O(R)$ time with near-unity acceptance rates.

### 2. Step-by-Step Derivation: Phase Space Hamiltonian Dynamics
1. Define the total energy Hamiltonian $H(\mathbf{q}, \mathbf{p}) = U(\mathbf{q}) + K(\mathbf{p})$:
   - Potential Energy: $U(\mathbf{q}) = -\ln \tilde{p}(\mathbf{q})$.
   - Kinetic Energy: $K(\mathbf{p}) = \frac{1}{2} \mathbf{p}^T \mathbf{M}^{-1} \mathbf{p}$, with mass matrix $\mathbf{M}$.
2. The joint distribution on phase space factorizes:
   $$p(\mathbf{q}, \mathbf{p}) = \frac{1}{Z_H} \exp(-H(\mathbf{q}, \mathbf{p})) = \frac{1}{Z_U} e^{-U(\mathbf{q})} \cdot \frac{1}{Z_K} e^{-K(\mathbf{p})} = p(\mathbf{q}) p(\mathbf{p})$$
   Marginalizing over momentum $\mathbf{p}$ yields the exact target distribution $p(\mathbf{q})$!
3. **Hamilton's Canonical Equations of Motion:**
   $$\frac{d\mathbf{q}}{dt} = \frac{\partial H}{\partial \mathbf{p}} = \mathbf{M}^{-1} \mathbf{p}, \quad \frac{d\mathbf{p}}{dt} = -\frac{\partial H}{\partial \mathbf{q}} = -\nabla U(\mathbf{q}) = \nabla_{\mathbf{q}} \ln \tilde{p}(\mathbf{q})$$
4. **Energy Conservation:**
   $$\frac{dH}{dt} = \sum_i \left( \frac{\partial H}{\partial q_i} \dot{q}_i + \frac{\partial H}{\partial p_i} \dot{p}_i \right) = \sum_i \left( \frac{\partial H}{\partial q_i} \frac{\partial H}{\partial p_i} - \frac{\partial H}{\partial p_i} \frac{\partial H}{\partial q_i} \right) = 0 \implies H(\mathbf{q}(t), \mathbf{p}(t)) = H(\mathbf{q}(0), \mathbf{p}(0))$$
5. **Phase Volume Conservation (Liouville's Theorem):**
   The divergence of the Hamiltonian vector field is zero:
   $$\nabla \cdot \mathbf{v} = \sum_i \left( \frac{\partial \dot{q}_i}{\partial q_i} + \frac{\partial \dot{p}_i}{\partial p_i} \right) = \sum_i \left( \frac{\partial^2 H}{\partial q_i \partial p_i} - \frac{\partial^2 H}{\partial p_i \partial q_i} \right) = 0 \implies \left| \det \frac{\partial(\mathbf{q}(t), \mathbf{p}(t))}{\partial(\mathbf{q}(0), \mathbf{p}(0))} \right| = 1$$
6. **Metropolis Filter for Numerical Trajectories:**
   Because numerical integration with finite step size $\epsilon$ introduces slight energy discrepancies $\Delta H = H(\mathbf{q}^*, \mathbf{p}^*) - H(\mathbf{q}, \mathbf{p})$, an exact Metropolis filter is applied to the end of the leapfrog trajectory:
   $$\alpha = \min\left( 1, \exp\left( -[H(\mathbf{q}^*, \mathbf{p}^*) - H(\mathbf{q}, \mathbf{p})] \right) \right)$$
   Because the symplectic integrator is exactly volume-preserving and time-reversible, this filter removes all numerical discretization bias!

### 3. Corpus Ingestion Citations
- **Bishop (*PRML*):** Chapter 11.5 (*Hybrid Monte Carlo*), pp. 548–554; Equations 11.55–11.67, p. 571. (`bishop_pattern_recognition_and_machine_learning_sp_p0571_000`, `bishop_pattern_recognition_and_machine_learning_sp_p0571_001`)
- **Murphy (*MLaPP*):** Chapter 24.5 (*Hamiltonian Monte Carlo*), pp. 855–862. (`adaptive_computation_and_machine_learning_kevin_p_`)

---

## Module 6.3: The No-U-Turn Sampler (NUTS) & Riemann Manifold HMC

### 1. Physical Analogy & Intuitive Anchor
In HMC, choosing the trajectory length $L$ (simulation time) is critical: if $L$ is too short, the particle moves diffusively; if $L$ is too long, the trajectory loops back on itself in an elliptical orbit and wastes computation (**the U-turn problem**). The **No-U-Turn Sampler (NUTS)** (Hoffman & Gelman, 2011) builds a binary tree of leapfrog steps forward and backward in time, dynamically halting the trajectory as soon as the distance between the start and end points begins decreasing: $\frac{d}{dt} \|\mathbf{q}(t) - \mathbf{q}(0)\|^2 < 0 \iff (\mathbf{q}(t) - \mathbf{q}(0)) \cdot \mathbf{p}(t) < 0$.

### 2. Corpus Ingestion Citations
- **Murphy (*MLaPP*):** Chapter 24.5.3 (*Tuning HMC and the No-U-Turn Sampler*), pp. 860–865. (`adaptive_computation_and_machine_learning_kevin_p_`)
- **Tanaka et al. (*Deep Learning and Physics*):** Chapter 7 (*Symplectic MCMC on Lattice Systems*), pp. 135–145. (`deep_learning_and_physics_2021`)

---

### First-Principles Python Lab: Symplectic Leapfrog HMC vs. Random Walk
```python
import numpy as np

def run_hmc_demo():
    """Sample from an ill-conditioned 2D Gaussian using HMC."""
    np.random.seed(42)
    # Target: 2D Gaussian with strong correlation
    # Sigma = [[1.0, 0.95], [0.95, 1.0]]
    Sigma = np.array([[1.0, 0.95], [0.95, 1.0]])
    Sigma_inv = np.linalg.inv(Sigma)

    def potential_energy(q):
        return 0.5 * q @ Sigma_inv @ q

    def grad_potential(q):
        return Sigma_inv @ q

    # Leapfrog integrator
    def leapfrog(q, p, eps, L):
        q = q.copy()
        p = p.copy()
        p -= 0.5 * eps * grad_potential(q)
        for i in range(L):
            q += eps * p
            if i != L - 1:
                p -= eps * grad_potential(q)
        p -= 0.5 * eps * grad_potential(q)
        return q, -p  # Negate p for time-reversibility

    # Run HMC Chain
    N_samples = 2000
    samples = []
    current_q = np.array([0.0, 0.0])
    accepted = 0

    eps = 0.15
    L = 15

    for _ in range(N_samples):
        # Draw random momentum from standard Gaussian heat bath
        current_p = np.random.normal(0, 1, size=2)
        H_current = potential_energy(current_q) + 0.5 * np.sum(current_p**2)

        # Propose state via symplectic leapfrog trajectory
        prop_q, prop_p = leapfrog(current_q, current_p, eps, L)
        H_prop = potential_energy(prop_q) + 0.5 * np.sum(prop_p**2)

        # Metropolis acceptance filter
        if np.log(np.random.uniform(0, 1)) < -(H_prop - H_current):
            current_q = prop_q
            accepted += 1
        samples.append(current_q)

    samples = np.array(samples)
    print(f"HMC Acceptance Rate = {accepted / N_samples:.2%}")
    print(f"Empirical Covariance:\n{np.cov(samples.T)}")
    assert np.isclose(np.cov(samples.T)[0, 1], 0.95, atol=0.1)

if __name__ == "__main__":
    run_hmc_demo()
```
