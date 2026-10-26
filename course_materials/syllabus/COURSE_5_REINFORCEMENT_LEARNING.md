# Course 5: Reinforcement Learning & Dynamical Control

**Level:** Advanced Theoretical (Physics Graduate Level)  
**Target Learner:** Physicist with background in Analytical Mechanics, Hamilton-Jacobi Theory, and Dynamic Systems.  
**Pedagogical Objective:** Formulate sequential decision-making, policy optimization, and value estimation as optimal control problems over dynamical systems, bridging Bellman equations with Hamilton-Jacobi-Bellman (HJB) continuous mechanics.  
**Corpus Evidence Base:** Grounded in `machinlenin_kb` via Sutton & Barto (*Reinforcement Learning: An Introduction*).

---

## Module 1: Markov Decision Processes as Discrete Dynamical Systems

### 1.1 Conceptual Framework & Physics Analogy
A Markov Decision Process (MDP) $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$ models an agent interacting with a stochastic environment. The state transition probabilities $\mathcal{P}(s'|s, a)$ represent the propagator of a Markovian dynamical system, while the discount factor $\gamma \in [0, 1)$ mirrors the thermodynamic discount factor or dissipation rate in physical relaxation processes.

### 1.2 Learning Objectives
1. Formalize the Markov Property: $\mathbb{P}(S_{t+1}=s', R_{t+1}=r \mid S_t, A_t, S_{t-1}, A_{t-1}, \dots) = \mathbb{P}(S_{t+1}=s', R_{t+1}=r \mid S_t, A_t)$.
2. Define the return functional $G_t = \sum_{k=0}^\infty \gamma^k R_{t+k+1}$ as a discrete action functional.
3. Formulate state-value functions $v_\pi(s)$ and action-value functions $q_\pi(s, a)$.

### 1.3 Key Textbook Source Citations
- **Sutton & Barto (*Reinforcement Learning*):** Chapter 3.1–3.6 (*The Agent-Environment Interface & Goals and Rewards*), pp. 47–60. (`reinforcement_learning_an_introduction_richard_sut`)

---

## Module 2: Bellman Optimality & Banach Fixed-Point Contractions

### 2.1 Conceptual Framework & Physics Analogy
The Bellman Expectation and Optimality equations decompose the global value functional into an immediate reward plus the discounted expectation of the subsequent state value:
$$v^*(s) = \max_a \sum_{s', r} p(s', r | s, a) \left[ r + \gamma v^*(s') \right]$$
The Bellman optimality operator $\mathcal{T}^*$ is a **$\gamma$-contraction mapping** in the $L_\infty$ norm: $\|\mathcal{T}^* u - \mathcal{T}^* v\|_\infty \le \gamma \|u - v\|_\infty$. By the **Banach Fixed-Point Theorem**, iterating the operator guarantees geometric convergence to the unique optimal value function $v^*$, regardless of initial conditions.

### 2.2 Learning Objectives
1. Derive the Bellman Expectation and Optimality equations.
2. Prove the Bellman Contraction Mapping theorem and analyze value iteration convergence rates.
3. Implement Policy Iteration (alternating policy evaluation and policy improvement).

### 2.3 Key Textbook Source Citations
- **Sutton & Barto (*Reinforcement Learning*):** Chapter 3.5–3.8 (*Bellman Equations & Optimality*), Chapter 4.1–4.4 (*Dynamic Programming*), pp. 58–89. (`reinforcement_learning_an_introduction_richard_sut`)

---

## Module 3: Policy Gradients & The REINFORCE Theorem

### 3.1 Conceptual Framework & Physics Analogy
When policies are parameterized continuously $\pi_{\boldsymbol{\theta}}(a|s)$ (e.g., neural networks), optimizing the expected cumulative return $J(\boldsymbol{\theta}) = \mathbb{E}_{\tau \sim \pi_{\boldsymbol{\theta}}}[R(\tau)]$ requires differentiating through expectation trajectories over stochastic state transitions. The **Policy Gradient Theorem** proves that the gradient does not depend on the derivatives of the environmental transition dynamics:
$$\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = \mathbb{E}_{\pi_{\boldsymbol{\theta}}} \left[ \nabla_{\boldsymbol{\theta}} \ln \pi_{\boldsymbol{\theta}}(a|s) \cdot Q^{\pi_{\boldsymbol{\theta}}}(s, a) \right]$$
The score function $\nabla_{\boldsymbol{\theta}} \ln \pi_{\boldsymbol{\theta}}(a|s)$ matches the logarithmic derivative used in statistical mechanics response theory.

### 3.2 Key Textbook Source Citations
- **Sutton & Barto (*Reinforcement Learning*):** Chapter 13.1–13.4 (*Policy Gradient Methods & The Policy Gradient Theorem*), pp. 319–328. (`reinforcement_learning_an_introduction_richard_sut`)

---

## Module 4: Actor-Critic Architectures & Temporal-Difference Learning

### 4.1 Conceptual Framework & Physics Analogy
Actor-Critic models decouple control into two interacting physical subsystems:
1. **The Critic:** Solves the continuous expectation (energy estimation) using Temporal-Difference (TD) learning: $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$.
2. **The Actor:** Updates policy parameters along the direction of positive advantage $A(s, a) = Q(s, a) - V(s)$.
The TD error $\delta_t$ acts as a generalized physical force driving the policy toward higher return geodesics.

### 4.2 Key Textbook Source Citations
- **Sutton & Barto (*Reinforcement Learning*):** Chapter 6.1–6.6 (*Temporal-Difference Learning*), Chapter 13.5 (*Actor-Critic Methods*), pp. 119–140, 328–332. (`reinforcement_learning_an_introduction_richard_sut`)

---

## Module 5: Continuous Optimal Control & The Hamilton-Jacobi-Bellman (HJB) Equation

### 5.1 Conceptual Framework & Physics Analogy
In the continuous-time limit $\Delta t \to 0$, the discrete Bellman optimality equation becomes the **Hamilton-Jacobi-Bellman (HJB) non-linear partial differential equation**:
$$\rho V(x) = \max_u \left\{ r(x, u) + \nabla V(x) \cdot f(x, u) + \frac{1}{2} \sigma^2 \nabla^2 V(x) \right\}$$
In deterministic systems ($\sigma = 0$), the HJB equation is identical to the Hamilton-Jacobi equation of classical analytical mechanics, where the value function $V(x)$ corresponds to Hamilton's principal action function $S(q, t)$, and the optimal control $u^*$ extremizes the Hamiltonian.

### 5.2 Key Textbook Source Citations
- **Sutton & Barto (*Reinforcement Learning*):** Chapter 13.7 (*Policy Parameterization for Continuous Actions*), pp. 335–340. (`reinforcement_learning_an_introduction_richard_sut`)
- **Calin (*Deep Learning Architectures*):** Chapter 7 (*Optimal Control & Hamilton-Jacobi Theory*), pp. 240–275. (`springer_series_in_the_data_sciences_ovidiu_calin_`)
