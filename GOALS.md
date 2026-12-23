# Course goals

This file decides what the course is. If a lesson conflicts with it, change the lesson or change this file on purpose.

## Who it is for

One reader: a physicist at MSc level or above who has not trained ML models.

**Assumed:** linear algebra, multivariable calculus, probability at the level of statistical mechanics, basic Python (array code is taught in the NumPy warm-up), a first course in statistics (estimators, maximum likelihood, confidence intervals, linear regression) and a rusty course in functional analysis: enough to tell a Banach space from a Hilbert space and to recognise a bounded operator, not enough to reproduce the big theorems.

**Not assumed:** any ML, any PyTorch, or measure theory beyond what those courses used.

What the assumed courses change:

- **Lessons 2 to 4** recall known statistics in a few lines and spend the time on what is different in ML: predicting instead of estimating parameters, models known to be wrong, and more parameters than data.
- **Lesson 5** puts error bars on every reported score.
- **Lesson 6** proves universal approximation. It states Hahn-Banach and Riesz, says in plain words what each one provides, and uses them without proof. Then it shows how little the result says about training.
- **Lessons 12 and 25** can use kernels and function spaces, for very wide networks and for Gaussian processes, after a short refresher.

Knowing the mathematics makes a topic easier to follow. It does not by itself put the topic in the core.

## What it is

A first course, meant to be learned from in order, start to finish. It is not a reference work and not a problem collection. Completeness is not a goal: a topic is in the core only if a later lesson, a project or one of the outcomes below needs it.

## Outcomes

By the end you can:

1. **Do it.** Take a dataset you have not seen, set a baseline, train a sensible model, and say honestly whether it works and how sure you are.
2. **Build it.** Write a neural network, a CNN, a small transformer and a small diffusion model in PyTorch, and find the fault when one of them fails.
3. **Explain it.** Say why each works, and separate what is proven, what is observed, and what is folklore.
4. **Use it in physics.** Choose between a classifier, a surrogate, a generative model and simulation-based inference for a research question, and recognise when ML is the wrong tool.
5. **Keep going alone.** Read a current ML paper, find its central claim, and judge whether the evidence supports it.

## Time

At 7 to 10 hours a week, the core takes about 18 to 26 weeks:

- 26 lessons at about 5.5 hours each: 143 hours
- 4 projects at about 10 hours each: 40 hours

These are planning figures. Record the real time for Part I and correct them.

**Measured so far:** lesson 1 took 1 h 09 min, far below the 5.5 hours planned. If every lesson went that fast, the core would take 7 to 10 weeks. Later lessons are longer builds, so that is a lower limit, not a new plan.

## Core syllabus

### Part I. Learning from data

| # | Lesson | Question it answers |
|---|---|---|
| 1 | Fit, predict, check | What does it mean for a model to have learned something? |
| 2 | Losses are noise models | Where do squared error and cross-entropy come from? |
| 3 | Linear models and gradient descent | How does a model learn, step by step? |
| 4 | Overfitting and regularization | Why can a better fit be a worse model? |
| 5 | Honest evaluation | How do I avoid fooling myself? |

**Project 1. Signal against background.** Separate gamma-ray from hadron showers in the [MAGIC telescope dataset](https://archive.ics.uci.edu/dataset/159) (19,020 events, 10 features). A linear model and boosted trees set the baselines. The data has three built-in traps: it is simulated, its signal-to-background ratio is the reverse of the real one, and plain accuracy is the wrong measure.

*Move on when:* you can explain a gap between training and test error, and name two ways your own evaluation could be misleading.

### Part II. Neural networks

| # | Lesson | Question it answers |
|---|---|---|
| 6 | From linear models to networks | What does a hidden layer add? |
| 7 | Backpropagation | How are millions of derivatives computed cheaply? |
| 8 | PyTorch and the training loop | How is this done in practice? |
| 9 | Making training work | What do SGD, Adam, initialization and normalization fix? |
| 10 | When training fails | How do I find the fault? |
| 11 | Convolutions and symmetry | Why does building in a symmetry save data? |
| 12 | Depth and generalization | Why do huge networks not simply overfit? |

**Project 2. What did the network learn?** Train a classifier on Ising configurations you simulate. Then find out whether it learned the phase transition or a shortcut such as total magnetization.

*Move on when:* you can take a network that does not train and find the cause by a sequence of tests, not guesses.

### Part III. Transformers and language models

| # | Lesson | Question it answers |
|---|---|---|
| 13 | Text as data | What are tokens and embeddings, and how good is a simple baseline? |
| 14 | Attention | What problem does it solve? |
| 15 | The transformer | What does each part do, and what breaks without it? |
| 16 | Pretraining and scaling | What changes as models grow, and what is only claimed to? |
| 17 | From language model to assistant | What do fine-tuning, LoRA, preference training and quantization do? |

**Project 3. A small language model.** Build and train one, then remove one component at a time and measure the effect.

*Move on when:* you can write attention from memory and predict the result of an ablation before running it.

### Part IV. Generative models

| # | Lesson | Question it answers |
|---|---|---|
| 18 | Sampling | How do I draw from a density I cannot normalize? |
| 19 | Latent variables and free energy | How does a bound on free energy train a model? |
| 20 | Normalizing flows | When can I have exact densities? |
| 21 | Diffusion | How does learning to remove noise produce samples? |
| 22 | Flow matching and guidance | How are current models trained and steered? |

*Move on when:* you have trained a diffusion model, sampled from the score **it learned**, and measured how far the samples are from the data.

### Part V. ML in physics research

| # | Lesson | Question it answers |
|---|---|---|
| 23 | Simulation-based inference | How do I infer parameters when I can simulate but not write the likelihood? |
| 24 | Sets, graphs and equivariance | How do I handle particles, which have no order? |
| 25 | Uncertainty and distribution shift | When should I not trust the output? |
| 26 | Reading a paper | Does the evidence support the claim? |

**Project 4. A physics question.** Your own, or the default: use a classifier to reweight one toy string-fragmentation model into another, and test where the reweighting fails.

## Shape of a lesson

Each lesson is one notebook, replacing the separate PDF, problem set, exam and lab. In order:

1. **Problem.** Something the previous lessons cannot do.
2. **Prediction.** You commit to a guess before seeing the answer.
3. **Idea.** Plain words and a figure.
4. **Derivation.** Only what the idea needs. Longer proofs are linked.
5. **Code.** Mostly written, with a few key lines left to you.
6. **Failure.** A case where the method breaks, and why.
7. **Check.** Three to five short questions, answers hidden.
8. **Elsewhere.** The matching chapter in an established textbook, for a second explanation and an independent check.

New terms are defined where they first appear.

## Rules for the physics

Physics earns its place when it shortens the route to the ML idea. Every use is labelled as one of:

- **Same mathematics.** The equations coincide, for example variational free energy and the ELBO.
- **Useful picture.** It helps intuition but does not carry results across.

Both state where the correspondence stops. If a comparison fits neither label, it is cut.

## Rules for correctness

A lesson is finished only when:

- every derivation has been checked by a second route: symbolic, numerical, or against a cited source
- every number in the text comes from code that is in the repository
- every automated check has been shown to fail when the method is deliberately broken
- learned models are evaluated on data they were not trained on
- the notebook runs from a clean start on a laptop with 8 GB of memory and no dedicated GPU, in about 10 minutes, and its outputs and figures have been looked at
- proven results, empirical findings and conjectures are worded differently

These rules reduce errors. They do not replace an outside reader, so no lesson is described as verified by an expert unless one has read it.

## What happens to the existing 55 lectures

**28 feed the core.** They are source material to be cut, corrected and rewritten, not copied.

| Existing lecture | Goes to lesson |
|---|---|
| 1.1 Decision theory | 2, 5 |
| 1.2 Bias-variance | 4 |
| 1.3 Least squares | 3 |
| 2.5 Double descent | 12 |
| 3.5 Gaussian processes | 25 |
| 4.1 Exponential families | 2 |
| 4.4 Markov random fields | 18, Project 2 |
| 5.1 EM, 5.2 Mean field, 5.3 ELBO, 5.5 Black-box VI | 19 |
| 6.1 Metropolis-Hastings, 6.2 Gibbs, 6.3 HMC | 18 |
| 7.1 Gradient flow | 3, 9 |
| 7.2 Loss landscapes, 7.4 SGD noise, 7.5 Adam | 9 |
| 8.1 Universal approximation | 6 |
| 8.2 Autodiff | 7 |
| 8.3 Geometric deep learning | 11, 24 |
| 8.4 Attention | 14, 15 |
| 9.1 Energy-based models | 18 |
| 9.2 VAEs | 19 |
| 9.3 Normalizing flows | 20 |
| 9.4 Score matching | 21 |
| 9.5 Diffusion SDEs | 21, 22 |
| 10.4 Policy gradients | 17 (short extract) |

**27 leave the core.** They move to an `optional/` folder marked "not reviewed; may contain errors":

- all of Stage 0 (measure theory, Hilbert spaces, statistical manifolds, symplectic mechanics, convex analysis)
- 1.4, 1.5 (KKT duality, Fisher discriminant)
- 2.1 to 2.4 (PAC, Rademacher, VC, stability)
- 3.1 to 3.4 (Mercer, RKHS, SVM, representer theorem); 3.2 and 3.4 are the best extras for this reader, after lesson 12
- 4.2, 4.3, 4.5 (natural gradients, directed models, junction trees)
- 5.4 (CAVI)
- 6.4, 6.5 (leapfrog analysis, NUTS)
- 7.3 (Nesterov)
- 8.5 (neural ODEs)
- 10.1, 10.2, 10.3, 10.5 (reinforcement learning and control)

**Written from scratch**, because the repository has little or nothing on them: lessons 1, 5, 8, 10, 13, 16, 17, 22, 23 and 26.

## Deliberately left out of the core

- **Reinforcement learning**, apart from what preference training needs
- **Learning theory and kernels** as subjects in their own right
- **Tabular data science** beyond the boosted-tree baseline in Project 1
- **Large-scale training and deployment**

## Order of work

1. Agree this file.
2. Build lesson 1 as a pilot. You take it cold and note where you got lost, bored or unconvinced, and how long it took.
3. Fix the lesson template from that.
4. Build Part I and Project 1, then continue part by part, revising as you go.
5. Replace the README, and move the optional lectures, once Part I exists.
