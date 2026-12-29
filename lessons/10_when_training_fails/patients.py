"""Six sick training runs and a healthy one for Lesson 10.

SPOILERS: every fault is visible here. Diagnose first, read later.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits


class Patient:
    def __init__(self, name, model, data, opt, loss_fn=F.cross_entropy):
        self.name, self.model, self.opt, self.loss_fn = name, model, opt, loss_fn
        self.X, self.y, self.X_val, self.y_val = data


def _data(seed):
    d = load_digits(); order = np.random.default_rng(seed).permutation(len(d.data))
    X, y = torch.tensor(d.data / 16, dtype=torch.float32), torch.tensor(d.target)
    tr, va = order[:900], order[900:1300]
    return X[tr], y[tr], X[va], y[va]


def _net(act=nn.ReLU, depth=2, width=64):
    layers, n = [], 64
    for _ in range(depth):
        layers += [nn.Linear(n, width), act()]; n = width
    return nn.Sequential(*layers, nn.Linear(width, 10))


def patient(name, seed=0):
    """Return a fresh patient. Same name and seed: exactly the same patient."""
    torch.manual_seed(seed)
    X, y, Xv, yv = _data(seed)
    sgd = lambda ps, lr=0.1: torch.optim.SGD(ps, lr=lr, momentum=0.9)
    if name == "healthy":
        m = _net(); return Patient(name, m, (X, y, Xv, yv), sgd(m.parameters()))
    if name == "A":      # learning rate far too high
        m = _net(); return Patient(name, m, (X, y, Xv, yv), sgd(m.parameters(), 20.0))
    if name == "B":      # training labels no longer belong to their images
        m = _net(); return Patient(name, m, (X, y[torch.randperm(len(y))], Xv, yv), sgd(m.parameters()))
    if name == "C":      # inputs with a huge scale
        m = _net(); return Patient(name, m, (X * 3000, y, Xv * 3000, yv), sgd(m.parameters()))
    if name == "D":      # ten sigmoid layers: vanishing gradients
        m = _net(nn.Sigmoid, 10); return Patient(name, m, (X, y, Xv, yv), sgd(m.parameters()))
    if name == "E":      # the optimizer was given the parameters of ANOTHER copy, except for the last bias
        m = _net(); return Patient(name, m, (X, y, Xv, yv), sgd([m[-1].bias]))
    if name == "F":      # validation images are prepared differently (rows and columns swapped)
        m = _net(); return Patient(name, m, (X, y, Xv.reshape(-1, 8, 8).transpose(1, 2).reshape(-1, 64), yv), sgd(m.parameters()))
    raise ValueError(name)
