# SAMKL: an SVM that learns how much to trust each kernel.
# mode switch follows the report. mode gate is our improved version (SAMKL+) with soft gates.

import numpy as np
from sklearn.svm import SVC
import config


# Keeps the kernel weights positive and adding up to one.
def project_simplex(v):
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    rho = np.nonzero(u - css / (np.arange(len(v)) + 1) > 0)[0][-1]
    return np.maximum(v - css[rho] / (rho + 1.0), 0.0)


# One yes or no classifier, one class against the rest.
class BinarySAMKL:

    def __init__(self, C=1.0, max_iter=config.SAMKL_MAX_ITER, eta=config.SAMKL_ETA,
                 eps=config.SAMKL_EPS, patterns=config.PATTERNS, mode="switch", class_weight=None):
        self.C, self.max_iter, self.eta, self.eps = C, max_iter, eta, eps
        self.patterns = np.array(patterns, dtype=float)
        self.mode, self.class_weight = mode, class_weight
        # We save the model after every round, so we can pick the best number of rounds later.
        self.states = []
        self.history = []

    # The combined kernel is the weighted sum of the three kernels, scaled by the gates.
    @staticmethod
    def _effective_kernel(Ks, gamma, h):
        out = np.zeros(Ks.shape[1:])
        for p in range(Ks.shape[0]):
            out += gamma[p] * np.outer(h[:, p], h[:, p]) * Ks[p]
        return out

    # Training loop (Algorithm 3 of the report).
    def fit(self, Ks, y, gates=None):
        P, N, _ = Ks.shape
        # Start with equal weights for all kernels.
        gamma = np.ones(P) / P
        h = np.ones((N, P)) if gates is None else np.sqrt(gates)
        tau = np.ones(N)
        prev_obj = None
        for it in range(self.max_iter):
            # In gate mode we rescale so every sample has a similar size.
            if self.mode == "gate":
                tau = np.sqrt(np.maximum((h ** 2) @ gamma, 1e-9))
            Kq = self._effective_kernel(Ks, gamma, h) / np.outer(tau, tau)
            # Train a normal SVM on the combined kernel.
            svc = SVC(C=self.C, kernel="precomputed", class_weight=self.class_weight).fit(Kq, y)
            ay = np.zeros(N); ay[svc.support_] = svc.dual_coef_[0]
            b = float(svc.intercept_[0])
            # Value of the dual objective. We keep it for the training curves.
            obj = np.abs(ay).sum() - 0.5 * ay @ Kq @ ay
            # Save the model of this round.
            self.states.append(dict(ay=ay.copy(), b=b, gamma=gamma.copy(), h=h.copy(), tau=tau.copy(),
                                    H=np.unique(h, axis=0) if self.mode == "switch" else None))
            # Step A: see how much each kernel helps, then move the weights towards the helpful ones.
            v = [ay * h[:, p] / tau for p in range(P)]
            S = np.array([v[p] @ Ks[p] @ v[p] for p in range(P)])
            sigma = S / max(S.sum(), 1e-12)
            gamma_used = gamma.copy()
            gamma = project_simplex(gamma + self.eta * (sigma - sigma.mean()))
            self.history.append(dict(iter=it + 1, objective=float(obj), **{f"gamma_{p}": float(gamma_used[p]) for p in range(P)},
                                     frac_all_kernels=float((h > 0).all(1).mean())))
            # Steps B and C, switch mode only: each sample picks the smallest set of kernels that still classifies it well.
            if self.mode == "switch":
                g = np.stack([gamma_used[p] * (Ks[p] @ v[p]) for p in range(P)], 1)
                f = (g * h).sum(1) / tau + b
                slack = np.maximum(0.0, 1.0 - y * f)
                M = y[:, None] * ((g @ self.patterns.T) / tau[:, None] + b)
                feasible = M >= (1.0 - slack)[:, None] - 1e-12
                n_active = self.patterns.sum(1)
                new_h = np.empty_like(h)
                for i in range(N):
                    if feasible[i].any():
                        cand = np.nonzero(feasible[i])[0]
                        k = cand[np.lexsort((-M[i, cand], n_active[cand]))[0]]
                    else:
                        k = int(np.argmax(M[i]))
                    new_h[i] = self.patterns[k]
                h = new_h
                v = [ay * h[:, p] / tau for p in range(P)]
                S2 = np.maximum([v[p] @ Ks[p] @ v[p] for p in range(P)], 0)
                w = gamma * np.sqrt(S2)
                tau = np.maximum((h * w).sum(1) / max(w.sum(), 1e-12), 1e-3)
            # Stop early when the objective no longer changes.
            if prev_obj is not None and abs(obj - prev_obj) / max(abs(prev_obj), 1e-12) < self.eps:
                break
            prev_obj = obj
        return self

    # Scores for new samples, using the saved model of the chosen round.
    def decision_function(self, Kx, n_iter=None, gates_x=None):
        st = self.states[(n_iter or len(self.states)) - 1]
        P = Kx.shape[0]
        if self.mode == "gate":
            hx = np.sqrt(gates_x)
            tx = np.sqrt(np.maximum((hx ** 2) @ st["gamma"], 1e-9))
            s = np.zeros(Kx.shape[1])
            for p in range(P):
                s += st["gamma"][p] * hx[:, p] * (Kx[p] @ (st["ay"] * st["h"][:, p] / st["tau"]))
            return s / tx + st["b"]
        best = None
        for hp in st["H"]:
            s = np.zeros(Kx.shape[1])
            for p in range(P):
                if hp[p]:
                    s += st["gamma"][p] * (Kx[p] @ (st["ay"] * st["h"][:, p] / st["tau"]))
            s += st["b"]
            best = s if best is None else np.maximum(best, s)
        return best


# Three classes mean three one vs rest models. The class with the highest score wins.
class SAMKLClassifier:

    def __init__(self, C=1.0, max_iter=config.SAMKL_MAX_ITER, mode="switch", class_weight=None, **kw):
        self.C, self.max_iter, self.mode, self.class_weight, self.kw = C, max_iter, mode, class_weight, kw
        self.models = {}

    def fit(self, Ks, y, gates=None):
        y = np.asarray(y)
        for l in config.LABELS:
            yy = np.where(y == l, 1.0, -1.0)
            self.models[l] = BinarySAMKL(self.C, self.max_iter, mode=self.mode,
                                         class_weight=self.class_weight, **self.kw).fit(Ks, yy, gates)
        return self

    @property
    def n_states(self):
        return min(len(m.states) for m in self.models.values())

    def scores(self, Kx, n_iter=None, gates_x=None):
        return np.stack([self.models[l].decision_function(Kx, n_iter, gates_x) for l in config.LABELS], 1)

    def predict(self, Kx, n_iter=None, gates_x=None):
        return np.array(config.LABELS)[self.scores(Kx, n_iter, gates_x).argmax(1)]

    # Average kernel weights over the three classes. Used for the kernel weight plot.
    def mean_gamma(self, n_iter=None):
        k = (n_iter or self.n_states) - 1
        return np.mean([self.models[l].states[k]["gamma"] for l in config.LABELS], 0)
