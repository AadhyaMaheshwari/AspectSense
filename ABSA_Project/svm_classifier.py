# The classifiers we compare against. SAMKL itself is in adaptive_mkl.py.

import numpy as np
from scipy import sparse
from sklearn.svm import SVC, LinearSVC
from sklearn.linear_model import LogisticRegression
import config
from graph_construction import build_aspect_graph


# SVM on a fixed weighted sum of the kernels.
# Weights (1, 0, 0) mean word only, and equal weights give the uniform multi kernel baseline.
class KernelSVM:
    def __init__(self, weights=(1 / 3, 1 / 3, 1 / 3), C=1.0, class_weight=None):
        self.w = np.asarray(weights, float); self.C, self.cw = C, class_weight

    def _k(self, K):
        return np.tensordot(self.w, K, axes=1)

    def fit(self, Ktr, y):
        self.m = SVC(C=self.C, kernel="precomputed", class_weight=self.cw).fit(self._k(Ktr), y); return self

    def predict(self, Kx):
        return self.m.predict(self._k(Kx))


# Plain text baseline on the word and character features, with logistic regression or a linear SVM.
class TfidfClassifier:
    def __init__(self, kind="logreg", C=1.0, class_weight=None):
        self.kind, self.C, self.cw = kind, C, class_weight

    def _make(self):
        return (LogisticRegression(C=self.C, max_iter=2000, class_weight=self.cw) if self.kind == "logreg"
                else LinearSVC(C=self.C, class_weight=self.cw))

    def _x(self, F):
        return sparse.hstack([F["word"], F["char"]]).tocsr()

    def fit(self, Ftr, y):
        self.m = self._make().fit(self._x(Ftr), y)
        return self

    def predict(self, F):
        return self.m.predict(self._x(F))


# Rule baseline: count the opinion words linked to the aspect (flipped by negation) and take the majority.
class LexiconNegationRule:
    def __init__(self, negation_aware=True):
        self.neg = negation_aware

    def predict_instances(self, insts):
        out = []
        for i in insts:
            G = build_aspect_graph(i.doc, i.aspect_idx, self.neg, True)
            s = 0
            for u in G["ASP"]:
                if G.edges["ASP", u].get("rel") == "ASP-OPN":
                    lab = G.nodes[u]["label"]
                    s += 1 if lab.endswith("|+") else -1
            out.append("positive" if s > 0 else "negative" if s < 0 else "neutral")
        return np.array(out)


# Always predicts the most common class.
class MajorityClass:
    def fit(self, y):
        vals, cnt = np.unique(y, return_counts=True); self.label = vals[cnt.argmax()]; return self

    def predict(self, n):
        return np.array([self.label] * n)
