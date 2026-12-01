# Makes one kernel (a similarity matrix) per view. We use a linear kernel and normalise it so every sample has similarity 1 with itself.

import numpy as np
import config


# Dot products between two sets of samples.
def _gram(A, B):
    return (A @ B.T).toarray() if hasattr(A, "toarray") else A @ B.T


# Dot product of every sample with itself.
def self_similarity(X):
    return np.asarray(X.multiply(X).sum(axis=1)).ravel()


# Kernels between training samples, and between other samples and the training samples.
def compute_kernels(train_feats, other_feats=None):
    names = config.KERNEL_NAMES
    Ktr, Kot = [], []
    for p in names:
        Xtr = train_feats[p]
        dtr = np.sqrt(np.maximum(self_similarity(Xtr), 1e-12))
        K = _gram(Xtr, Xtr) / np.outer(dtr, dtr)
        Ktr.append(K)
        if other_feats is not None:
            Xo = other_feats[p]
            do = np.sqrt(np.maximum(self_similarity(Xo), 1e-12))
            Kot.append(_gram(Xo, Xtr) / np.outer(do, dtr))
    Ktr = np.stack(Ktr)
    return (Ktr, np.stack(Kot)) if other_feats is not None else Ktr
