"""Fidelity and explanation-agreement metrics."""
import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score


def fidelity(z_teacher, z_student):
    """Fidelity of a student (log-odds output) to the teacher (log-odds output)."""
    agree = np.mean((z_teacher > 0) == (z_student > 0))
    r2 = 1 - np.mean((z_teacher - z_student) ** 2) / np.var(z_teacher)
    # agreement on the hard region: teacher probability within 0.35..0.65
    p = 1 / (1 + np.exp(-z_teacher))
    hard = (p > 0.35) & (p < 0.65)
    agree_hard = np.mean((z_teacher[hard] > 0) == (z_student[hard] > 0))
    return dict(agreement=float(agree), r2_logit=float(r2), agreement_hard=float(agree_hard),
                frac_hard=float(hard.mean()))


def predictive(y, z):
    return dict(acc=float(accuracy_score(y, z > 0)), auc=float(roc_auc_score(y, z)))


def rank_agreement(a, b, ks=(5, 10)):
    out = dict(spearman=float(spearmanr(a, b)[0]), kendall=float(kendalltau(a, b)[0]))
    for k in ks:
        ta, tb = set(np.argsort(-a)[:k]), set(np.argsort(-b)[:k])
        out[f"top{k}"] = len(ta & tb) / k
    return out


def local_agreement(A, B, k=3):
    """mean cosine similarity and top-k overlap (by |attribution|) of per-instance attributions."""
    num = (A * B).sum(1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-12
    ta = np.argsort(-np.abs(A), axis=1)[:, :k]
    tb = np.argsort(-np.abs(B), axis=1)[:, :k]
    overlap = np.mean([len(set(x) & set(y)) / k for x, y in zip(ta, tb)])
    return dict(cosine=float(np.mean(num / den)), topk=float(overlap))
