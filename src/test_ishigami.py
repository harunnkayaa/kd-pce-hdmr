"""Sanity check of the PCE-HDMR implementation on the Ishigami function, whose Sobol' indices are
known analytically (a=7, b=0.1): S1 = (0.314, 0.442, 0), ST = (0.558, 0.442, 0.244)."""
import numpy as np

from pce_hdmr import PCEHDMR


def ishigami(X, a=7.0, b=0.1):
    return np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2 + b * X[:, 2] ** 4 * np.sin(X[:, 0])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(-np.pi, np.pi, (4000, 3))
    m = PCEHDMR(p1=10, p2=12).fit(X, ishigami(X))
    S1, ST, _, _ = m.sobol()
    Xt = rng.uniform(-np.pi, np.pi, (4000, 3))
    yt = ishigami(Xt)
    r2 = 1 - np.mean((m.predict(Xt) - yt) ** 2) / yt.var()
    print("S1 =", S1.round(3), " expected [0.314 0.442 0.   ]")
    print("ST =", ST.round(3), " expected [0.558 0.442 0.244]")
    print(f"test R2 = {r2:.4f}, terms = {m.n_terms}")
    assert np.allclose(ST, [0.558, 0.442, 0.244], atol=0.02)
