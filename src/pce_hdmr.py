"""Sparse PCE student organised as a second-order HDMR.

Pipeline
1. Each input is mapped to z = 2*F_j(x) - 1 in [-1, 1] with its empirical CDF F_j
   (fitted on the distillation set). This removes scale/outlier problems and the
   special codes (-7/-8/-9) of the FICO data become a few low quantiles.
2. For every input an orthonormal polynomial family is built for the *empirical*
   marginal of z (arbitrary PCE, Oladyshkin & Nowak 2012) via a QR decomposition of
   the Vandermonde matrix. Degree is capped by (#unique values - 1), so binary inputs
   only get a degree-1 polynomial.
3. Basis = HDMR terms up to order two: univariate polynomials (degree <= p1) and
   bivariate tensor products psi_i^a psi_j^b with a+b <= p2 for a set of candidate
   pairs. In high dimension the candidate pairs are restricted to the top-K inputs of a
   first-order fit (screening), otherwise the basis grows as O(d^2).
4. Coefficients: LassoCV selects a sparse support, then OLS is refitted on the
   support (hybrid LAR/Lasso-OLS idea of Blatman & Sudret 2011).
5. Sobol' indices follow analytically from the coefficients (Sudret 2008), which is
   exact only if the inputs are independent; `dependence_diagnostics` measures how
   much that assumption is violated on data.
"""
import itertools

import numpy as np
from sklearn.linear_model import LassoCV, LinearRegression


class _Marginal:
    def __init__(self, x, degree):
        self.xs = np.sort(x)
        z = self._z(x)
        n_unique = len(np.unique(z))
        self.degree = int(min(degree, n_unique - 1))
        V = np.vander(z, self.degree + 1, increasing=True)  # 1, z, z^2, ...
        _, R = np.linalg.qr(V / np.sqrt(len(z)))
        s = np.sign(np.diag(R))
        s[s == 0] = 1
        self.Rinv = np.linalg.inv(R * s[:, None])  # psi = V @ Rinv  (orthonormal on data)

    def _z(self, x):
        # mid-rank empirical CDF -> [-1, 1]
        lo = np.searchsorted(self.xs, x, side="left")
        hi = np.searchsorted(self.xs, x, side="right")
        u = (lo + hi) / (2.0 * len(self.xs))
        return 2.0 * u - 1.0

    def eval(self, x):
        z = self._z(x)
        V = np.vander(z, self.degree + 1, increasing=True)
        return V @ self.Rinv  # columns: degree 0..p (col 0 == 1)


class PCEHDMR:
    def __init__(self, p1=4, p2=3, max_order=2, n_screen=None, cv=5, refit_ols=True,
                 random_state=0, n_jobs=None):
        self.p1, self.p2, self.max_order = p1, p2, max_order
        self.n_screen, self.cv, self.refit_ols = n_screen, cv, refit_ols
        self.random_state, self.n_jobs = random_state, n_jobs

    # ---------- basis ----------
    def _univariate(self, X):
        return [m.eval(X[:, j]) for j, m in enumerate(self.marg_)]

    def _design(self, U, terms):
        n = U[0].shape[0]
        Phi = np.empty((n, len(terms)))
        for k, t in enumerate(terms):
            col = np.ones(n)
            for (j, a) in t:
                col = col * U[j][:, a]
            Phi[:, k] = col
        return Phi

    def _first_order_terms(self):
        return [((j, a),) for j, m in enumerate(self.marg_) for a in range(1, min(self.p1, m.degree) + 1)]

    def _pair_terms(self, feats):
        out = []
        for i, j in itertools.combinations(sorted(feats), 2):
            di, dj = self.marg_[i].degree, self.marg_[j].degree
            for a in range(1, di + 1):
                for b in range(1, dj + 1):
                    if a + b <= self.p2:
                        out.append(((i, a), (j, b)))
        return out

    def _fit_sparse(self, Phi, y):
        las = LassoCV(cv=self.cv, alphas=60, max_iter=5000, random_state=self.random_state,
                      n_jobs=self.n_jobs, fit_intercept=True)
        las.fit(Phi, y)
        support = np.flatnonzero(np.abs(las.coef_) > 1e-10)
        return las, support

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.d_ = X.shape[1]
        self.marg_ = [_Marginal(X[:, j], self.p1) for j in range(self.d_)]
        U = self._univariate(X)
        terms1 = self._first_order_terms()
        if self.max_order >= 2:
            if self.n_screen is not None and self.n_screen < self.d_:
                # screening: first-order sparse fit, keep the top-K inputs by first-order variance
                Phi1 = self._design(U, terms1)
                las, sup = self._fit_sparse(Phi1, y)
                var = np.zeros(self.d_)
                for k in sup:
                    var[terms1[k][0][0]] += las.coef_[k] ** 2
                self.screened_ = np.argsort(-var)[: self.n_screen]
            else:
                self.screened_ = np.arange(self.d_)
            terms = terms1 + self._pair_terms(self.screened_)
        else:
            terms = terms1
        Phi = self._design(U, terms)
        self.n_candidates_ = len(terms)
        self.lasso_, support = self._fit_sparse(Phi, y)
        self._set_model(Phi, y, terms, support)
        # keep full design info for the complexity path
        self._all_terms = terms
        return self

    def _set_model(self, Phi, y, terms, support):
        self.terms_ = [terms[k] for k in support]
        if self.refit_ols and len(support) > 0:
            ols = LinearRegression().fit(Phi[:, support], y)
            self.coef_, self.c0_ = ols.coef_.copy(), float(ols.intercept_)
        else:
            self.coef_ = self.lasso_.coef_[support].copy()
            self.c0_ = float(self.lasso_.intercept_)

    def predict(self, X):
        U = self._univariate(np.asarray(X, float))
        if not self.terms_:
            return np.full(len(X), self.c0_)
        return self.c0_ + self._design(U, self.terms_) @ self.coef_

    @property
    def n_terms(self):
        return len(self.terms_)

    # ---------- complexity path (for the trade-off curve) ----------
    def path(self, X, y, X_eval, n_points=12):
        """Refit OLS on the supports along the lasso path; returns list of (n_terms, predictions)."""
        from sklearn.linear_model import lasso_path
        X = np.asarray(X, float)
        U = self._univariate(X)
        Phi = self._design(U, self._all_terms)
        mu, sd = Phi.mean(0), Phi.std(0) + 1e-12
        alphas, coefs, _ = lasso_path((Phi - mu) / sd, y - y.mean(), alphas=80, max_iter=3000)
        Phi_e = self._design(self._univariate(np.asarray(X_eval, float)), self._all_terms)
        out, seen = [], set()
        nnz = (np.abs(coefs) > 1e-10).sum(0)
        targets = np.unique(np.geomspace(1, max(nnz.max(), 2), n_points).astype(int))
        for t in targets:
            k = int(np.argmin(np.abs(nnz - t)))
            sup = np.flatnonzero(np.abs(coefs[:, k]) > 1e-10)
            if len(sup) == 0 or len(sup) in seen:
                continue
            seen.add(len(sup))
            ols = LinearRegression().fit(Phi[:, sup], y)
            out.append((len(sup), ols.predict(Phi_e[:, sup])))
        return out

    # ---------- analytic Sobol' indices ----------
    def sobol(self):
        """First-order, total and second-order indices from the coefficients."""
        c2 = self.coef_ ** 2
        D = c2.sum()
        S1, ST = np.zeros(self.d_), np.zeros(self.d_)
        S2 = {}
        for t, v in zip(self.terms_, c2):
            feats = tuple(sorted({j for j, _ in t}))
            for j in feats:
                ST[j] += v
            if len(feats) == 1:
                S1[feats[0]] += v
            else:
                S2[feats] = S2.get(feats, 0.0) + v
        return S1 / D, ST / D, {k: v / D for k, v in S2.items()}, D

    # ---------- HDMR component functions ----------
    def components(self, X):
        """Values of every HDMR component f_u(x_u) present in the model. dict: u -> array."""
        U = self._univariate(np.asarray(X, float))
        comp = {}
        for t, c in zip(self.terms_, self.coef_):
            u = tuple(sorted({j for j, _ in t}))
            col = np.ones(U[0].shape[0])
            for (j, a) in t:
                col = col * U[j][:, a]
            comp[u] = comp.get(u, 0.0) + c * col
        return comp

    def dependence_diagnostics(self, X):
        """Compare analytic variance (sum c^2) with the empirical variance of the student on X.
        cov_share = 1 - sum_u Var(f_u)/Var(f): share of variance carried by covariances between
        components, which is 0 for independent inputs (structural/correlative split, Li et al. 2010)."""
        comp = self.components(X)
        f = self.predict(X)
        var_f = f.var()
        sum_var = sum(np.var(v) for v in comp.values())
        _, _, _, D = self.sobol()
        return dict(var_analytic=float(D), var_empirical=float(var_f),
                    ratio=float(D / var_f), cov_share=float(1 - sum_var / var_f))
