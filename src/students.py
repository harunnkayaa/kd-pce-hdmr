"""Teacher, the two interpretable students and the post-hoc explainer."""
import numpy as np
import shap
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingRegressor
from sklearn.metrics import log_loss

from pce_hdmr import PCEHDMR


# ------------------------------------------------------------------ teacher
def train_teacher(X_tr, y_tr, X_va, y_va, seed=0):
    """XGBoost teacher; depth chosen on validation log-loss, early stopping on validation."""
    best = None
    for depth in (3, 4, 6):
        m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=depth, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                              early_stopping_rounds=100, eval_metric="logloss", random_state=seed,
                              n_jobs=2, tree_method="hist")
        m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        ll = log_loss(y_va, m.predict_proba(X_va)[:, 1])
        if best is None or ll < best[0]:
            best = (ll, depth, m)
    return best[2], best[1]


def teacher_logit(model, X):
    return model.predict(X, output_margin=True)


# ------------------------------------------------------------------ students
def fit_pce(X, z, n_features, seed=0, max_order=2):
    n_screen = None if n_features <= 30 else 20
    return PCEHDMR(p1=4, p2=3, max_order=max_order, n_screen=n_screen, random_state=seed,
                   n_jobs=2).fit(X, z)


def fit_ebm(X, z, feature_names, interactions=10, seed=0):
    m = ExplainableBoostingRegressor(feature_names=list(feature_names), interactions=interactions,
                                     outer_bags=8, n_jobs=2, random_state=seed)
    m.fit(X, z)
    return m


def ebm_terms(m):
    """list of tuples of feature indices, one per EBM term."""
    return [tuple(t) for t in m.term_features_]


def ebm_n_params(m):
    """number of piecewise-constant values the user would have to read (bins of all terms)."""
    return int(sum(np.asarray(s).size for s in m.term_scores_))


# ------------------------------------------------------------------ explanations
def importance_from_components(comp_values, comp_feats, d):
    """Variance-based importances from additive components.
    first-order: Var(f_i)/sum Var ; total-like: sum over components containing i."""
    v = np.array([np.var(c) for c in comp_values])
    v = v / v.sum()
    first, total = np.zeros(d), np.zeros(d)
    for val, u in zip(v, comp_feats):
        for j in u:
            total[j] += val
        if len(u) == 1:
            first[u[0]] += val
    return first, total


def local_from_components(comp_values, comp_feats, d):
    """Local attribution: main effect + half of each pairwise component (Shapley split)."""
    n = len(comp_values[0])
    A = np.zeros((n, d))
    for c, u in zip(comp_values, comp_feats):
        c = np.asarray(c) - np.mean(c)
        for j in u:
            A[:, j] += c / len(u)
    return A


def shap_teacher(model, X_bg, X_explain):
    """Interventional TreeSHAP on the teacher's log-odds output."""
    expl = shap.TreeExplainer(model, data=X_bg, feature_perturbation="interventional",
                              model_output="raw")
    return expl.shap_values(X_explain, check_additivity=False)
