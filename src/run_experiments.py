"""Runs all experiments of Part B.

usage: python src/run_experiments.py [--seeds 0 1 2] [--datasets fico readmission]
Writes results/results_<dataset>.json and results/arrays_<dataset>.npz
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor

import data
import metrics as M
import students as S

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

MAX_TRAIN = {"fico": None, "readmission": 30000}
N_EXPLAIN, N_BG = 1000, 100


def pce_local(pce, X, d):
    comp = pce.components(X)
    vals, feats = list(comp.values()), list(comp.keys())
    return S.local_from_components(vals, feats, d), vals, feats


def ebm_local(ebm, X, d):
    T = ebm.eval_terms(X)
    feats = S.ebm_terms(ebm)
    vals = [T[:, k] for k in range(T.shape[1])]
    return S.local_from_components(vals, feats, d), vals, feats


def run(name, seed, tradeoff=False):
    t0 = time.time()
    X, y = data.load(name)
    names = list(X.columns)
    d = X.shape[1]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data.split(X, y, seed=seed, max_train=MAX_TRAIN[name])
    Xtr_np, Xte_np = Xtr.to_numpy(), Xte.to_numpy()
    out = dict(dataset=name, seed=seed, n_features=d, n_train=len(Xtr), n_val=len(Xva), n_test=len(Xte))

    # ---- teacher (frozen after training) ----
    teacher, depth = S.train_teacher(Xtr, ytr, Xva, yva, seed=seed)
    teacher.save_model(RES / f"teacher_{name}_seed{seed}.json")
    z_tr, z_te = S.teacher_logit(teacher, Xtr), S.teacher_logit(teacher, Xte)
    out["teacher"] = dict(max_depth=depth, n_trees=int(teacher.best_iteration + 1), **M.predictive(yte, z_te))

    # ---- students distilled on (X_train, teacher log-odds) ----
    models = {}
    models["PCE-HDMR"] = S.fit_pce(Xtr_np, z_tr, d, seed=seed, max_order=2)
    models["PCE (1st order)"] = S.fit_pce(Xtr_np, z_tr, d, seed=seed, max_order=1)
    models["EBM (GA2M)"] = S.fit_ebm(Xtr, z_tr, names, interactions=10, seed=seed)
    models["EBM (GAM)"] = S.fit_ebm(Xtr, z_tr, names, interactions=0, seed=seed)
    models["Tree d=4"] = DecisionTreeRegressor(max_depth=4, random_state=seed).fit(Xtr_np, z_tr)
    models["Tree d=8"] = DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=seed).fit(Xtr_np, z_tr)

    out["students"] = {}
    zs = {}
    for k, m in models.items():
        z_s = m.predict(Xte_np if not k.startswith("EBM") else Xte)
        zs[k] = z_s
        info = dict(**M.fidelity(z_te, z_s), **M.predictive(yte, z_s))
        if k.startswith("PCE"):
            info["n_coef"] = m.n_terms
            info["n_components"] = len({tuple(sorted({j for j, _ in t})) for t in m.terms_})
            info["n_candidates"] = m.n_candidates_
        elif k.startswith("EBM"):
            info["n_components"] = len(m.term_features_)
            info["n_params"] = S.ebm_n_params(m)
        else:
            info["n_leaves"] = int(m.get_n_leaves())
        out["students"][k] = info

    # ---- explanations ----
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(Xte), size=min(N_EXPLAIN, len(Xte)), replace=False)
    bg = Xtr.iloc[rng.choice(len(Xtr), size=N_BG, replace=False)]
    Xe = Xte.iloc[idx]
    phi = S.shap_teacher(teacher, bg, Xe)
    imp_shap = np.abs(phi).mean(0)

    pce = models["PCE-HDMR"]
    S1, ST, S2, _ = pce.sobol()
    A_pce, pv, pf = pce_local(pce, Xe.to_numpy(), d)
    ebm = models["EBM (GA2M)"]
    A_ebm, ev, ef = ebm_local(ebm, Xe, d)
    e_first, e_total = S.importance_from_components(ev, ef, d)
    p_first_emp, p_total_emp = S.importance_from_components(pv, pf, d)

    out["explanations"] = dict(
        global_=dict(
            pce_vs_ebm=M.rank_agreement(ST, e_total),
            pce_vs_shap=M.rank_agreement(ST, imp_shap),
            ebm_vs_shap=M.rank_agreement(e_total, imp_shap),
            pce_analytic_vs_empirical=M.rank_agreement(ST, p_total_emp),
        ),
        local=dict(
            pce_vs_ebm=M.local_agreement(A_pce, A_ebm),
            pce_vs_shap=M.local_agreement(A_pce, phi),
            ebm_vs_shap=M.local_agreement(A_ebm, phi),
        ),
        pce_dependence=pce.dependence_diagnostics(Xte_np),
        pce_sum_S1=float(S1.sum()),
        top_pairs_pce=sorted([(names[a], names[b], v) for (a, b), v in S2.items()], key=lambda t: -t[2])[:5],
        top_pairs_ebm=sorted([(names[u[0]], names[u[1]], float(np.var(v)))
                              for v, u in zip(ev, ef) if len(u) == 2], key=lambda t: -t[2])[:5],
    )

    # ---- failure analysis ----
    p_te = 1 / (1 + np.exp(-z_te))
    conf = np.abs(p_te - 0.5)
    bins = np.quantile(conf, [0, .2, .4, .6, .8, 1.0])
    b = np.clip(np.digitize(conf, bins[1:-1]), 0, 4)
    fail = {}
    for k in ("PCE-HDMR", "EBM (GA2M)"):
        dis = (z_te > 0) != (zs[k] > 0)
        fail[k] = dict(disagree_by_conf_quintile=[float(dis[b == i].mean()) for i in range(5)],
                       share_of_disagreements_in_lowest_quintile=float(dis[b == 0].sum() / max(dis.sum(), 1)))
        if name == "fico":
            special = (Xte_np == -9).all(1)  # applicants without any credit-bureau record
            res = np.abs(zs[k] - z_te)
            fail[k]["mae_logit_special"] = float(res[special].mean())
            fail[k]["mae_logit_regular"] = float(res[~special].mean())
            fail[k]["frac_special"] = float(special.mean())
            fail[k]["disagree_special"] = float(dis[special].mean())
            fail[k]["disagree_regular"] = float(dis[~special].mean())
    out["failure"] = fail

    # ---- interpretability / fidelity trade-off (seed 0 only) ----
    if tradeoff:
        tr = {"PCE-HDMR": [], "EBM": [], "Tree": []}
        for n_coef, z_s in pce.path(Xtr_np, z_tr, Xte_np, n_points=14):
            tr["PCE-HDMR"].append(dict(n_coef=n_coef, **M.fidelity(z_te, z_s)))
        for k_int in (0, 3, 10, 30):
            m = S.fit_ebm(Xtr, z_tr, names, interactions=k_int, seed=seed)
            tr["EBM"].append(dict(interactions=k_int, n_components=len(m.term_features_),
                                  n_params=S.ebm_n_params(m), **M.fidelity(z_te, m.predict(Xte))))
        for dep in (2, 3, 4, 6, 8, 10, 12):
            m = DecisionTreeRegressor(max_depth=dep, min_samples_leaf=20, random_state=seed).fit(Xtr_np, z_tr)
            tr["Tree"].append(dict(depth=dep, n_leaves=int(m.get_n_leaves()), **M.fidelity(z_te, m.predict(Xte_np))))
        out["tradeoff"] = tr

        # arrays for figures
        top = np.argsort(-imp_shap)[:4]
        np.savez(RES / f"arrays_{name}.npz", names=np.array(names), ST=ST, S1=S1, ebm_total=e_total,
                 ebm_first=e_first, shap=imp_shap, top=top, Xe=Xe.to_numpy(),
                 A_pce=A_pce, A_ebm=A_ebm, phi=phi,
                 pce_main=np.array([pv[pf.index((j,))] if (j,) in pf else np.zeros(len(Xe)) for j in top]),
                 ebm_main=np.array([ev[ef.index((j,))] if (j,) in ef else np.zeros(len(Xe)) for j in top]))
    out["runtime_s"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--datasets", nargs="+", default=["fico", "readmission"])
    a = ap.parse_args()
    for name in a.datasets:
        res = []
        for s in a.seeds:
            r = run(name, s, tradeoff=(s == a.seeds[0]))
            print(json.dumps({k: r[k] for k in ("dataset", "seed", "teacher", "runtime_s")}), flush=True)
            for k, v in r["students"].items():
                print(f"   {k:16s} agree={v['agreement']:.3f} r2={v['r2_logit']:.3f} auc={v['auc']:.3f}", flush=True)
            res.append(r)
            with open(RES / f"results_{name}.json", "w") as f:
                json.dump(res, f, indent=1, default=float)
