"""Figures and LaTeX tables from results/*.json and results/arrays_*.npz."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)
C = {"PCE": "#257de0", "EBM": "#f47230", "SHAP": "#00b894", "Tree": "#f2a600"}
TXT, GRID = "#191919", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": TXT,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300})
TITLE = {"fico": "FICO HELOC (d=23)", "readmission": "Diabetes readmission (d=150)"}


def load(name):
    return json.load(open(RES / f"results_{name}.json"))


def short(n, k=26):
    return n if len(n) <= k else n[: k - 1] + "…"


# ---------------- Fig 1: fidelity vs complexity ----------------
def fig_tradeoff():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=False)
    for ax, name in zip(axes, ["fico", "readmission"]):
        tr = load(name)[0]["tradeoff"]
        p = sorted(tr["PCE-HDMR"], key=lambda r: r["n_coef"])
        ax.plot([r["n_coef"] for r in p], [r["r2_logit"] for r in p], "-o", color=C["PCE"], lw=2, ms=4,
                label="PCE-HDMR (coefficients)")
        e = tr["EBM"]
        ax.plot([r["n_params"] for r in e], [r["r2_logit"] for r in e], "-s", color=C["EBM"], lw=2, ms=4,
                label="EBM (bin values)")
        for r in (e[0], e[-1]):
            ax.annotate(f"{r['interactions']} pairs", (r["n_params"], r["r2_logit"]), fontsize=6,
                        xytext=(-6, 6), textcoords="offset points", color="#666666", ha="center")
        t = tr["Tree"]
        ax.plot([r["n_leaves"] for r in t], [r["r2_logit"] for r in t], "-^", color=C["Tree"], lw=2, ms=4,
                label="Decision tree (leaves)")
        ax.set_xscale("log")
        ax.set_xlabel("number of parameters a reader must inspect (log)")
        ax.set_ylabel("fidelity $R^2$ on teacher log-odds")
        ax.set_title(TITLE[name], fontsize=8.5, color=TXT)
        ax.set_ylim(0.4 if name == "fico" else 0.3, 1.05)
    axes[0].legend(loc="lower right", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "tradeoff.pdf")
    plt.close(fig)


# ---------------- Fig 2: global importance ----------------
def fig_importance():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, name in zip(axes, ["fico", "readmission"]):
        a = np.load(RES / f"arrays_{name}.npz", allow_pickle=True)
        names = a["names"]
        imps = {"PCE $S_{T}$ (analytic)": a["ST"] / a["ST"].sum(),
                "EBM var. share": a["ebm_total"] / a["ebm_total"].sum(),
                "TreeSHAP mean|$\\phi$|": a["shap"] / a["shap"].sum()}
        order = np.argsort(-a["shap"])[:10][::-1]
        y = np.arange(len(order))
        h = 0.26
        for k, (lab, v) in enumerate(imps.items()):
            col = [C["PCE"], C["EBM"], C["SHAP"]][k]
            ax.barh(y + (k - 1) * h, v[order], height=h * 0.9, color=col, label=lab)
        ax.set_yticks(y)
        ax.set_yticklabels([short(str(names[i])) for i in order], fontsize=6.5)
        ax.set_xlabel("normalised importance")
        ax.set_title(TITLE[name], fontsize=8.5, color=TXT)
        ax.grid(axis="y", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="lower center", ncol=3, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "importance.pdf")
    plt.close(fig)


# ---------------- Fig 3: main effects vs SHAP ----------------
def fig_effects():
    a = np.load(RES / "arrays_fico.npz", allow_pickle=True)
    names, Xe, top = a["names"], a["Xe"], a["top"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    for k, ax in enumerate(axes):
        j = top[k]
        x = Xe[:, j]
        o = np.argsort(x)
        phi = a["phi"][:, j]
        ax.scatter(x, phi, s=4, color=C["SHAP"], alpha=0.35, lw=0, label="TreeSHAP $\\phi_j$ (teacher)")
        pm = a["pce_main"][k] - a["pce_main"][k].mean()
        em = a["ebm_main"][k] - a["ebm_main"][k].mean()
        ax.plot(x[o], pm[o], color=C["PCE"], lw=2, label="PCE $f_j(x_j)$")
        ax.plot(x[o], em[o], color=C["EBM"], lw=1.2, label="EBM $f_j(x_j)$")
        ax.set_xlabel(short(str(names[j]), 30))
        if k == 0:
            ax.set_ylabel("effect on log-odds of 'Bad'")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, markerscale=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "effects_fico.pdf")
    plt.close(fig)


# ---------------- tables ----------------
def ms(vals, f="{:.3f}"):
    v = np.array(vals, float)
    return f.format(v.mean()) + r"{\scriptsize$\pm$" + f.format(v.std()) + "}"


def table_fidelity():
    rows = []
    for name in ["fico", "readmission"]:
        R = load(name)
        t = [r["teacher"] for r in R]
        rows.append(rf"\multicolumn{{6}}{{l}}{{\textit{{{TITLE[name]}}}}}\\")
        rows.append(rf"Teacher (XGBoost) & {np.mean([x['n_trees'] for x in t]):.0f} trees & -- & -- & -- & {ms([x['auc'] for x in t])} \\")
        for k in ["PCE-HDMR", "PCE (1st order)", "EBM (GA2M)", "EBM (GAM)", "Tree d=4", "Tree d=8"]:
            s = [r["students"][k] for r in R]
            if k.startswith("PCE"):
                cx = f"{np.mean([x['n_coef'] for x in s]):.0f} coef."
            elif k.startswith("EBM"):
                cx = f"{np.mean([x['n_params'] for x in s]):.0f} bins"
            else:
                cx = f"{np.mean([x['n_leaves'] for x in s]):.0f} leaves"
            rows.append(f"{k} & {cx} & {ms([x['agreement'] for x in s])} & "
                        f"{ms([x['agreement_hard'] for x in s])} & {ms([x['r2_logit'] for x in s])} & "
                        f"{ms([x['auc'] for x in s])} \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    body = "\n".join(rows)
    tex = (r"\begin{tabular}{lrcccc}\toprule" "\n"
           r"Student & Size & Agreement & Agr. (hard) & $R^2$ (log-odds) & AUC vs.\ $y$ \\ \midrule" "\n"
           + body + "\n" r"\bottomrule\end{tabular}")
    (FIG / "table_fidelity.tex").write_text(tex)


def table_agreement():
    rows = []
    for name in ["fico", "readmission"]:
        R = load(name)
        g = lambda pair, m: ms([r["explanations"]["global_"][pair][m] for r in R], "{:.2f}")
        l = lambda pair, m: ms([r["explanations"]["local"][pair][m] for r in R], "{:.2f}")
        lab = {"pce_vs_ebm": "PCE vs EBM", "pce_vs_shap": "PCE vs SHAP", "ebm_vs_shap": "EBM vs SHAP"}
        for i, pair in enumerate(lab):
            first = rf"\multirow{{3}}{{*}}{{{name.capitalize() if name != 'fico' else 'FICO'}}}" if i == 0 else ""
            rows.append(f"{first} & {lab[pair]} & {g(pair, 'spearman')} & {g(pair, 'top5')} & "
                        f"{g(pair, 'top10')} & {l(pair, 'cosine')} & {l(pair, 'topk')} \\\\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    tex = (r"\begin{tabular}{llccccc}\toprule" "\n"
           r" & & \multicolumn{3}{c}{Global ranking} & \multicolumn{2}{c}{Local attribution} \\"
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}" "\n"
           r"Data & Pair & Spearman & top-5 & top-10 & cosine & top-3 \\ \midrule" "\n"
           + "\n".join(rows) + "\n" r"\bottomrule\end{tabular}")
    (FIG / "table_agreement.tex").write_text(tex)


def summary():
    out = {}
    for name in ["fico", "readmission"]:
        R = load(name)
        dep = [r["explanations"]["pce_dependence"] for r in R]
        out[name] = dict(
            ratio=[d["ratio"] for d in dep], cov_share=[d["cov_share"] for d in dep],
            sumS1=[r["explanations"]["pce_sum_S1"] for r in R],
            analytic_vs_emp=[r["explanations"]["global_"]["pce_analytic_vs_empirical"]["spearman"] for r in R],
            fail={k: [r["failure"][k] for r in R] for k in R[0]["failure"]},
            pairs_pce=R[0]["explanations"]["top_pairs_pce"], pairs_ebm=R[0]["explanations"]["top_pairs_ebm"],
            n_cand=[r["students"]["PCE-HDMR"]["n_candidates"] for r in R],
            n_comp=[r["students"]["PCE-HDMR"]["n_components"] for r in R],
            runtime=[r["runtime_s"] for r in R])
    (RES / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    fig_tradeoff()
    fig_importance()
    fig_effects()
    table_fidelity()
    table_agreement()
    s = summary()
    for n, v in s.items():
        print(n, {k: (np.round(np.mean(x), 3) if isinstance(x, list) and x and isinstance(x[0], float) else '') for k, x in v.items()})
