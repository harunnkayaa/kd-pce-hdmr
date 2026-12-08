# Knowledge distillation into analytically decomposable students

Code for the MSc candidate assignment of the TÜBİTAK 1001 project on explainable AI and knowledge
distillation (ITU). A frozen XGBoost teacher is distilled into two interpretable students that share
the same second-order HDMR form:

* **PCE-HDMR**: sparse polynomial chaos expansion with data-driven (arbitrary) orthonormal
  polynomials, univariate terms plus pairwise products, LassoCV selection and OLS refit. Sobol'
  indices are computed analytically from the coefficients (`src/pce_hdmr.py`).
* **GA²M / EBM**: Explainable Boosting Machine with pairwise interactions, distilled as in
  Distill-and-Compare (Tan et al., 2018).

The explanations of both students are compared with each other and with interventional TreeSHAP
on the teacher. A CART tree is included as a reference surrogate.

## Reproduce

Tested with Python 3.13 on Linux, 2 CPU cores.

```bash
pip install -r requirements.txt
bash data/get_data.sh                 # downloads fico.csv and readmission.csv (git, ~30 MB)
cd src
python test_ishigami.py               # sanity check of the Sobol' indices (about 10 s)
python run_experiments.py             # 2 datasets x 3 seeds (about 15 min on 2 cores)
python make_figures.py                # figures/*.pdf and figures/table_*.tex
cd ../report && latexmk -pdf main.tex # the report
```

`run_experiments.py --seeds 0 --datasets fico` runs a single quick configuration.

## Layout

| path | content |
|---|---|
| `src/data.py` | loading, constant-column removal, stratified 60/20/20 split |
| `src/pce_hdmr.py` | PCE-HDMR student, lasso-path complexity sweep, analytic Sobol' indices, dependence diagnostics |
| `src/students.py` | teacher training, EBM student, TreeSHAP, variance-based importances, local attributions |
| `src/metrics.py` | fidelity (agreement, hard-region agreement, log-odds R²) and explanation agreement |
| `src/run_experiments.py` | the full experiment; writes `results/results_<dataset>.json` and `results/arrays_<dataset>.npz` |
| `src/make_figures.py` | figures, LaTeX tables, `results/summary.json` |
| `results/` | outputs of the run used in the report, including the frozen teachers (`teacher_*.json`) |
| `report/` | LaTeX source of the report |

## Data

* FICO HELOC (FICO Explainable ML Challenge, 2018): 10,459 rows, 23 features.
* Diabetes 130-US hospitals (Strack et al., 2014, doi:10.1155/2014/781670): 101,763 rows,
  150 features after one-hot encoding.

Both are taken from the cleaned copies in [imodels-data](https://github.com/csinva/imodels-data).

## Notes

* Students are fitted to the teacher's log-odds (`output_margin=True`) on the training inputs.
* For datasets with more than 30 features, pairwise PCE terms are restricted to the 20 inputs with
  the largest first-order variance in a preliminary additive fit.
* `PCEHDMR.dependence_diagnostics` compares the analytic variance Σc² with the empirical variance of
  the student. A ratio far from 1 means the analytic Sobol' indices should not be read as a
  variance decomposition of the data.
