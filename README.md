# Double/debiased machine learning with stacking and sample-weight support.

[Usage](#usage) | [Quickstart](#quickstart) | [Example](#example) | [API](#api) | [Tests](#tests) | [References](#references)

The package provides a convenience wrapper for common [DoubleML](https://docs.doubleml.org/stable/index.html) estimators ([PLR](https://docs.doubleml.org/stable/api/generated/doubleml.plm.DoubleMLPLR.html#doubleml.plm.DoubleMLPLR), [IRM](https://docs.doubleml.org/stable/api/generated/doubleml.irm.DoubleMLIRM.html#doubleml.irm.DoubleMLIRM), [DiDCS](https://docs.doubleml.org/stable/api/generated/doubleml.did.DoubleMLDIDCS.html#doubleml.did.DoubleMLDIDCS)), combining double/debiased machine learning (Chernozhukov et al., [2018](https://academic.oup.com/ectj/article/21/1/C1/5056401)) with [scikit-learn](https://scikit-learn.org/stable/index.html) [stacking](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingRegressor.html) (Wolpert, [1992](https://www.sciencedirect.com/science/article/pii/S0893608005800231); Ahrens et al., [2024](https://journals.sagepub.com/doi/full/10.1177/1536867X241233641), [2025](https://onlinelibrary.wiley.com/doi/full/10.1002/jae.3103)) and extending them with sample-weight support for the analysis of survey data.

![diagram](./figures/stackeddml-sw.png)

## Usage

1. Clone the repository and make it your working directory.
2. Create and activate a Python virtual environment (recommended).
3. Install runtime dependencies.

Required core packages include: `numpy`, `pandas`, `scikit-learn`, `doubleml`, `scipy`.

Install with pip:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you don't want to use a requirements file, install the main deps directly:
```bash
pip install numpy pandas scikit-learn doubleml scipy
```

## Quickstart

Run the included smoke test to exercise a full DiDCS estimation on synthetic data:

```bash
# from repository root
PYTHONPATH=. ./.venv/bin/python tests/smoke_didcs.py
```

The smoke test uses `tests/smoke_didcs.py` and prints the fitted DoubleML object and the stacking coefficients for nuisance models.

## Example

Minimal example using the public API:

```python
import pandas as pd
from sklearn.linear_model import LinearRegression
from stackeddml_sw.models import DiDcs
from stackeddml_sw.utils import normalize_stacking_coefs

# create toy data
df = pd.DataFrame({
	'y': ..., 'D': ..., 'T': ..., 'X1': ..., 'X2': ..., 'w': ...
})

res = DiDcs(df,
			y_name='y', d_name='D', t_name='T', x_name_list=['X1','X2'],
			weight_name='w',
			base_learners_g=[('lr', LinearRegression())], final_learner_g=LinearRegression(),
			base_learners_m=[('lr', LinearRegression())], final_learner_m=LinearRegression(),
			cf_k=5, cv_k=5, random_seed=42)

# Normalize stacking coefficients across models
norm = normalize_stacking_coefs(res)
print('g nuisances:', norm['g'].keys())
print('m nuisance:', norm['m'])
```

## API

- `stackeddml_sw/models.py` — main entry points: `plr`, `irm`, `DiDcs` (stacked nuisance estimation + DoubleML wrappers). See: [stackeddml_sw/models.py](stackeddml_sw/models.py#L1)
- `stackeddml_sw/utils.py` — helpers: `kfold_indices`, `kfold_indices_by_treatment`, `kfold_indices_by_treatment_4`, `normalize_stacking_coefs`, `print_q`, `sort_ndarray`. See: [stackeddml_sw/utils.py](stackeddml_sw/utils.py#L1)
- `stackeddml_sw/estimators.py` — constrained least-squares stacking estimators (`ConstrLS`, `ConstrLSClassifier`).

Notes:
- Return formats differ across `plr`/`irm`/`DiDcs` by design (they expose different nuisance sets). Use `normalize_stacking_coefs` to obtain a consistent `{'g': {...}, 'm': ...}` mapping when writing downstream code or tests.

## Functions

This section lists the primary high-level functions and their purpose. It mirrors the compact functions list style from the example README so you can quickly locate the main entry points.

- `plr(data, y_name, d_name, x_name_list, weight_name, base_learners_l, base_learners_m, final_learner_l, final_learner_m, sample_weights_on, type_l, type_m, cf_k, cv_k, random_seed, quietly)`
	- Partially Linear Regression (PLR) wrapper. Fits stacked nuisance models for `l(X)=E[Y|X]` and `m(X)=E[D|X]`, then runs `DoubleMLPLR` with external predictions. Returns a dictionary with the DoubleML object and stacking coefficients.

- `irm(data, y_name, d_name, x_name_list, weight_name, base_learners_g, final_learner_g, base_learners_m, final_learner_m, sample_weights_on, type_g, type_m, cf_k, cv_k, random_seed, quietly)`
	- Interactive Regression Model (IRM). Fits `g0(X)=E[Y|X,D=0]`, `g1(X)=E[Y|X,D=1]`, and `m(X)=E[D|X]` via stacking and cross-fitting, then runs `DoubleMLIRM` with external predictions. Returns a dict with model and stacking coefficients.

- `DiDcs(data, y_name, d_name, t_name, x_name_list, weight_name, base_learners_g, final_learner_g, base_learners_m, final_learner_m, sample_weights_on, type_g, type_m, cf_k, cv_k, random_seed, quietly)`
	- Difference-in-Differences for repeated cross-sections using stacked nuisances and `DoubleMLDIDCS`. Estimates `g_d0_t0`, `g_d0_t1`, `g_d1_t0`, `g_d1_t1` and `m`, returning fitted object and stacking coefficients per nuisance.

- `normalize_stacking_coefs(results: dict) -> dict` (in `stackeddml_sw.utils`)
	- Helper to normalize differing stacking-coefficient return formats across `plr`/`irm`/`DiDcs` into `{'g': {...}, 'm': ...}` for downstream consumption.

## Tests

We include a small pytest suite and a CI workflow that exercises the three core model wrappers (`plr`, `irm`, `DiDcs`). Run tests locally with the repository venv:

```bash
PYTHONPATH=. ./.venv/bin/python -m pytest -q
```

Files of interest:

- `tests/smoke_didcs.py` — simple runnable script demonstrating `DiDcs` on synthetic data.
- `tests/test_didcs.py` — initial pytest smoke test for `DiDcs`.
- `tests/test_models_matrix.py` — parametrized pytest that runs smoke checks for `plr`, `irm`, and `DiDcs` (the test matrix).
- `.github/workflows/ci.yml` — GitHub Actions workflow that installs deps and runs the pytest suite on push/PR.

When running tests you may see deprecation warnings from `doubleml` (the code currently uses a couple of APIs flagged for future removal). These are non-fatal; we can update the model wrappers to newer DoubleML APIs to silence them.

## References

- DoubleML: Chernozhukov et al., Double Machine Learning for Treatment and Causal Parameters.
- See internal `tests/smoke_didcs.py` for a runnable example.

---

## Changelog & Deprecations

- 2026-08-18: Added `tests/test_models_matrix.py` (PLR/IRM/DiDCS smoke matrix), `tests/test_didcs.py`, `tests/smoke_didcs.py`, `requirements.txt`, and GitHub Actions CI workflow `.github/workflows/ci.yml`.
- 2026-08-18: Introduced `stackeddml_sw/utils.normalize_stacking_coefs` to normalize stacking coefficient outputs across models.

Deprecation notes:
- Some `doubleml` APIs used by the model wrappers currently raise deprecation warnings (for example `DoubleMLDIDData` and `DoubleMLDIDCS`). These warnings are non-fatal but indicate the package will change in a future `doubleml` release.

Migration suggestions:
- When upgrading `doubleml`, replace `DoubleMLDIDData` with `DoubleMLPanelData` and review `DoubleMLDIDCS` usage; the library may provide updated classes such as `DoubleMLDIDCSBinary` or alternatives for binary outcomes.
- Consider adding a small adaptor layer in `stackeddml_sw.models` to detect the installed `doubleml` version and use the appropriate data/estimator classes to preserve compatibility across `doubleml` releases.

If you want, I can implement the adaptor and remove the deprecation warnings by updating the model wrappers now.
