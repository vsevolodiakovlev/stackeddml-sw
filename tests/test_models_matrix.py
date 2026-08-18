import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from stackeddml_sw.models import plr, irm, DiDcs
from stackeddml_sw.utils import normalize_stacking_coefs


@pytest.mark.parametrize("model_name", ["plr", "irm", "DiDcs"])
def test_models_matrix_smoke(model_name):
    np.random.seed(1)
    n = 200
    X1 = np.random.normal(size=n)
    X2 = np.random.normal(size=n)
    D = np.random.binomial(1, 0.5, size=n)
    T = np.random.binomial(1, 0.5, size=n)
    beta = 1.2
    # Use continuous outcome for IRM/DiD; for PLR the current implementation
    # constructs dummy classifiers as internal learners, so use a binary outcome
    # for the PLR smoke check to avoid learner-type mismatch in DoubleML.
    if model_name == 'plr':
        lin = 1.0 + 0.4 * X1 - 0.2 * X2 + beta * (D * T)
        p = 1 / (1 + np.exp(-lin))
        y = np.random.binomial(1, p, size=n)
    else:
        y = 1.0 + 0.4 * X1 - 0.2 * X2 + beta * (D * T) + np.random.normal(scale=1.0, size=n)

    df = pd.DataFrame({
        'y': y,
        'D': D,
        'T': T,
        'X1': X1,
        'X2': X2,
        'w': np.ones(n)
    })

    base_learners = [("lr", LinearRegression())]
    final_learner = LinearRegression()

    if model_name == 'plr':
        res = plr(df,
                  y_name='y',
                  d_name='D',
                  x_name_list=['X1', 'X2'],
                  weight_name='w',
                  base_learners_l=base_learners,
                  base_learners_m=base_learners,
                  final_learner_l=final_learner,
                  final_learner_m=final_learner,
                  sample_weights_on=True,
                  type_l='reg',
                  type_m='reg',
                  cf_k=3,
                  cv_k=3,
                  random_seed=42,
                  quietly=True)
    elif model_name == 'irm':
        res = irm(df,
                  y_name='y',
                  d_name='D',
                  x_name_list=['X1', 'X2'],
                  weight_name='w',
                  base_learners_g=base_learners,
                  final_learner_g=final_learner,
                  base_learners_m=base_learners,
                  final_learner_m=final_learner,
                  sample_weights_on=True,
                  type_g='reg',
                  type_m='reg',
                  cf_k=3,
                  cv_k=3,
                  random_seed=42,
                  quietly=True)
    else:  # DiDcs
        res = DiDcs(df,
                    y_name='y',
                    d_name='D',
                    t_name='T',
                    x_name_list=['X1', 'X2'],
                    weight_name='w',
                    base_learners_g=base_learners,
                    final_learner_g=final_learner,
                    base_learners_m=base_learners,
                    final_learner_m=final_learner,
                    sample_weights_on=True,
                    type_g='reg',
                    type_m='reg',
                    cf_k=3,
                    cv_k=3,
                    random_seed=42,
                    quietly=True)

    assert isinstance(res, dict)
    norm = normalize_stacking_coefs(res)
    assert 'g' in norm and 'm' in norm
    assert isinstance(norm['g'], dict)
    # expect at least one g nuisance for all three functions
    assert len(norm['g']) >= 1
