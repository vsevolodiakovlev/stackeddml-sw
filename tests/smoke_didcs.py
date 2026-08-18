import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from stackeddml_sw.models import DiDcs
from stackeddml_sw.utils import normalize_stacking_coefs

np.random.seed(0)

n = 400
X1 = np.random.normal(size=n)
X2 = np.random.normal(size=n)
D = np.random.binomial(1, 0.5, size=n)
T = np.random.binomial(1, 0.5, size=n)

# True effect on D*T interaction
beta = 2.0

y = 1.0 + 0.5 * X1 - 0.3 * X2 + beta * (D * T) + np.random.normal(scale=1.0, size=n)

df = pd.DataFrame({
    'y': y,
    'D': D,
    'T': T,
    'X1': X1,
    'X2': X2,
    'w': np.ones(n)
})

base_learners_g = [("lr", LinearRegression())]
final_learner_g = LinearRegression()
base_learners_m = [("lr", LinearRegression())]
final_learner_m = LinearRegression()

print("Running DiDcs smoke test...")
res = DiDcs(df,
            y_name='y',
            d_name='D',
            t_name='T',
            x_name_list=['X1', 'X2'],
            weight_name='w',
            base_learners_g=base_learners_g,
            final_learner_g=final_learner_g,
            base_learners_m=base_learners_m,
            final_learner_m=final_learner_m,
            sample_weights_on=True,
            type_g='reg',
            type_m='reg',
            cf_k=3,
            cv_k=3,
            random_seed=42,
            quietly=False)

print('Result keys:', list(res.keys()))
print('DML object:', res.get('DoubleMLIRM') or res.get('DoubleMLDIDCS') or res.get('DoubleMLPLR'))
norm = normalize_stacking_coefs(res)
print('Normalized g keys:', list(norm['g'].keys()))
for k, v in norm['g'].items():
    print(k + ':', v)
print('Normalized m:', norm['m'])
