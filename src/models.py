import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, FunctionTransformer
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
from sklearn.compose import TransformedTargetRegressor
from xgboost import XGBRegressor
from prep import RAW, PHYS

def baseline_E():
    """The thing we must beat: RD as a smooth (quadratic) function of log10(volumetric energy density) only."""
    return make_pipeline(FunctionTransformer(lambda x: np.log10(np.asarray(x, float))),
                         PolynomialFeatures(2), Ridge(alpha=1e-6))

def rf():  return RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=-1)
def xgb(): return XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.9,
                               colsample_bytree=0.9, reg_lambda=2.0, random_state=0, n_jobs=1)
def gp(n_features):
    k = C(1.0) * Matern(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e3), nu=2.5) \
        + WhiteKernel(0.1, (1e-4, 1.0))
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=4, random_state=0)),
        transformer=StandardScaler())

# name -> (estimator factory, feature list)
ZOO = {
    'E-only baseline':        (baseline_E, ['E_vol']),
    'Random Forest (raw)':    (rf,  RAW),
    'Random Forest (+physics)': (rf, PHYS),
    'XGBoost (raw)':          (xgb, RAW),
    'XGBoost (+physics)':     (xgb, PHYS),
    'Gaussian Process (+physics)': (lambda: gp(len(PHYS)), PHYS),
}
