"""Screening view: can the models flag RD >= 98% on a held-out proxy block?
The current contiguous powder-size groups are not verified publication IDs."""
import numpy as np, pandas as pd, warnings, json
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from xgboost import XGBClassifier
from prep import load, PHYS, RAW, ROOT
from models import gp
warnings.filterwarnings('ignore')
d = load(); y = d.RD_pct.values; g = d.study_block.values; z = (y >= 98).astype(int)
print('share dense (>=98%):', z.mean().round(3), ' n_dense', z.sum(), 'n_porous', (1-z).sum())
mk = {'E-only (logistic on log E)': (lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2), LogisticRegression(C=1.0, max_iter=2000)), ['E_vol'], True),
      'Random Forest (+physics)': (lambda: RandomForestClassifier(300, min_samples_leaf=2, random_state=0), PHYS, False),
      'XGBoost (+physics)': (lambda: XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=.9, random_state=0, n_jobs=1), PHYS, False)}
rows = []
for name, (m, feats, uselog) in mk.items():
    X = d[feats].values.astype(float); X = np.log10(X) if uselog else X
    p_lo = np.zeros(len(d)); p_rn = np.zeros(len(d))
    for tr, te in LeaveOneGroupOut().split(X, z, g):
        if len(set(z[tr])) < 2: p_lo[te] = z[tr].mean(); continue
        mm = m(); mm.fit(X[tr], z[tr]); p_lo[te] = mm.predict_proba(X[te])[:, 1]
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, z):
        mm = m(); mm.fit(X[tr], z[tr]); p_rn[te] = mm.predict_proba(X[te])[:, 1]
    rows.append(dict(model=name, AUC_random=roc_auc_score(z, p_rn), AUC_unseen_study=roc_auc_score(z, p_lo),
                     bal_acc_random=balanced_accuracy_score(z, p_rn > .5), bal_acc_unseen=balanced_accuracy_score(z, p_lo > .5)))
r = pd.DataFrame(rows); print(r.round(3).to_string()); r.to_csv(ROOT/'results'/'screening_classification.csv', index=False)

# GP calibration under held-out proxy-block validation
X = d[PHYS].values; mu = np.zeros(len(d)); sd = np.zeros(len(d))
for tr, te in LeaveOneGroupOut().split(X, y, g):
    m = gp(len(PHYS)); m.fit(X[tr], y[tr])
    gpr = m.regressor_.steps[-1][1]; Xs = m.regressor_.steps[0][1].transform(X[te])
    mm, ss = gpr.predict(Xs, return_std=True); mu[te] = m.transformer_.inverse_transform(mm.reshape(-1, 1)).ravel(); sd[te] = ss * m.transformer_.scale_[0]
cov = {k: float(np.mean(np.abs(y - mu) <= k * sd)) for k in (1.0, 1.96)}
err = np.abs(y - mu); rho = pd.Series(err).corr(pd.Series(sd), method='spearman')
print('GP held-out proxy blocks: coverage within 1 std =', round(cov[1.0], 3), '(ideal 0.683);  within 1.96 std =', round(cov[1.96], 3), '(ideal 0.95);  Spearman(abs error, std)=', round(rho, 3))
# does high predicted uncertainty flag bad predictions?
q = pd.qcut(pd.Series(sd), 3, labels=['low std', 'mid std', 'high std']); print(pd.DataFrame({'abs_err': err, 'tercile': q}).groupby('tercile').abs_err.agg(['mean', 'count']).round(3))
json.dump(dict(cov_1sigma=cov[1.0], cov_196sigma=cov[1.96], spearman_err_sigma=float(rho)), open(ROOT/'results'/'gp_calibration.json', 'w'))
