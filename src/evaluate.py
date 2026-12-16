import numpy as np, pandas as pd, warnings
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from prep import load, ROOT
from models import ZOO
warnings.filterwarnings('ignore')
d = load(); y = d.RD_pct.values; g = d.study_block.values
GROUP_COLUMN = 'study_block'  # contiguous-powder-size proxy; not a verified paper ID

def metrics(y, p): return dict(R2=r2_score(y, p), RMSE=mean_squared_error(y, p)**.5, MAE=mean_absolute_error(y, p))

def oof(make, feats, splitter, groups=None):
    X = d[feats].values; p = np.full(len(d), np.nan)
    for tr, te in splitter.split(X, y, groups):
        m = make(); m.fit(X[tr], y[tr]); p[te] = m.predict(X[te])
    if np.isnan(p).any():
        raise RuntimeError('Cross-validation did not predict every row.')
    return p

rows, preds = [], {}
for name, (make, feats) in ZOO.items():
    # (a) random 5-fold, repeated 5x  -> what most papers report
    r_rand = [metrics(y, oof(make, feats, KFold(5, shuffle=True, random_state=s))) for s in range(5)]
    rand = {k: float(np.mean([r[k] for r in r_rand])) for k in r_rand[0]}
    rand_sd = float(np.std([r['R2'] for r in r_rand]))
    # (b) leave-one-proxy-block-out; replace this with actual paper IDs when recovered
    p_lo = oof(make, feats, LeaveOneGroupOut(), g); lo = metrics(y, p_lo); preds[name] = p_lo
    rows.append(dict(model=name, n_features=len(feats), R2_random=rand['R2'], R2_random_sd=rand_sd, RMSE_random=rand['RMSE'],
                     MAE_random=rand['MAE'], R2_unseen_study=lo['R2'], RMSE_unseen_study=lo['RMSE'], MAE_unseen_study=lo['MAE']))
    print(f"{name:30s} random R2={rand['R2']:.3f} RMSE={rand['RMSE']:.3f} | unseen-block R2={lo['R2']:.3f} RMSE={lo['RMSE']:.3f}", flush=True)
res = pd.DataFrame(rows); res.to_csv(ROOT/'results'/'model_comparison.csv', index=False)
oof_frame = pd.DataFrame(preds).assign(y=y, **{GROUP_COLUMN: g})
oof_frame.to_csv(ROOT/'results'/'oof_predictions_unseen_block.csv', index=False)
# Keep the previous filename for older project scripts and reports.
oof_frame.to_csv(ROOT/'results'/'oof_predictions_unseen_study.csv', index=False)

# Preserve row-level errors and summarize them by held-out proxy block. These
# diagnostics expose block-specific bias that a single pooled score can hide.
long = oof_frame.melt(id_vars=['y', GROUP_COLUMN], var_name='model', value_name='prediction')
long['residual'] = long.y - long.prediction  # positive means RD was under-predicted
long['absolute_error'] = long.residual.abs()
long.to_csv(ROOT/'results'/'residuals_unseen_block.csv', index=False)
summary = (long.groupby(['model', GROUP_COLUMN], as_index=False)
           .agg(n=('residual', 'size'), mean_error=('residual', 'mean'),
                MAE=('absolute_error', 'mean'),
                RMSE=('residual', lambda x: float(np.sqrt(np.mean(np.square(x))))),
                max_absolute_error=('absolute_error', 'max')))
summary.to_csv(ROOT/'results'/'residual_summary_by_block.csv', index=False)
print(f'Validation groups: {d[GROUP_COLUMN].nunique()} contiguous powder-size blocks (proxy IDs, not verified studies).')
print('naive mean predictor RMSE:', y.std())
