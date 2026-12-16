import numpy as np, pandas as pd, warnings
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor
from prep import load, PHYS, RAW, ROOT
from models import xgb, rf, baseline_E
warnings.filterwarnings('ignore')
d0 = load()
def run(d, make, feats, label):
    y = d.RD_pct.values; X = d[feats].values; g = d.study_block.values
    rr=[]
    for s in range(5):
        p=np.zeros(len(d))
        for tr,te in KFold(5,shuffle=True,random_state=s).split(X): m=make(); m.fit(X[tr],y[tr]); p[te]=m.predict(X[te])
        rr.append(r2_score(y,p))
    p=np.zeros(len(d))
    for tr,te in LeaveOneGroupOut().split(X,y,g): m=make(); m.fit(X[tr],y[tr]); p[te]=m.predict(X[te])
    return dict(case=label, n=len(d), R2_random=np.mean(rr), R2_unseen=r2_score(y,p), RMSE_unseen=mean_squared_error(y,p)**.5)
gbr=lambda: GradientBoostingRegressor(n_estimators=300,learning_rate=0.03,max_depth=3,subsample=0.9,random_state=0)
out=[]
for tag,d in [('all 112 rows',d0),('drop 9 thick-layer/slow-scan rows (t>0.1 mm)',d0[d0.t_mm<=0.1].reset_index(drop=True)),
              ('drop E>400 J/mm3 rows',d0[d0.E_vol<=400].reset_index(drop=True))]:
    for nm,mk,ft in [('E-only baseline',baseline_E,['E_vol']),('XGB +physics',xgb,PHYS),('RF +physics',rf,PHYS),('GBR +physics',gbr,PHYS)]:
        out.append(run(d,mk,ft,f'{tag} | {nm}'))
r=pd.DataFrame(out); print(r.round(3).to_string()); r.to_csv(ROOT/'results'/'sensitivity_outlier_rows.csv',index=False)
print(d0[d0.t_mm>0.1][['P_W','v_mm_s','t_mm','h_mm','powder_um','RD_pct','E_vol','study_block']])
