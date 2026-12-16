"""Train the final models used by the dashboard.  Kept separate so the app can retrain in seconds
if the saved model file was written by a different xgboost/scikit-learn version."""
import numpy as np, json, joblib, pathlib, hashlib
from xgboost import XGBRegressor, XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from prep import PHYS, ROOT

GEOM = ['P_W', 'v_mm_s', 't_mm', 'h_mm']

def dataset_metadata(d):
    """Identify the exact source dataset and target used to train a saved model."""
    digest = hashlib.sha256((ROOT/'data'/'raw_DAT.txt').read_bytes()).hexdigest()
    return dict(dataset_sha256=digest, n_rows=int(len(d)), target='RD_pct', features=list(PHYS))

def train_final(d):
    y = d.RD_pct.values
    reg = XGBRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.9, colsample_bytree=0.9, reg_lambda=2.0, random_state=0).fit(d[PHYS], y)
    clfs = [XGBClassifier(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=.9, random_state=s).fit(d[PHYS], (y >= 98).astype(int)) for s in range(10)]
    scaler = StandardScaler().fit(d[GEOM])
    loo = NearestNeighbors(n_neighbors=2).fit(scaler.transform(d[GEOM])).kneighbors(scaler.transform(d[GEOM]))[0][:, 1]
    return dict(reg=reg, clfs=clfs, scaler=scaler, features=PHYS,
                metadata=dataset_metadata(d), novelty_threshold=float(np.percentile(loo, 95)))

def save(M):
    (ROOT/'models').mkdir(exist_ok=True)
    joblib.dump({k: v for k, v in M.items() if k != 'novelty_threshold'}, ROOT/'models'/'lpbf316L_models.joblib')
    with open(ROOT/'models'/'novelty.json', 'w', encoding='utf-8') as f:
        json.dump(dict(novelty_threshold=M['novelty_threshold']), f, indent=2)

def load_or_train(d):
    """Load saved models; if the file is missing or unreadable (version mismatch), retrain from the CSV and re-save."""
    expected_metadata = dataset_metadata(d)
    try:
        M = joblib.load(ROOT/'models'/'lpbf316L_models.joblib')
        if M.get('metadata') != expected_metadata:
            raise ValueError('Saved model metadata does not match the current dataset.')
        with open(ROOT/'models'/'novelty.json', encoding='utf-8') as f:
            M['novelty_threshold'] = json.load(f)['novelty_threshold']
        return M, 'loaded'
    except Exception:
        M = train_final(d)
        save(M)
        return M, 'retrained'
