"""Train final models on all data, save them, make every figure used in report/poster/deck/app."""
import numpy as np, pandas as pd, joblib, json, warnings, itertools
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import shap
from xgboost import XGBRegressor, XGBClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from prep import load, add_features, PHYS, RAW, ROOT
from models import xgb
warnings.filterwarnings('ignore')
FIG = ROOT/'results'/'figures'; FIG.mkdir(exist_ok=True, parents=True); (ROOT/'models').mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
NAVY, TEAL, ORANGE, GREY, RED = '#1F3A5F', '#1B998B', '#E07A1F', '#8A94A6', '#C0392B'
d = load(); y = d.RD_pct.values

# ---------- final models (trained on all rows, via train_final.py) ----------
from train_final import train_final, save, GEOM
M = train_final(d); save(M); reg, clfs, scaler, NOV = M['reg'], M['clfs'], M['scaler'], M['novelty_threshold']
def p_dense(df):
    df = add_features(df); return np.mean([c.predict_proba(df[PHYS])[:, 1] for c in clfs], axis=0)
nn = NearestNeighbors(n_neighbors=1).fit(scaler.transform(d[GEOM]))
def novelty(df): return nn.kneighbors(scaler.transform(df[GEOM]))[0].ravel()
print('novelty thr', NOV)

# ---------- Fig 1: RD vs E coloured by study, + same-E pairs from REAL data ----------
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
sc = ax[0].scatter(d.E_vol, d.RD_pct, c=d.study_block, cmap='tab20', s=34, edgecolor='k', lw=.3)
ax[0].set_xscale('log'); ax[0].set_xlabel('Volumetric energy density E = P/(v·h·t)  [J/mm³]'); ax[0].set_ylabel('Relative density [%]')
ax[0].set_title('Real data: the same E gives very different density', loc='left', fontsize=11, color=NAVY)
ax[0].axhline(98, color=GREY, ls='--', lw=1); ax[0].text(1200, 97.55, '98 % threshold', fontsize=8, color=GREY, ha='right')
ax[0].text(0.98, 0.04, 'colour = powder-size block proxy', transform=ax[0].transAxes, ha='right', fontsize=8, color=GREY)
# pairs with E within 3 % and RD differing >= 3 points
pairs = []
for i, j in itertools.combinations(range(len(d)), 2):
    a, b = d.iloc[i], d.iloc[j]
    if abs(a.E_vol - b.E_vol) / a.E_vol < 0.03 and abs(a.RD_pct - b.RD_pct) >= 3 and a.study_block != b.study_block:
        pairs.append((i, j, abs(a.RD_pct - b.RD_pct)))
pairs.sort(key=lambda t: -t[2]); print('same-E pairs (different proxy block, delta RD >= 3):', len(pairs)); pairs_df = []
for i, j, dd in pairs[:6]:
    a, b = d.iloc[i], d.iloc[j]
    pairs_df.append(dict(E1=a.E_vol, P1=a.P_W, v1=a.v_mm_s, h1=a.h_mm, t1=a.t_mm, RD1=a.RD_pct, E2=b.E_vol, P2=b.P_W, v2=b.v_mm_s, h2=b.h_mm, t2=b.t_mm, RD2=b.RD_pct))
pd.DataFrame(pairs_df).to_csv(ROOT/'results'/'same_energy_density_pairs.csv', index=False)
# E bins view
bins = pd.cut(d.E_vol, [0, 60, 80, 100, 130, 200, 2000]); s = d.groupby(bins, observed=True).RD_pct.agg(['min', 'median', 'max', 'count'])
ax[1].vlines(range(len(s)), s['min'], s['max'], color=TEAL, lw=7, alpha=.35); ax[1].plot(range(len(s)), s['median'], 'o', color=NAVY)
ax[1].set_xticks(range(len(s))); ax[1].set_xticklabels([f'{int(i.left)}–{int(i.right)}\n(n={n})' for i, n in zip(s.index, s['count'])], fontsize=8)
ax[1].set_xlabel('Energy-density bin [J/mm³]'); ax[1].set_ylabel('Relative density [%]'); ax[1].set_title('Spread within each E-bin (bar = min–max, dot = median)', loc='left', fontsize=11, color=NAVY)
fig.savefig(FIG/'fig1_energy_density_fails.png'); plt.close(fig); s.to_csv(ROOT/'results'/'E_bins.csv')

# ---------- Fig 2 + 3: model comparison ----------
r = pd.read_csv(ROOT/'results'/'model_comparison.csv'); c = pd.read_csv(ROOT/'results'/'screening_classification.csv')
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={'width_ratios': [1.5, 1]})
w = .38; x = np.arange(len(r)); lab = [m.replace(' (', '\n(') for m in r.model]
ax[0].bar(x - w/2, r.R2_random, w, color=TEAL, label='Random 5-fold CV (5 repeats)'); ax[0].bar(x + w/2, r.R2_unseen_study, w, color=ORANGE, label='Leave-one-proxy-block-out')
ax[0].axhline(0, color='k', lw=.8); ax[0].set_xticks(x); ax[0].set_xticklabels([l.replace(' (', '\n(').replace('Gaussian Process', 'Gaussian\nProcess') for l in lab], fontsize=7.5); ax[0].set_ylabel('R²  (relative density)'); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title('Regression: exact relative density', loc='left', fontsize=11, color=NAVY)
x2 = np.arange(len(c)); ax[1].bar(x2 - w/2, c.AUC_random, w, color=TEAL); ax[1].bar(x2 + w/2, c.AUC_unseen_study, w, color=ORANGE); ax[1].axhline(.5, color=RED, ls='--', lw=1); ax[1].text(2.35, .51, 'chance', color=RED, fontsize=8, ha='right')
ax[1].set_xticks(x2); ax[1].set_xticklabels([m.replace(' (', '\n(') for m in c.model], fontsize=8); ax[1].set_ylabel('AUC  (RD ≥ 98 % vs < 98 %)'); ax[1].set_ylim(0, 1)
ax[1].set_title('Screening: dense or porous?', loc='left', fontsize=11, color=NAVY)
fig.savefig(FIG/'fig2_model_comparison.png'); plt.close(fig)

# ---------- Fig 4: predicted vs measured, held-out proxy block ----------
oof_path = ROOT/'results'/'oof_predictions_unseen_block.csv'
if not oof_path.exists():  # backward compatibility with earlier project outputs
    oof_path = ROOT/'results'/'oof_predictions_unseen_study.csv'
o = pd.read_csv(oof_path)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
for a, nm, col in [(ax[0], 'E-only baseline', GREY), (ax[1], 'XGBoost (+physics)', NAVY)]:
    a.scatter(o.y, o[nm], s=26, color=col, alpha=.8, edgecolor='w', lw=.4); lo, hi = 90, 100.5; a.plot([lo, hi], [lo, hi], 'k--', lw=1); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    from sklearn.metrics import r2_score; a.set_title(f'{nm}\nheld-out proxy-block R² = {r2_score(o.y, o[nm]):.2f}', loc='left', fontsize=10.5, color=NAVY); a.set_xlabel('Measured relative density [%]')
ax[0].set_ylabel('Predicted [%]'); fig.suptitle('Predicted vs measured; each point was held out by proxy block', fontsize=10, y=1.02, color=NAVY)
fig.savefig(FIG/'fig4_pred_vs_measured_unseen.png'); plt.close(fig)

# ---------- Fig 5: SHAP ----------
ex = shap.TreeExplainer(reg); sv = ex.shap_values(d[PHYS]); imp = pd.Series(np.abs(sv).mean(0), PHYS).sort_values()
imp.to_csv(ROOT/'results'/'shap_importance.csv'); fig, ax = plt.subplots(figsize=(6.2, 3.8)); ax.barh(imp.index, imp.values, color=TEAL); ax.set_xlabel('mean |SHAP|  (percentage points of relative density)')
ax.set_title('What drives predicted density (XGBoost +physics)', loc='left', fontsize=11, color=NAVY); fig.savefig(FIG/'fig5_shap_importance.png'); plt.close(fig)
fig = plt.figure(figsize=(7, 4.2)); shap.summary_plot(sv, d[PHYS], show=False, plot_size=None); plt.title('SHAP beeswarm', loc='left', fontsize=11, color=NAVY); plt.savefig(FIG/'fig5b_shap_beeswarm.png'); plt.close('all')

# ---------- Fig 6: process maps ----------
def pmap(t, h, powder, ax=None, tol_t=.011, tol_h=.021, save=None):
    P = np.linspace(60, 320, 90); V = np.linspace(100, 2000, 110); VV, PP = np.meshgrid(V, P)   # x = v, y = P
    g = pd.DataFrame(dict(P_W=PP.ravel(), v_mm_s=VV.ravel(), t_mm=t, h_mm=h, powder_um=powder))
    pr = p_dense(g).reshape(PP.shape); nv = novelty(g).reshape(PP.shape); pr_m = np.ma.masked_where(nv > NOV, pr)
    own = ax is None
    if own: fig, ax = plt.subplots(figsize=(6.8, 4.8))
    im = ax.contourf(VV, PP, pr_m, levels=np.linspace(0, 1, 11), cmap='RdYlGn', vmin=0, vmax=1)
    ax.contourf(VV, PP, np.ma.masked_where(nv <= NOV, nv), levels=[0, 1e9], colors=['#d9d9d9'], alpha=.9); ax.contourf(VV, PP, np.ma.masked_where(nv <= NOV, nv), levels=[0, 1e9], colors='none', hatches=['///'])
    E = PP / (VV * h * t); cs = ax.contour(VV, PP, E, levels=[40, 60, 100, 150, 250], colors='k', linewidths=.8, linestyles=':'); ax.clabel(cs, fmt='%d J/mm³', fontsize=7)
    m = (abs(d.t_mm - t) <= tol_t) & (abs(d.h_mm - h) <= tol_h)
    ax.scatter(d.v_mm_s[m], d.P_W[m], c=np.where(d.RD_pct[m] >= 98, '#145a32', '#7b241c'), s=26, edgecolor='w', lw=.6, marker='o', zorder=5)
    ax.set_xlabel('Scan speed v [mm/s]'); ax.set_ylabel('Laser power P [W]'); ax.set_title(f'P(dense ≥ 98 %)   t = {t} mm, h = {h} mm, powder = {powder} µm', loc='left', fontsize=10, color=NAVY)
    if own: fig.colorbar(im, ax=ax, label='probability of RD ≥ 98 %'); fig.savefig(save); plt.close(fig)
    return pr
pmap(.03, .10, 35, save=FIG/'fig6_process_map_t030_h100.png'); pmap(.05, .11, 40.8, save=FIG/'fig6b_process_map_t050_h110.png'); pmap(.02, .08, 35.5, save=FIG/'fig6c_process_map_t020_h080.png')

# ---------- Fig 7: porosity -> strength knockdown (textbook-form relation, ILLUSTRATIVE b band as in Phase I) ----------
fig, ax = plt.subplots(figsize=(6, 4.2)); phi = np.linspace(0, .06, 100)
ax.fill_between(phi*100, np.exp(-6*phi), np.exp(-2*phi), color=TEAL, alpha=.18, label='b = 2 to 6'); ax.plot(phi*100, np.exp(-4*phi), color=NAVY, lw=2.2, label='b = 4 (central)')
for rd, c_ in [(99.5, '#145a32'), (98, ORANGE), (95, RED)]: ax.axvline(100-rd, color=c_, lw=.8); ax.text(100-rd+.05, .62, f'RD {rd}%', rotation=90, fontsize=8, color=c_)
ax.set_ylim(.6, 1.01); ax.set_xlabel('Porosity [vol %]'); ax.set_ylabel('Retained strength  σ/σ₀'); ax.set_title('Illustrative knock-down  σ/σ₀ = exp(−b·φ)', loc='left', fontsize=11, color=NAVY); ax.legend(frameon=False, fontsize=9, loc='upper right')
fig.savefig(FIG/'fig7_strength_knockdown_illustrative.png'); plt.close(fig)
print('done'); print(imp.sort_values(ascending=False).round(3))
