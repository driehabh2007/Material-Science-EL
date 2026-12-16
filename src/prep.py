"""Load the raw 316L SLM dataset, name the columns, add physics features and a study-proxy group id."""
import numpy as np, pandas as pd, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
COLS = ['P_W', 'v_mm_s', 't_mm', 'h_mm', 'powder_um', 'RD_pct']

def load():
    d = pd.read_table(ROOT/'data'/'raw_DAT.txt', header=None).dropna(axis=1, how='all')
    d.columns = COLS
    # study proxy: the file lists rows study-by-study, so a change in powder size marks a new block
    d['study_block'] = (d.powder_um != d.powder_um.shift()).cumsum()
    d['porosity_pct'] = 100 - d.RD_pct
    return add_features(d)

def add_features(d):
    d = d.copy()
    d['E_vol'] = d.P_W / (d.v_mm_s * d.h_mm * d.t_mm)          # J/mm^3  (volumetric energy density)
    d['E_lin'] = d.P_W / d.v_mm_s                               # J/mm    (linear energy density)
    d['P_sqrt_v'] = d.P_W / np.sqrt(d.v_mm_s)                   # ∝ normalised enthalpy at fixed material & spot size
    d['hatch_over_t'] = d.h_mm / d.t_mm
    return d

RAW = ['P_W', 'v_mm_s', 't_mm', 'h_mm', 'powder_um']
PHYS = RAW + ['E_vol', 'E_lin', 'P_sqrt_v']
if __name__ == '__main__':
    d = load(); d.to_csv(ROOT/'data'/'lpbf_316L_clean.csv', index=False); print(d.describe().T.round(3))
