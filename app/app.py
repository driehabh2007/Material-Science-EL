"""LPBF 316L porosity screening dashboard (Phase II interface).  Run:  streamlit run app/app.py"""
import sys, json, pathlib, joblib, numpy as np, pandas as pd
import streamlit as st, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/'src'))
from prep import load, add_features, PHYS
from train_final import load_or_train, GEOM
from upload_validation import UploadValidationError, validate_measured_frame
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title='LPBF porosity screening', layout='wide', initial_sidebar_state='expanded')
LIGHT_TOKENS = {'ink':'#172b4d','muted':'#53657d','line':'#dce5ef','surface':'#ffffff','canvas':'#f3f6fa','sidebar':'#eef3f8','teal':'#147d78','field':'#ffffff','shadow':'rgba(23,43,77,.07)'}
DARK_TOKENS = {'ink':'#e7eef8','muted':'#aab8ca','line':'#2b3a4f','surface':'#142033','canvas':'#0b1320','sidebar':'#101b2b','teal':'#64c8b8','field':'#162338','shadow':'rgba(0,0,0,.18)'}

with st.sidebar:
    st.header('Appearance')
    appearance = st.selectbox('Color theme', ['System default', 'Light', 'Dark'], index=0, key='appearance_mode', help='Changes dashboard colors only. System default follows your device or browser appearance.')
    st.caption('Appearance preference only · model and data are unchanged')
    st.divider()

def token_css(tokens):
    scheme = 'dark' if tokens is DARK_TOKENS else 'light'
    return ':root {' + ';'.join(f'--lpbf-{key}:{value}' for key, value in tokens.items()) + f';color-scheme:{scheme};}}'

if appearance == 'Dark':
    theme_css = token_css(DARK_TOKENS)
elif appearance == 'Light':
    theme_css = token_css(LIGHT_TOKENS)
else:
    theme_css = token_css(LIGHT_TOKENS) + '@media (prefers-color-scheme: dark){' + token_css(DARK_TOKENS) + '}'

st.markdown(f'''
<style>
{theme_css}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {{ background: var(--lpbf-canvas); color: var(--lpbf-ink); }}
[data-testid="stHeader"] {{ background: var(--lpbf-canvas); }}
.block-container {{ max-width: 1320px; padding: 1.6rem 2rem 3.5rem; }}
h1, h2, h3 {{ color: var(--lpbf-ink); letter-spacing: -0.025em; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stCaptionContainer"], label {{ color: var(--lpbf-muted) !important; opacity: 1 !important; }}
[data-testid="stMetric"] {{ min-height: 116px; background: var(--lpbf-surface); border: 1px solid var(--lpbf-line); border-radius: 13px; padding: 1rem 1.1rem; box-shadow: 0 4px 16px var(--lpbf-shadow); }}
[data-testid="stMetricLabel"] {{ color: var(--lpbf-muted); font-size: 0.82rem; font-weight: 600; }}
[data-testid="stMetricValue"] {{ color: var(--lpbf-ink); font-size: 1.8rem; font-weight: 700; }}
[data-testid="stSidebar"] {{ background: var(--lpbf-sidebar); border-right: 1px solid var(--lpbf-line); }}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: var(--lpbf-ink) !important; font-size: 1rem; letter-spacing: 0; opacity: 1; }}
[data-baseweb="tab-list"] {{ gap: 0.2rem; border-bottom: 1px solid var(--lpbf-line); background: transparent; }}
[data-baseweb="tab"] {{ color: var(--lpbf-muted); border-radius: 8px 8px 0 0; font-weight: 600; padding: 0.65rem 0.9rem; }}
[data-baseweb="tab"][aria-selected="true"] {{ color: var(--lpbf-teal); border-bottom-color: var(--lpbf-teal); }}
[data-testid="stExpander"] {{ background: var(--lpbf-surface); border: 1px solid var(--lpbf-line); border-radius: 12px; }}
[data-testid="stAlert"] {{ border-radius: 12px; }}
[data-testid="stDownloadButton"] button, [data-testid="stFileUploader"] button, [data-testid="stButton"] button {{ background: var(--lpbf-surface) !important; border: 1px solid var(--lpbf-line) !important; color: var(--lpbf-ink) !important; }}
[data-testid="stDownloadButton"] button:hover, [data-testid="stFileUploader"] button:hover, [data-testid="stButton"] button:hover {{ border-color: var(--lpbf-teal) !important; color: var(--lpbf-ink) !important; }}
[data-testid="stFileUploader"] section {{ background: var(--lpbf-surface) !important; border-color: var(--lpbf-line) !important; color: var(--lpbf-ink) !important; }}
[data-baseweb="select"], [data-baseweb="select"] > div, [data-baseweb="select"] > div:first-child, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div {{ background: var(--lpbf-field) !important; border-color: var(--lpbf-line) !important; color: var(--lpbf-ink) !important; }}
[data-testid="stSelectbox"] [role="combobox"] {{ background: var(--lpbf-field) !important; border: 1px solid var(--lpbf-line) !important; color: var(--lpbf-ink) !important; }}
[data-baseweb="select"] *, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {{ color: var(--lpbf-ink) !important; }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.25; }}
[data-testid="stDataFrame"], [data-testid="stTable"] {{ background: var(--lpbf-surface); border-radius: 10px; }}
[data-testid="stImage"] {{ background: var(--lpbf-surface); border: 1px solid var(--lpbf-line); border-radius: 12px; padding: .5rem; }}
.lpbf-kpi-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .85rem; margin: .85rem 0 1rem; }}
.lpbf-kpi {{ min-height: 112px; box-sizing: border-box; background: var(--lpbf-surface); border: 1px solid var(--lpbf-line); border-radius: 13px; padding: 1rem 1.1rem; box-shadow: 0 4px 16px var(--lpbf-shadow); }}
.lpbf-kpi-label {{ color: var(--lpbf-muted); font-size: .78rem; font-weight: 600; line-height: 1.3; min-height: 2.1em; }}
.lpbf-kpi-value {{ color: var(--lpbf-ink); font-size: clamp(1.45rem, 2vw, 1.8rem); font-weight: 700; line-height: 1.25; margin-top: .25rem; white-space: nowrap; }}
.lpbf-kpi-unit {{ font-size: .72em; font-weight: 600; color: var(--lpbf-muted); margin-left: .25rem; }}
.lpbf-hero {{ background: linear-gradient(112deg, #102a43 0%, #155e68 100%); color: white; padding: 1.65rem 1.9rem; border-radius: 16px; margin: 0 0 0.8rem 0; box-shadow: 0 10px 26px rgba(16, 42, 67, 0.14); }}
.lpbf-hero-top {{ display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin-bottom: 0.5rem; }}
.lpbf-hero .eyebrow {{ color: #a8d9d5; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.13em; text-transform: uppercase; }}
.lpbf-hero .hero-badge {{ color: #e8f6f5; border: 1px solid rgba(232,246,245,.38); border-radius: 99px; padding: .25rem .65rem; font-size: .73rem; white-space: nowrap; }}
.lpbf-hero h1 {{ color: white; font-size: clamp(1.75rem, 3vw, 2.35rem); margin: 0; }}
.lpbf-hero p {{ color: #e3edf3; margin: 0.4rem 0 0 0; max-width: 850px; line-height: 1.5; }}
.lpbf-status {{ display: flex; align-items: center; gap: .55rem; color: var(--lpbf-muted); font-size: .82rem; margin: .5rem 0 1rem; }}
.lpbf-dot {{ display: inline-block; width: .55rem; height: .55rem; border-radius: 50%; background: #16866f; }}
.lpbf-dot.outside {{ background: #c77a16; }}
@media (max-width: 1100px) {{
  .block-container {{ padding: 1rem 1rem 2rem; }}
  .lpbf-hero {{ padding: 1.2rem; }}
  .lpbf-kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
@media (max-width: 500px) {{ .lpbf-kpi-grid {{ grid-template-columns: minmax(0, 1fr); }} }}
</style>
''', unsafe_allow_html=True)
@st.cache_resource
def boot():
    d = load(); M, how = load_or_train(d)   # retrains in seconds if the saved file came from another library version
    nn = NearestNeighbors(n_neighbors=1).fit(M['scaler'].transform(d[GEOM])); return M, d, M['novelty_threshold'], nn, how
M, d, NOV, nn, how = boot()

def load_validation_context():
    results = ROOT/'results'
    comparison = residual_by_block = tuned_comparison = None
    error_envelope = None
    oof = None
    try:
        comparison = pd.read_csv(results/'model_comparison.csv')
    except (OSError, pd.errors.ParserError):
        pass
    try:
        oof_path = results/'oof_predictions_unseen_block.csv'
        if not oof_path.exists():  # backward compatibility with archived outputs
            oof_path = results/'oof_predictions_unseen_study.csv'
        oof = pd.read_csv(oof_path)
        model_col = 'XGBoost (+physics)'
        if model_col in oof and 'study_block' in oof:
            abs_error = (oof.y - oof[model_col]).abs()
            # Group maxima reduce the influence of large blocks. This remains
            # an empirical diagnostic, not a calibrated prediction interval.
            block_max = abs_error.groupby(oof.study_block).max().to_numpy()
            if len(block_max):
                error_envelope = float(np.quantile(block_max, 0.90))
    except (OSError, pd.errors.ParserError, KeyError, ValueError):
        pass
    try:
        residual_by_block = pd.read_csv(results/'residual_summary_by_block.csv')
    except (OSError, pd.errors.ParserError):
        pass
    if residual_by_block is None and oof is not None and {'y', 'study_block'}.issubset(oof.columns):
        long = oof.melt(id_vars=['y', 'study_block'], var_name='model', value_name='prediction')
        long['residual'] = long.y - long.prediction
        long['absolute_error'] = long.residual.abs()
        residual_by_block = (long.groupby(['model', 'study_block'], as_index=False)
            .agg(n=('residual', 'size'), mean_error=('residual', 'mean'),
                 MAE=('absolute_error', 'mean'),
                 RMSE=('residual', lambda x: float(np.sqrt(np.mean(np.square(x))))),
                 max_absolute_error=('absolute_error', 'max')))
    try:
        tuned_comparison = pd.read_csv(results/'tuned_model_comparison.csv')
    except (OSError, pd.errors.ParserError):
        pass
    return comparison, oof, residual_by_block, error_envelope, tuned_comparison

comparison, oof, residual_by_block, error_envelope, tuned_comparison = load_validation_context()

def predict(df):
    df = add_features(df); p = np.mean([c.predict_proba(df[PHYS])[:, 1] for c in M['clfs']], axis=0)
    rd = M['reg'].predict(df[PHYS]); nov = nn.kneighbors(M['scaler'].transform(df[GEOM]))[0].ravel(); return p, rd, nov

st.markdown('''<div class="lpbf-hero"><div class="lpbf-hero-top"><div class="eyebrow">LPBF · 316L Stainless Steel</div><span class="hero-badge">Research screening tool</span></div><h1>Process quality screening</h1><p>Explore how laser powder-bed fusion settings relate to predicted relative density and derived porosity. Review validation evidence and compare the model with measured samples.</p></div>''', unsafe_allow_html=True)
st.caption('Model target: relative density (RD); derived porosity = 100 − RD. Research screening only; not a process qualification tool.')
if how == 'retrained': st.info('Models were re-trained on this computer at start-up (the saved file came from a different library version).')
with st.sidebar:
    st.header('Process parameters')
    P = st.slider('Laser power P [W]', 50, 350, 150, 5); v = st.slider('Scan speed v [mm/s]', 100, 2000, 700, 10)
    t = st.slider('Layer thickness t [mm]', 0.02, 0.10, 0.03, 0.01); h = st.slider('Hatch spacing h [mm]', 0.04, 0.15, 0.10, 0.01)
    pw = st.slider('Powder size [µm]', 30.0, 48.0, 35.0, 0.5)
    st.header('Strength knock-down (illustrative)'); n_lo, n_hi = st.slider('Assumed exponent b range', 1.0, 10.0, (2.0, 6.0), 0.5)
    st.divider()
    with st.expander('Model and data provenance'):
        st.write(f"Training rows: {M['metadata']['n_rows']}")
        st.write(f"Target: {M['metadata']['target']}")
        st.caption('Source dataset: data/raw_DAT.txt · 316L literature records')
        st.caption(f"Dataset SHA-256: {M['metadata']['dataset_sha256'][:16]}…")
one = pd.DataFrame([dict(P_W=P, v_mm_s=v, t_mm=t, h_mm=h, powder_um=pw)]); p, rd, nov = predict(one); E = P / (v * h * t); rd = float(np.clip(rd[0], 85, 100))
st.markdown(f'''<div class="lpbf-kpi-grid" aria-label="Current model summary">
<div class="lpbf-kpi" role="group" aria-label="Energy density {E:.0f} joules per cubic millimetre"><div class="lpbf-kpi-label">Energy density</div><div class="lpbf-kpi-value">{E:.0f}<span class="lpbf-kpi-unit">J/mm³</span></div></div>
<div class="lpbf-kpi" role="group" aria-label="Predicted relative density {rd:.1f} percent"><div class="lpbf-kpi-label">Predicted relative density</div><div class="lpbf-kpi-value">{rd:.1f}<span class="lpbf-kpi-unit">%</span></div></div>
<div class="lpbf-kpi" role="group" aria-label="Derived porosity {100-rd:.1f} percent"><div class="lpbf-kpi-label">Derived porosity</div><div class="lpbf-kpi-value">{100-rd:.1f}<span class="lpbf-kpi-unit">%</span></div></div>
<div class="lpbf-kpi" role="group" aria-label="Dense-class score for relative density of at least 98 percent {p[0]:.2f}"><div class="lpbf-kpi-label">Dense-class score · RD ≥ 98%</div><div class="lpbf-kpi-value">{p[0]:.2f}</div></div>
</div>''', unsafe_allow_html=True)
phi = (100 - rd) / 100
with st.expander('Illustrative strength estimate', expanded=False):
    st.metric('Retained strength estimate', f'{np.exp(-n_hi*phi)*100:.0f}–{np.exp(-n_lo*phi)*100:.0f} %')
if error_envelope is not None:
    st.caption(f'Approximate 90th-percentile held-out-block error envelope: {max(0, rd-error_envelope):.1f}–{min(100, rd+error_envelope):.1f}% RD. This empirical range is not a calibrated prediction interval.')
st.caption('The classifier score is not calibrated as a probability. The strength estimate uses an assumed relationship, not measured strength data.')
if nov[0] > NOV: st.warning('This setting is far from every literature sample the model was trained on. Treat the numbers as an extrapolation.')
domain_copy = 'Within the saved training neighborhood' if nov[0] <= NOV else 'Outside the saved training neighborhood'
domain_class = '' if nov[0] <= NOV else ' outside'
st.markdown(f'<div class="lpbf-status"><span class="lpbf-dot{domain_class}"></span><span><b>Input domain check:</b> {domain_copy}</span><span>·</span><span>316L literature model</span></div>', unsafe_allow_html=True)
tab1, tab2, tab3, tab4, tab5 = st.tabs(['Process map', 'Energy density', 'Validation', 'Measured data', 'Model limits'])
with tab1:
    st.markdown('### Power–speed process map')
    st.caption(f'Current slice: layer thickness {t:.2f} mm · hatch spacing {h:.2f} mm · powder size {pw:.1f} µm. Grey regions are outside the training neighborhood.')
    Pg = np.linspace(60, 320, 70); Vg = np.linspace(100, 2000, 90); VV, PP = np.meshgrid(Vg, Pg)
    g = pd.DataFrame(dict(P_W=PP.ravel(), v_mm_s=VV.ravel(), t_mm=t, h_mm=h, powder_um=pw)); pr, _, nv = predict(g); nv = nv.reshape(PP.shape); pr = np.ma.masked_where(nv > NOV, pr.reshape(PP.shape))
    fig, ax = plt.subplots(figsize=(9, 5.4)); im = ax.contourf(VV, PP, pr, levels=np.linspace(0, 1, 11), cmap='RdYlGn', vmin=0, vmax=1)
    ax.contourf(VV, PP, np.ma.masked_where(nv <= NOV, nv), levels=[0, 1e9], colors=['#d9d9d9'])
    cs = ax.contour(VV, PP, PP / (VV * h * t), levels=[40, 60, 100, 150, 250], colors='k', linewidths=.8, linestyles=':'); ax.clabel(cs, fmt='%d', fontsize=7)
    m = (abs(d.t_mm - t) <= .011) & (abs(d.h_mm - h) <= .021); ax.scatter(d.v_mm_s[m], d.P_W[m], c=np.where(d.RD_pct[m] >= 98, '#145a32', '#7b241c'), s=24, edgecolor='w', lw=.6)
    ax.scatter([v], [P], marker='*', s=230, c='#132c45', edgecolor='white', linewidth=1.2, zorder=9); ax.set_xlabel('Scan speed · mm/s'); ax.set_ylabel('Laser power · W'); ax.set_title('Dense-class model score across the selected process slice', loc='left', color='#172b4d', fontsize=12, pad=12)
    ax.grid(alpha=.16); ax.set_axisbelow(True); fig.colorbar(im, label='Classifier score · not a calibrated probability'); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.caption('Points show measured samples at similar layer thickness and hatch spacing. Green/red indicate RD ≥ 98% / RD < 98%. Dotted contours show constant volumetric energy density. Process-window explanations are not pore-type measurements.')
with tab2:
    st.image(str(ROOT/'results'/'figures'/'fig1_energy_density_fails.png')); st.markdown('Real literature data: samples with the same E span several percentage points of density, because E hides how concentrated the energy delivery is.')
with tab3:
    st.markdown('**Validation holds out contiguous powder-size blocks as a proxy for studies. Original paper IDs are not available in this dataset.**')
    if comparison is not None:
        chart, ax = plt.subplots(figsize=(11, 4))
        positions = np.arange(len(comparison))
        width = 0.38
        ax.bar(positions - width/2, comparison.R2_random, width, label='Random 5-fold CV', color='#1B998B')
        ax.bar(positions + width/2, comparison.R2_unseen_study, width, label='Held-out proxy block', color='#E07A1F')
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_xticks(positions)
        ax.set_xticklabels(comparison.model, rotation=25, ha='right', fontsize=8)
        ax.set_ylabel('R² (relative density)')
        ax.legend(frameon=False)
        chart.tight_layout()
        st.pyplot(chart)
        plt.close(chart)
        display_comparison = comparison.rename(columns={
            'R2_unseen_study': 'R2_held_out_proxy_block',
            'RMSE_unseen_study': 'RMSE_held_out_proxy_block',
            'MAE_unseen_study': 'MAE_held_out_proxy_block',
        })
        st.dataframe(display_comparison.round(3), width='stretch')
    else:
        st.info('Run the project evaluation to create model_comparison.csv.')
    model_col = 'XGBoost (+physics)'
    if oof is not None and model_col in oof and {'y', 'study_block'}.issubset(oof.columns):
        residual = oof.y - oof[model_col]
        fig, ax = plt.subplots(figsize=(7.5, 3.5))
        points = ax.scatter(oof[model_col], residual, c=oof.study_block, cmap='tab20', s=32, alpha=0.85)
        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_xlabel('Out-of-fold predicted RD [%]')
        ax.set_ylabel('Residual: measured − predicted [%]')
        fig.colorbar(points, ax=ax, label='Powder-size block proxy')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    if residual_by_block is not None:
        xgb_residuals = residual_by_block[residual_by_block.model == 'XGBoost (+physics)']
        st.markdown('**XGBoost residuals by held-out block** (positive mean error means RD was under-predicted).')
        st.dataframe(xgb_residuals.round(3), width='stretch')
        st.download_button('Download block residual summary', residual_by_block.to_csv(index=False), 'residual_summary_by_block.csv', 'text/csv')
    else:
        st.info('Run the project evaluation to create block-level residual diagnostics.')
    if tuned_comparison is not None:
        st.markdown('**Optional nested tuning result**')
        st.dataframe(tuned_comparison.round(3), width='stretch')
    else:
        st.caption('Optional: run `python src/tune_grouped.py` to compare nested group tuning with the current XGBoost settings.')
    st.warning('The held-out-block error envelope is exploratory. It is not a calibrated prediction interval or a guarantee for a new study.')
with tab4:
    st.markdown('Upload a CSV of measured 316L samples for comparison. Required columns: `P_W`, `v_mm_s`, `t_mm`, `h_mm`, `powder_um`, and `RD_pct`. Uploaded rows are not added to model training.')
    st.markdown('**Presentation samples**')
    st.caption('Download either file, then upload it below to demonstrate the comparison workflow. These examples are excerpts from the project dataset, not independent test data.')
    demo_col1, demo_col2 = st.columns(2)
    with demo_col1:
        st.download_button(
            'Download mixed-density sample',
            data=(ROOT/'data'/'demo_upload_mixed_density.csv').read_bytes(),
            file_name='demo_upload_mixed_density.csv',
            mime='text/csv',
            width='stretch',
        )
    with demo_col2:
        st.download_button(
            'Download high-density sample',
            data=(ROOT/'data'/'demo_upload_high_density.csv').read_bytes(),
            file_name='demo_upload_high_density.csv',
            mime='text/csv',
            width='stretch',
        )
    st.caption('The sample rows are already present in the model’s training dataset, so their comparison scores are for demonstrating the interface only; do not present them as independent model validation.')
    uploaded = st.file_uploader('Measured samples CSV', type=['csv'], key='measured_samples')
    if uploaded is not None:
        try:
            measured = pd.read_csv(uploaded)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
            st.error(f'Could not read the CSV: {exc}')
            measured = None
        if measured is not None:
            try:
                sample = validate_measured_frame(measured)
            except UploadValidationError as exc:
                st.error(str(exc))
            else:
                required = ['P_W', 'v_mm_s', 't_mm', 'h_mm', 'powder_um', 'RD_pct']
                if sample is not None:
                    _, measured_rd, measured_novelty = predict(sample[required])
                    sample['predicted_RD_pct'] = measured_rd
                    sample['predicted_porosity_pct'] = 100 - measured_rd
                    sample['RD_residual_measured_minus_predicted'] = sample.RD_pct - measured_rd
                    sample['novelty_distance'] = measured_novelty
                    sample['outside_training_domain'] = measured_novelty > NOV
                    c1, c2, c3 = st.columns(3)
                    c1.metric('Samples', f'{len(sample)}')
                    c2.metric('RD MAE', f'{mean_absolute_error(sample.RD_pct, measured_rd):.2f} percentage points')
                    rmse = mean_squared_error(sample.RD_pct, measured_rd) ** 0.5
                    c3.metric('RD RMSE', f'{rmse:.2f} percentage points')
                    if len(sample) >= 2:
                        st.metric('RD R²', f'{r2_score(sample.RD_pct, measured_rd):.3f}')
                    st.dataframe(sample, width='stretch')
                    st.download_button('Download comparison CSV', sample.to_csv(index=False), 'measured_vs_predicted.csv', 'text/csv')
                    if sample.outside_training_domain.any():
                        st.warning('Some uploaded samples are outside the training-data neighborhood. Interpret their errors as extrapolation results.')
with tab5:
    st.markdown('''* **Small, single-alloy data:** 112 samples, 316L only, from literature.  
* **Cross-study generalisation is weak:** regression scores are near zero or negative on held-out proxy blocks.  
* **Group IDs are approximate:** blocks are contiguous runs of equal powder size, not verified paper IDs.  
* **Not in the data:** laser spot size, scan strategy, machine, gas flow, and measurement method can all move density.  
* **The strength number is illustrative:** σ/σ₀ = exp(−b·φ) with an assumed b band; no strength data were used to fit it.  
* **The model predicts bulk density/porosity, not pore location or shape.**''')
