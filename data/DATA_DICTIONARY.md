# Data dictionary — `raw_DAT.txt` / `lpbf_316L_clean.csv`

**Source.** G. O. Barrionuevo, J. A. Ramos-Grez, M. Walczak, C. A. Betancourt (2021), *Comparative evaluation of supervised machine learning algorithms in the prediction of the relative density of 316L stainless steel fabricated by selective laser melting*, Int. J. Adv. Manuf. Technol. 113, 419–433, doi:10.1007/s00170-021-06596-4.
112 samples assembled by the authors from the published literature. File obtained from the authors' public GitHub repository `GermanOmar/Regressor` (GNU GPL-3.0).
The raw file has **no header**; column names below were assigned by us from the repository's description and the value ranges.

| Col | Name in code | Meaning | Unit | Range | Note |
|---|---|---|---|---|---|
| 0 | `P_W` | Laser power | W | 70–300 | |
| 1 | `v_mm_s` | Scan speed | mm/s | 18.8–2000 | 9 rows (one source) have v ≈ 19–26 mm/s with t = 0.35–0.46 mm — unusual, kept, tested in `sensitivity.py` |
| 2 | `t_mm` | Layer thickness | mm | 0.02–0.46 | |
| 3 | `h_mm` | Hatch spacing | mm | 0.02–0.15 | |
| 4 | `powder_um` | Powder particle size | µm | 16–48 | Not labelled in the file; identified from its value range. Consistent with a published summary listing powder particle size among the 2021 study's inputs (Monu et al. 2026), but confirm against the 2021 paper. Also acts as a proxy for the source study. |
| 5 | `RD_pct` | Relative density (target) | % | 91.2–99.9 | measurement method per source not recorded |

## Derived columns (added by `src/prep.py`)
| Name | Formula | Why |
|---|---|---|
| `study_block` | contiguous run of equal `powder_um` in file order | **Proxy only** for source study (15 blocks). Used for leave-one-block-out validation. True paper/study IDs are not in the file; a block can split one paper or merge unrelated sources. Recover source IDs before describing this as leave-one-study-out validation. |
| `porosity_pct` | 100 − RD | |
| `E_vol` | P / (v·h·t)  [J/mm³] | the classical volumetric energy density |
| `E_lin` | P / v  [J/mm] | linear energy density |
| `P_sqrt_v` | P / √v | ∝ normalised enthalpy at fixed material and spot size (constants cancel for a single alloy) |
| `hatch_over_t` | h / t | overlap geometry (not used in final models) |

## Not in the data (and therefore not modelled)
Laser spot size, scan strategy / rotation, build orientation, machine, shielding gas and oxygen level, powder morphology/oxygen content, density-measurement method (Archimedes vs image analysis vs CT), pore size/shape/position, any mechanical-property measurement.

## Upgrade path
A larger dataset is described in Barrionuevo, La Fé-Perdomo & Ramos-Grez (2025), *Sci. Data* 12, article 375, doi:10.1038/s41597-025-04576-x (1,579 samples across commercial alloys from literature; includes fields such as protective atmosphere, powder-size distribution, machine and part geometry). See README §6 before integrating it: the total is not all 316L, and source IDs, units and measurement methods need to be harmonized.
