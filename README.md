# Zero-shot foundation-model influenza forecasting across data-irregular surveillance settings

Code and data to reproduce all analyses, results and figures in:

**"Zero-shot foundation-model forecasting extends probabilistic influenza early warning across 31 data-irregular surveillance settings"**
Jeongyoon Kim, Jin Yoo, Doo-Hee Lee, Ku Kang (corresponding: bisu9082@gmail.com).

We evaluate pretrained time-series foundation models (TSFMs) for zero-shot probabilistic influenza forecasting on WHO FluNet data from 31 African and Middle-Eastern settings (2010–2024), against seasonal-naive, harmonic-regression and dynamic-harmonic-regression baselines, and test five adaptation strategies.

## Repository structure

```
.
├── data/
│   └── fluenso_master.csv         # Weekly WHO FluNet series + engineered covariates (input)
├── code/                          # All analysis scripts (see mapping below)
├── results/                       # Forecast-level outputs, metrics, per-country tables (all CSV/JSON)
├── requirements.txt               # Python dependencies (pinned)
└── README.md
```

## Data

`data/fluenso_master.csv` — weekly influenza virological counts per country from the WHO FluNet portal
(https://www.who.int/tools/flunet), 2010–2024, with ENSO covariates (oni/ao/mei) appended.
Forecast target: `log(1 + H1N1 + H3N2 + B_tot)` per country-week.
Country inclusion: ≥150 reporting weeks. 31 African/Middle-Eastern settings analysed.

Note on counts: `fluenso_master.csv` may contain multiple source-level rows per country-week
(reporting stream/type). Unique country-weeks are obtained by de-duplicating on (`iso3`,`date`);
the manuscript's Fig. 1c ("unique reporting weeks per year") uses this de-duplicated count.

## Environment

```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
Foundation-model runs require a CUDA GPU (developed on an NVIDIA RTX 3090) plus `torch`,
`chronos-forecasting` and `peft`. Classical baselines (`run_dynharm.py`) run on CPU.

## Reproduction — scripts → outputs → manuscript items

| Script | Purpose | Key outputs (`results/`) | Manuscript |
|---|---|---|---|
| `run_scale_gpu.py` | 31-country zero-shot benchmark (Chronos-Bolt small/base, Chronos-2) + ensemble + calibration + seasonal naive | `scale_raw.csv`, `scale_summary.csv`, `scale_percountry_h.csv` | Fig. 2, Fig. 4d, Tables S2–S3 |
| `run_dynharm.py` | Strong statistical baselines (dynamic harmonic regression); harmonic OLS computed inline | `baseline_dynharm_*.csv`, `baseline_harmonic.csv`, `baseline_comparison.csv` | Results 2.1, Fig. S5, Table S6 |
| `run_operational_gpu.py` | Full forecast quantiles + observed + dates (Chronos-2, seasonal naive) for operational metrics | `operational_raw.csv`, `operational_stats.json` | Fig. 3 (alarm F1, lead-time, REV) |
| `run_frontier_gpu.py` | LoRA data-efficiency frontier (6 diagnostic countries) | `frontier_raw.csv`, `frontier_stats.json`, `frontier_summary.csv` | Fig. 4a, Fig. S2 |
| `run_ablation_gpu.py` | LoRA hyperparameter grid (rank × lr × N) | `ablation_raw.csv`, `ablation_best.csv`, `lr_sensitivity.json` | Fig. 4c, Fig. S3 |
| `run_strengthen_gpu.py` | Validation-selected LoRA, bolt-small/base | `strengthen_raw.csv`, `strengthen_selected.csv`, `strengthen_stats.json` | Fig. 4a–b, Table S4 |
| `run_confirm_gpu.py` | Per-country best-config confirmation (5 seeds) | `confirm_raw.csv`, `confirm_stats.json` | Fig. 4 support |
| `run_covariate_gpu.py` | Chronos-2 with/without ENSO covariates | `covariate_raw.csv`, `covariate_summary.csv` | Fig. 4b, Table S5 |
| `analysis_main.py` | Reference implementation (WIS, rolling-origin, LoRA recipe) | — | Methods |

Example (classical baselines, CPU):
```
python code/run_dynharm.py 0 31    # all 31 countries → results/baseline_dynharm_*.csv
```
Example (GPU benchmark):
```
python code/run_scale_gpu.py --data data/fluenso_master.csv --outdir results
```

## Evaluation metrics

Weighted interval score (WIS; 23 quantiles), 95% interval coverage, calibration reliability,
epidemic-alarm sensitivity/specificity/precision/F1, onset detection & lead time, and relative
economic value (cost–loss) — all defined in the manuscript Methods and implemented in the scripts above.

## Pretraining-corpus audit (P1)

The publicly disclosed Chronos-2 pretraining datasets were checked for WHO FluNet, influenza or other
epidemiological surveillance series; none were found among the disclosed sources (see manuscript Methods/Discussion).
This reduces, but does not eliminate, the possibility of indirect pretraining overlap.

## License

Code released for review and reproducibility. Add a license file (e.g., MIT) before public release if desired.
