# Bachelor Thesis — Network Externalities in Bank vs. Market Systems

Code accompanying my bachelor thesis at the University of Bonn.

## Structure

- `data_load.py` — Loads and processes FFIEC Call Reports, Public Plans Database, and Crunchbase data
- `dcm_model.py` — F-DCM (Fitness-Induced Directed Configuration Model) implementation
- `analysis.py` — Spectral analysis and sampling
- `results_table.py` — Generates LaTeX tables

## Data sources

- **Banks**: FFIEC Call Reports Q4 2022 (https://cdr.ffiec.gov)
- **Pensions**: Public Plans Database (https://publicplansdata.org)
- **VCs**: Crunchbase Academic Research Program (https://crunchbase.com)

## Reproduce results

1. Place raw data files in `data/raw/`
2. Run `python data_load.py`
3. Run `python analysis.py`