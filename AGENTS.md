# Guide for coding agents

Implements Han, Lin, Wang, "Optimal insurance design with expectiles and heterogeneous beliefs" (2026, arXiv:2612.23867): expectile/duet-expectile optimal insurance via layerwise marginal-retention characterisations.

## Layout
`src/` flat library modules (`config.py` holds every parameter and the paper's reported reference values); `data/generate_synthetic.py` synthetic loss sampler (no market data, no API keys); `exp/exp1_variational.py` ... `exp/exp6_distortion.py`; `tests/test_src.py`; `results/` aggregate CSV tables, PNG figures and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -q` (no market-data tests exist; `python -m pytest -m "not market_data"` is equivalent)
- Experiments (paper configuration, run from the repository root): `python -m exp.exp1_variational`, `exp2_classical`, `exp3_duet`, `exp4_exponential`, `exp5_pricing`, `exp6_distortion`; `./reproduce.sh` runs everything (about 2 minutes).

## Conventions
- Parameters only in `src/config.py`; no sys.path edits; type hints on functions.
- Data only through `data/`; no downloaded data or date-indexed series is committed; keep API keys, if ever needed, in an uncommitted `.env`.
- Tests use small synthetic inputs and check properties stated in the paper.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
