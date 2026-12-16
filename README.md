# Optimal insurance design with expectiles and heterogeneous beliefs

Replication of: Xia Han, Liyuan Lin, Jiacong Wang, *Optimal insurance design with expectiles and heterogeneous beliefs*, 2026 (arXiv:2612.23867, q-fin.RM).

The paper derives variational representations of expectiles and duet expectiles, layerwise (marginal-retention) characterisations of optimal indemnities, and the resulting stop-loss / limited stop-loss / multi-layer contracts, under (i) the expected-value premium, (ii) duet expectiles with different beliefs P and Q, (iii) heterogeneous beliefs in premium pricing, and (iv) distortion premiums. All experiments are analytic or synthetic; no market data is used, so there is no `data_loader.py` and no API key.

## Layout
- `src/` – library: expectiles (`expectile.py`), loss laws with closed-form partial moments (`distributions.py`), layer/LP engine (`layers.py`), Theorem 2.1 (`classical.py`), duet expectile and Props 3.2-3.6 (`duet.py`), Theorem 4.1 / Prop 4.1 (`pricing.py`), Props 4.2-4.3 (`distortion.py`), parameters (`config.py`).
- `data/generate_synthetic.py` – Monte Carlo sampling of the synthetic loss laws.
- `exp/` – one script per experiment; `tests/` – pytest suite; `results/` – aggregate tables, figures and `RESULTS.md`.

## Experiments
| Command | Content |
|---|---|
| `python -m exp.exp1_variational` | Prop. 2.1 / Eqs. 2.2-2.5, A.1: variational representation of expectiles |
| `python -m exp.exp2_classical` | Theorem 2.1: stop-loss under the expected-value premium, brute-force LP check |
| `python -m exp.exp3_duet` | Theorem 3.1, Props 3.2-3.6: duet expectile and layerwise threshold rule |
| `python -m exp.exp4_exponential` | Sec. 5.1, Figures 3-6: exponential losses with different beliefs |
| `python -m exp.exp5_pricing` | Theorem 4.1, Prop. 4.1, Remark 4.1: heterogeneous beliefs in pricing |
| `python -m exp.exp6_distortion` | Props 4.2-4.3, Sec. 5.2, Figures 7-8: distortion premiums |

## Usage
```
pip install -r requirements.txt
python -m pytest -q
./reproduce.sh          # tests and all experiments (about 2 minutes)
```
The configuration run here is the paper configuration (all parameters in `src/config.py`); every experiment is analytic or uses N = 10^6 Monte Carlo draws, so nothing is reduced. Results and the comparison with the paper are in `results/RESULTS.md`.
