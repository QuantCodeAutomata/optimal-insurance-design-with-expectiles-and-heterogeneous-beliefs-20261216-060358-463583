#!/usr/bin/env bash
set -e
python -m pytest -q
python -m exp.exp1_variational
python -m exp.exp2_classical
python -m exp.exp3_duet
python -m exp.exp4_exponential
python -m exp.exp5_pricing
python -m exp.exp6_distortion
