# Adaptive Differential Privacy for Spatiotemporal Data: Reference Implementation

Reference implementation accompanying the manuscript *"When Does Adaptive Differential Privacy Help? A Variance-Based Analysis of Distance-
and Density-Aware Perturbation for Spatiotemporal Data Under Mean Displacement Error"*
(manuscript under peer review).

> **Notice: shared for peer review only.**
> This repository is provided to the editors and reviewers of the manuscript above for the purpose of
> peer review. Please do not copy, redistribute or reuse the code while the paper is under review.
> **The code will be made publicly available, with an open-source licence, after the paper is accepted.**
> No licence is granted until then; all rights are reserved by the authors.

## What is here

| Path | Contents | Paper |
|---|---|---|
| `adaptive_dp/config.py` | every constant (budget range, sensitivity, DBSCAN settings, seeds 42-71) | Table 3 |
| `adaptive_dp/signals.py` | distance signal, DBSCAN density signal (heuristic mechanism), DP-grid density (end-to-end variant) | Sections 3.2-3.7 |
| `adaptive_dp/mechanism.py` | budget formula, exact mean-budget matching, per-coordinate Laplace perturbation | Sections 3.5, 3.8 |
| `adaptive_dp/poi.py` | time-aware Top-N POI recommender on noisy per-user counters | Section 4.8 |
| `experiments/run_sweeps.py` | DBSCAN-eps and sigmoid-slope sensitivity | Section 4.2 |
| `experiments/run_heuristic.py` | ablation, multi-location comparison, baselines, tail statistics | Sections 4.3-4.5 |
| `experiments/run_e2e.py` | end-to-end DP-grid variant vs fixed budget at matched total budget | Sections 3.7, 4.6 |
| `experiments/run_poi.py` | POI recommendation, clean / adaptive / fixed, 30 seeds | Section 4.8 |
| `experiments/run_chunk_sensitivity.py` | Chunk-size sensitivity of the density signal and final error | Section 3.4 |
| `tests/` | smoke tests on synthetic data (including the Jensen inequality check) | Section 3.8 |

## Data

The only dataset is the public Gowalla check-ins from SNAP. It is not redistributed here: run
`python scripts/download_gowalla.py` (or download it from https://snap.stanford.edu/data/loc-gowalla.html)
and see `data/README.md` for the exact subsets the code derives and the sizes reported in the paper.
`python scripts/describe_subset.py` prints those sizes so you can check them.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests                                   # synthetic-data smoke tests
PYTHONPATH=. python experiments/run_sweeps.py    --data path/to/loc-gowalla_totalCheckins.txt.gz
PYTHONPATH=. python experiments/run_heuristic.py --data path/to/loc-gowalla_totalCheckins.txt.gz
PYTHONPATH=. python experiments/run_e2e.py       --data path/to/loc-gowalla_totalCheckins.txt.gz
PYTHONPATH=. python experiments/run_poi.py       --data path/to/loc-gowalla_totalCheckins.txt.gz
PYTHONPATH=. python experiments/run_chunk_sensitivity.py --data path/to/loc-gowalla_totalCheckins.txt.gz
```

## Notes on the implementation

* The perturbation adds independent Laplace noise to latitude and longitude with scale
  `S / epsilon_i` kilometres (`S = 0.05`). It is a per-coordinate Laplace mechanism, not the planar
  Laplace of Andres et al. (2013). The fixed-epsilon baseline uses the same mechanism with a constant epsilon.
* "Distance-only" and "cluster-static" are reference designs built for this study, not reproductions of
  published methods.
* DBSCAN `eps` is in degrees of latitude/longitude (as passed to scikit-learn); the density signal is
  computed in chunks of 10,000 records (20,000 for the POI experiment, as reported).
* Total-budget accounting for the end-to-end variant is `2*eps_g + mean(eps_i)`, because the grid-count
  vector has L1 sensitivity 2 under relocation adjacency.
* Randomness: noise seeds are 42-71. DBSCAN and the grid release (seed 0) are otherwise deterministic.
