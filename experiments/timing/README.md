# Prototype computation-time benchmark (December 2026)

Times two operations of the research prototype on synthetic data from the
coherent-lifecycle generator (`simulation/lifecycle_generator.py`):
230,000 events per run, seeds 42, 43 and 44, about 18,500 products per run,
12 organizations.

| Operation | Median | Slowest observed |
|---|---|---|
| Trust Score computation for one product (record lookup, state assembly, `compute_pts_for_drug_class`; 1,000 products per seed) | 0.03 ms | 0.50 ms |
| Recall trace for one batch using a product-to-rows index (50 batches per seed; median batch 38–46 products, reaching 8–10 of 12 organizations) | 0.13–0.16 ms | 0.26 ms |
| Same recall trace by full scan of the 230,000-event ledger (10 batches per seed) | 13–20 ms | 33 ms |

Values are from `timing_results.json`, produced on a standard cloud x86_64
processor with Python 3.13 at commit `ddf0378`.

## Scope

These are in-memory computation times on synthetic data. They do **not**
include blockchain network round-trips, consensus, or AI model inference
(packaging-image and temperature-anomaly models). In the Trust Score run,
custody trust is fixed at 1.0 and AI-derived signals use `ProductState`
defaults, so the timing reflects the scoring logic, not detection accuracy.
They are not end-to-end deployment timings and are not part of the results
reported in the BCCA 2026 paper or the IEEE Access article.

## Reproduce

```
pip install -r requirements.txt
python experiments/timing/run_timing_benchmark.py . experiments/timing/timing_results.json
```

Timings vary with hardware and load; the full-scan figure is the most
sensitive to it.
