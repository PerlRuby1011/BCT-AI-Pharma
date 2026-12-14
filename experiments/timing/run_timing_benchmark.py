"""Computation-time benchmark for the BCT-AI-Pharma research prototype.

Measures, on synthetic data from the coherent-lifecycle generator
(simulation/lifecycle_generator.py, 230,000 events per run, seeds 42-44):

 A) Trust Score computation for one suspect product: record lookup, state
    assembly and compute_pts_for_drug_class(). 1,000 random products per seed.
    AI model inference is NOT included: custody trust is fixed at 1.0 and the
    AI-derived signals use ProductState defaults.
 B) Recall trace for one batch: find every organization that held any product
    in the batch. A batch is all products from one manufacturer, one drug class
    and one manufacturing week (>= 20 products). 50 batches per seed, using a
    product-to-rows index; 10 batches also timed with a full-ledger scan.

These are in-memory computation times on synthetic data. They exclude
blockchain network round-trips, consensus and AI model processing, and are not
end-to-end deployment timings.

Usage:
    python experiments/timing/run_timing_benchmark.py . experiments/timing/timing_results.json
"""
import sys, time, statistics, platform, json
import numpy as np, yaml

REPO = sys.argv[1]
sys.path.insert(0, REPO)
from simulation.lifecycle_generator import build_lifecycle_transactions
from pts.product_trust_score import ProductState, compute_pts_for_drug_class

cfg = yaml.safe_load(open(f"{REPO}/config/config.yaml"))
out = {"python": platform.python_version(), "machine": platform.processor() or platform.machine(),
       "transactions_per_run": cfg["simulation"]["transactions_per_run"], "seeds": {}}

def pct(xs, p): return float(np.percentile(xs, p))

for seed in (42, 43, 44):
    df = build_lifecycle_transactions(cfg, seed=seed, clustered=False)
    df = df.reset_index(drop=True)
    t0 = time.perf_counter()
    idx = df.groupby("product_id").indices          # ledger-style index: product -> rows
    t_index = time.perf_counter() - t0
    pid = df.product_id.to_numpy(); ttype = df.transaction_type.to_numpy()
    temp = df.temperature_c.to_numpy(); ts = df.timestamp.to_numpy()
    frm = df.from_org.to_numpy(); to = df.to_org.to_numpy()
    dcls = df.drug_class.to_numpy(); anom = df.is_anomaly.to_numpy()
    rng = np.random.default_rng(seed)
    products = list(idx.keys())

    # A) per-product Trust Score check
    sample = rng.choice(len(products), size=1000, replace=False)
    times_a = []; statuses = {}
    for k in sample:
        p = products[k]
        t0 = time.perf_counter()
        rows = idx[p]
        tt = ttype[rows]
        custodians = list(dict.fromkeys(list(frm[rows]) + list(to[rows])))
        st = ProductState(
            custody_chain_trust_scores=[1.0] * len(custodians),
            temperature_readings_c=list(temp[rows][tt == "cold_chain_reading"]),
            verification_count=int((tt == "verify").sum()),
            days_since_manufacture=float((ts[rows].max() - ts[rows].min()) / np.timedelta64(1, "D")),
            anomaly_count=int(anom[rows].sum()),
        )
        r = compute_pts_for_drug_class(st, str(dcls[rows[0]]), cfg["pts"])
        times_a.append((time.perf_counter() - t0) * 1000)
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1

    # B) recall trace: batch = one manufacturer, one drug class, made in one 7-day window
    man = df[df.transaction_type == "manufacture"][["product_id", "from_org", "drug_class", "timestamp"]]
    man = man.assign(week=man.timestamp.dt.to_period("W"))
    groups = man.groupby(["from_org", "drug_class", "week"]).product_id.apply(list)
    groups = groups[groups.map(len) >= 20]
    pick = rng.choice(len(groups), size=min(50, len(groups)), replace=False)
    times_b = []; locs = []; sizes = []
    for g in pick:
        batch = groups.iloc[g]
        t0 = time.perf_counter()
        holders = set()
        for p in batch:
            rows = idx[p]
            holders.update(frm[rows]); holders.update(to[rows])
        times_b.append((time.perf_counter() - t0) * 1000)
        locs.append(len(holders)); sizes.append(len(batch))
    # full-ledger scan (no index), for comparison
    times_scan = []
    for g in pick[:10]:
        batch = set(groups.iloc[g])
        t0 = time.perf_counter()
        m = df.product_id.isin(batch)
        holders = set(df.from_org[m]) | set(df.to_org[m])
        times_scan.append((time.perf_counter() - t0) * 1000)

    out["seeds"][seed] = {
        "n_events": len(df), "n_products": len(products), "index_build_s": round(t_index, 3),
        "pts_ms_median": round(statistics.median(times_a), 3), "pts_ms_p95": round(pct(times_a, 95), 3),
        "pts_ms_max": round(max(times_a), 3), "pts_status_counts": statuses,
        "recall_ms_median": round(statistics.median(times_b), 3), "recall_ms_p95": round(pct(times_b, 95), 3),
        "recall_ms_max": round(max(times_b), 3),
        "batch_size_median": statistics.median(sizes), "batch_size_range": [min(sizes), max(sizes)],
        "locations_median": statistics.median(locs), "locations_range": [min(locs), max(locs)],
        "recall_scan_ms_median": round(statistics.median(times_scan), 2),
        "recall_scan_ms_max": round(max(times_scan), 2),
    }
    print(seed, json.dumps(out["seeds"][seed]), flush=True)

json.dump(out, open(sys.argv[2], "w"), indent=2)
