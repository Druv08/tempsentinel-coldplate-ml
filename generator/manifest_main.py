# recreate the main 100-run plan exactly (same seed and call order as on 15 Nov)
import os, sys, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_ds_lib as L
rng = np.random.default_rng(2026)
def lhs(n, d): return (np.argsort(rng.random((n, d)), axis=0) + rng.random((n, d))) / n
zone_pool = (L.ZONES * 9)[:80]; rng.shuffle(zone_pool)
runs = []
for b, person in enumerate(L.PEOPLE):
    u = lhs(20, 5)
    kinds = ["none"] * 4 + zone_pool[16 * b:16 * b + 16]; order = rng.permutation(20)
    for j in range(20):
        i = b * 20 + j + 1; z = kinds[order[j]]
        runs.append(dict(id=f"D{i:03d}", person=person, zone=z, blocked=int(z != "none"), severity=round(0.2 + 0.6 * u[j, 0], 3) if z != "none" else 0.0,
                 flow_lpm=round(0.40 + 0.40 * u[j, 1], 4), gpu_scale=round(0.70 + 0.30 * u[j, 2], 4),
                 hbm7_scale=round(0.625 + 0.625 * u[j, 3], 4), hbm8_scale=round(0.625 + 0.625 * u[j, 4], 4)))
test_ids = sorted(rng.choice([r["id"] for r in runs], 20, replace=False).tolist())
for r in runs: r["test"] = int(r["id"] in test_ids)
w = csv.DictWriter(open(sys.argv[1], "w", newline=""), fieldnames=list(runs[0].keys())); w.writeheader(); w.writerows(runs)
d = {r["id"]: r for r in runs}; print("D041", d["D041"]); print("D021", d["D021"]); print("test", test_ids)
