"""Usage: python loadtest/plot.py run5 5 10 20 40  -> loadtest/<tag>_steps.png"""
import sys, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag, steps = sys.argv[1], [int(s) for s in sys.argv[2:]]
rows = []
for u in steps:
    d = pd.read_csv(f"loadtest/{tag}_{u}users_stats.csv")
    a = d[d["Name"] == "Aggregated"].iloc[0]
    rows.append({"users": u, "rps": a["Requests/s"], "p95": a["95%"],
                 "fallback_pct": 100 * a["Failure Count"] / a["Request Count"]})
df = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(df.users, df.rps, "o-");          ax[0].set_title("Throughput (req/s)")
ax[1].plot(df.users, df.p95, "o-");          ax[1].set_title("p95 latency (ms)"); ax[1].axhline(1000, ls="--", c="r")
ax[2].plot(df.users, df.fallback_pct, "o-"); ax[2].set_title("Fallback / error rate (%)"); ax[2].axhline(1, ls="--", c="r")
for a_ in ax: a_.set_xlabel("concurrent users")
plt.tight_layout(); plt.savefig(f"loadtest/{tag}_steps.png", dpi=150)
print(df)