"""Usage: python loadtest/plot_failure.py local_failure -> loadtest/<tag>_timeline.png"""
import sys, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1]
d = pd.read_csv(f"loadtest/{tag}_stats_history.csv")
d = d[d["Name"] == "Aggregated"].copy()
d["t"] = d["Timestamp"] - d["Timestamp"].iloc[0]
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(d["t"], d["Requests/s"]);        ax[0].set_ylabel("requests/s")
ax[0].set_title("Failure test: model OFF from ~60 s to ~120 s")
ax[1].plot(d["t"], d["95%"], label="p95"); ax[1].plot(d["t"], d["50%"], label="median")
ax[1].set_ylabel("latency (ms)"); ax[1].set_xlabel("seconds"); ax[1].legend()
for a in ax:
    a.axvspan(60, 120, color="red", alpha=0.12)
plt.tight_layout(); plt.savefig(f"loadtest/{tag}_timeline.png", dpi=150)
print("saved")