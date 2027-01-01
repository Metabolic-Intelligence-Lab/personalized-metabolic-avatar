"""Train an avatar on a simulated diary, forecast a week, then simulate diets."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pma import PMA, make_synthetic_subject
from pma.simulation import constant_plan, simulate

EXPENDITURE = 2300  # kcal/day of the simulated person

diary = make_synthetic_subject()
avatar = PMA("gru", units=100, epochs=100, batch_size=16, dropout=0.2, n_days=7)
avatar.upload_data(diary)
avatar.initialize_model()
avatar.train_model()
result = avatar.forecast()
previous_day = diary["weight"].values[-8:-1]
baseline = np.sqrt(np.mean((result["actual"] - previous_day) ** 2))
print(f"Forecast of the last 7 days, RMSE: {result['rmse']:.2f} kg")
print(f"Same days, repeating the previous day's weight: {baseline:.2f} kg")

balances = [-1000, -500, 0, 500, 1000]
paths = [simulate(avatar, diary, constant_plan(eb, EXPENDITURE)) for eb in balances]
changes = [p[-1] - p[0] for p in paths]
slope, intercept = np.polyfit(balances, changes, 1)
for eb, change in zip(balances, changes):
    print(f"{eb:+5d} kcal/day for 7 days: {change:+.2f} kg")
print(f"Fitted line: {slope * 1000:.2f} kg per 1000 kcal/day, intercept {intercept:+.2f} kg")

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
days = np.arange(1, 8)
a.plot(days, result["actual"], "o-", color="#33475b", label="Simulated diary")
a.plot(days, result["prediction"], "s--", color="#0f8b8d", label="GRU, one day ahead")
a.set(xlabel="Test day", ylabel="Weight (kg)", title="Forecast of the last week")
a.legend(frameon=False)
colors = ["#2c5aa0", "#6f9bd8", "#777777", "#e08b6d", "#b8322a"]
for eb, path, color in zip(balances, paths, colors):
    b.plot(range(len(path)), path - path[0], "o-", ms=3, color=color)
    b.annotate(f"{eb:+d} kcal/day" if eb else "balance", (len(path) - 1, path[-1] - path[0]),
               xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
b.set(xlabel="Days on the plan", ylabel="Weight change (kg)", title="Simulated diets")
b.set_xlim(right=8.6)
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
out = Path(__file__).resolve().parent.parent / "figures" / "quickstart.png"
fig.savefig(out, dpi=150)
