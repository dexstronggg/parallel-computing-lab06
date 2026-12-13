import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("report")
sizes = [1, 4, 9, 16]
methods = ["3-1", "3-2", "2D", "Torus"]
cases = "ABC"
groups = {(c, p, k): [] for c in cases for p in sizes for k in methods}
for p in sizes:
    with (out / f"p{p}.csv").open() as stream:
        for record in csv.DictReader(stream):
            assert int(record["p"]) == p
            groups[record["case"], p, record["method"]].append(record)

metrics = {}
table = ["| Набор | Процессы | Версия | Время, мс | Ускорение | Эффективность, % | MPI, мс |",
         "|:---|---:|:---|---:|---:|---:|---:|"]
with (out / "metrics.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow("case p method steps mean_ms speedup efficiency_pct mpi_ms min_ms max_ms max_error".split())
    for (c, p, k), records in groups.items():
        samples = {}
        for mode, count in [("solve", 5), ("mpi", 3)]:
            runs = [r for r in records if r["mode"] == mode]
            assert sorted(int(r["trial"]) for r in runs) == list(range(1, count+1))
            samples[mode] = [float(r["seconds"]) * 1000 for r in runs]
        times = samples["solve"]
        steps = {int(r["steps"]) for r in records}
        assert len(steps) == 1 and min(times) > 0
        count = steps.pop()
        if k == "Torus":
            calls = (6*count+5)*(int(p**0.5)-1)
            assert all(int(r["calls"]) == calls for r in runs)
        t = mean(times)
        mpi = mean(samples["mpi"])
        s = 1 if p == 1 else metrics[c, 1, k][0] / t
        e = 100 * s / p
        metrics[c, p, k] = t, s, e, mpi
        err = max(float(r["error"]) for r in records)
        assert err < 1e-6
        writer.writerow([c, p, k, count, t, s, e, mpi, min(times), max(times), err])
        table.append(f"| {c} | {p} | {k} | {t:.3f} | {s:.2f} | {e:.1f} | {mpi:.3f} |")
(out / "table.md").write_text("\n".join(table) + "\n", encoding="utf-8")

for index, name, title in [(1, "speedup", "Ускорение, раз"),
                           (2, "efficiency", "Эффективность, %"),
                           (3, "mpi", "Время в MPI, мс")]:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=index != 3,
                             layout="constrained")
    for ax, c, dims in zip(axes, cases, ["20 000 × 200", "8 000 × 500", "2 000 × 1 000"]):
        for k, style, color in zip(methods, ["o-", "s--", "^:", "D-."],
                                   ["#345BA7", "#00776B", "#824BA3", "#C74810"]):
            ax.plot(sizes, [metrics[c, p, k][index] for p in sizes],
                    style, color=color, label=k, linewidth=2)
        ax.set_title(f"{c}   ·   {dims}")
        ax.set_xticks(sizes)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Процессы MPI")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncol=4, frameon=False)
    fig.savefig(out / f"{name}.png", dpi=150)
    plt.close(fig)

exchange = ["| Процессы | Длина кольца | Чисел | Allreduce, мкс | Кольцо, мкс |",
            "|---:|---:|---:|---:|---:|"]
for p in sizes[1:]:
    with (out / f"exchange{p}.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for length in (1, 512, 10000):
        pair = []
        for method in ("Allreduce", "Ring"):
            values = [float(r["us"]) for r in rows if r["method"] == method
                      and int(r["length"]) == length]
            assert len(values) == 5
            pair.append(mean(values))
        exchange.append(f"| {p} | {int(p**0.5)} | {length} | {pair[0]:.2f} | {pair[1]:.2f} |")
(out / "exchange.md").write_text("\n".join(exchange) + "\n", encoding="utf-8")
