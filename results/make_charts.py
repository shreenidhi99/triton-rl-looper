"""Draws the README's three charts from the CSV files in this folder."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "images")
read = lambda name: list(csv.DictReader(open(os.path.join(HERE, name))))

# 1. each test problem, before and after
rows = read("kernelbench_scores.csv")[::-1]
names = [r["task"].split("_", 1)[1].replace("_", " ") for r in rows]
before, after = [int(r["correct_before"]) for r in rows], [int(r["correct_after"]) for r in rows]
y = range(len(rows))
fig, ax = plt.subplots(figsize=(8, 7.5))
ax.barh([i + .2 for i in y], before, height=.38, color="tab:gray", label="Before training")
ax.barh([i - .2 for i in y], after, height=.38, color="tab:blue", label="After training")
ax.set_yticks(list(y), names)
ax.set_xlim(0, 8.5)
ax.set_ylim(-.7, len(rows) - .3)
ax.set_xlabel("Correct kernels (out of 8 tries)")
ax.set_title("KernelBench test problems, before and after training")
ax.grid(axis="x", linestyle="--", alpha=.5)
ax.set_axisbelow(True)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "before_after.png"), dpi=150)

# 2. training, by kind of practice problem
data = read("training_by_kind.csv")
fig, ax = plt.subplots(figsize=(8, 4.5))
for kind, color, marker, label in (("one number at a time", "tab:blue", "o", "One number at a time (ReLU, Sigmoid...)"),
                                   ("combines numbers", "tab:orange", "s", "Combines numbers (sum, mean, softmax...)")):
    part = [r for r in data if r["kind"] == kind]
    ax.plot([12.5 * int(r["block"]) for r in part], [100 * int(r["correct"]) / int(r["answers"]) for r in part],
            color=color, marker=marker, label=label)
ax.set_xlim(8, 104)
ax.set_ylim(-3, 70)
ax.set_xlabel("Training progress (% of all answers)")
ax.set_ylabel("Correct kernels (%)")
ax.set_title("Correct kernels during training")
ax.grid(True, linestyle="--", alpha=.5)
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "training.png"), dpi=150)

# 3. the overall score, by both graders
fig, ax = plt.subplots(figsize=(6.5, 4))
graders, before, after = ["My grader\n(stricter)", "KernelBench's\nown grader"], [25, 27], [74, 79]
for shift, values, color, label in ((-.2, before, "tab:gray", "Before training"), (.2, after, "tab:blue", "After training")):
    bars = ax.bar([i + shift for i in range(2)], [100 * v / 160 for v in values], width=.38, color=color, label=label)
    ax.bar_label(bars, labels=[f"{100 * v / 160:.1f}%" for v in values], padding=2)
ax.set_xticks(range(2), graders)
ax.set_ylim(0, 65)
ax.set_ylabel("Correct kernels (%)")
ax.set_title("The improvement shows on both graders")
ax.grid(axis="y", linestyle="--", alpha=.5)
ax.set_axisbelow(True)
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "both_graders.png"), dpi=150)
