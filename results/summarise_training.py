"""Turns every answer Qwen gave in training into training_by_kind.csv, for the second chart.

    python results/summarise_training.py run1_train.jsonl recipe/train.json
"""
import csv, json, os, re, sys

COMBINES = re.compile(r"^(sum|mean|amax|amin|max|min|_?softmax|_?log_softmax|prod|var|std|logsumexp|aminmax)$")
BLOCKS = 8

rows = [json.loads(line) for line in open(sys.argv[1])]
tasks = json.load(open(sys.argv[2]))
kinds = {name: "combines numbers" if any(COMBINES.match(op) for op in t["ops"]) else "one number at a time" for name, t in tasks.items()}
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_by_kind.csv"), "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["block", "kind", "answers", "correct"])
    for b in range(BLOCKS):
        part = rows[b * len(rows) // BLOCKS:(b + 1) * len(rows) // BLOCKS]
        for kind in ("one number at a time", "combines numbers", "all"):
            mine = [r["stage"] == "correct" for r in part if kind in ("all", kinds[r["task"]])]
            out.writerow([b + 1, kind, len(mine), sum(mine)])
