"""Grades saved answers with KernelBench's own grader, one at a time, on this machine's GPU. No Looper credits.

    python recipe/grade.py before_test.jsonl
"""
import collections, hashlib, json, os, subprocess, sys

from kernel_tasks import HERE, import_kernelbench, load_test


def one():
    """In a child process: grade one program. Only change to KernelBench: its random inputs (up to 6 GB
    each) are drawn on the GPU, because drawing them on the CPU takes far longer."""
    job = json.loads(sys.stdin.read())
    out = os.dup(1)
    os.dup2(2, 1)
    import_kernelbench()
    import torch
    from kernelbench.eval import eval_kernel_against_ref
    from kernelbench.kernel_static_checker import validate_kernel_static
    torch.set_default_device("cuda")
    for wait in range(3):
        r = eval_kernel_against_ref(job["ref"], job["code"], measure_performance=False, device=torch.device("cuda:0"), backend="triton")
        if r is not None:
            break
    if r is not None and r.correctness:
        try:
            r = eval_kernel_against_ref(job["ref"], job["code"], measure_performance=True, device=torch.device("cuda:0"), backend="triton") or r
        except Exception as e:
            print("timing failed:", e, file=sys.stderr)
    passes, errors, _ = validate_kernel_static(job["code"], backend="triton", precision="fp32")
    speed = r.ref_runtime / r.runtime if r and r.correctness and (r.runtime or 0) > 0 and (r.ref_runtime or 0) > 0 else None
    os.write(out, ("\n@@" + json.dumps({"kb_correct": bool(r and r.correctness), "kb_static_ok": passes, "speedup": speed}) + "\n").encode())
    os._exit(0)


def grade(code, ref):
    keep = ("PATH", "LD_LIBRARY_PATH", "NVIDIA_VISIBLE_DEVICES", "LANG", "KERNELBENCH")
    env = {k: os.environ[k] for k in keep if k in os.environ} | {"PYTHONPATH": HERE, "HOME": "/tmp"}
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, "grade.py"), "--one"], input=json.dumps({"code": code, "ref": ref}),
                           capture_output=True, text=True, timeout=300, env=env)
    except subprocess.TimeoutExpired:
        return {"kb_correct": False, "kb_static_ok": None, "speedup": None, "note": "timed out"}
    lines = [x[2:] for x in p.stdout.splitlines() if x.startswith("@@")]
    return json.loads(lines[-1]) if lines else {"kb_correct": False, "kb_static_ok": None, "speedup": None, "note": p.stderr[-600:]}


GOOD_RELU = '''import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def relu_kernel(x, o, n, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = pos < n
    v = tl.load(x + pos, mask=mask, other=0.0)
    tl.store(o + pos, tl.where(v > 0, v, 0.0), mask=mask)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        o = torch.empty_like(x)
        relu_kernel[(triton.cdiv(x.numel(), 1024),)](x, o, x.numel(), BLOCK=1024)
        return o
'''


def main(path):
    test = load_test()
    gate = grade(GOOD_RELU, test["19_ReLU"]["ref"])
    if not gate["kb_correct"]:
        raise SystemExit(f"KernelBench's grader fails a kernel known to be right. Its message:\n{gate.get('note', gate)}")
    print(f"grader works: a known good ReLU passes, {gate['speedup'] or 0:.2f}x PyTorch's speed", flush=True)
    rows, seen = [json.loads(x) for x in open(path)], {}
    for i, row in enumerate(rows, 1):
        key = hashlib.sha256((row["task"] + row["code"]).encode()).hexdigest()
        if key not in seen:
            seen[key] = grade(row["code"], test[row["task"]]["ref"]) if row["code"] else {"kb_correct": False, "kb_static_ok": None, "speedup": None}
        row.update(seen[key])
        if i % 10 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    out = path.replace(".jsonl", "_graded.jsonl")
    with open(out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    summary(rows)
    print("saved", out)


def summary(rows):
    n = len(rows)
    kb, ours = [r for r in rows if r["kb_correct"]], [r for r in rows if r["stage"] == "correct"]
    both = [r for r in kb if r["stage"] == "correct"]
    pct = lambda x: f"{len(x):4}/{n}  {100 * len(x) / n:5.1f}%"
    print("\nKernelBench says correct      ", pct(kb))
    print("our stricter check says correct", pct(ours))
    print("both                           ", pct(both))
    print("KernelBench yes, ours no       ", pct([r for r in kb if r["stage"] != "correct"]), " <- loophole or our stricter rule")
    print("   why:", dict(collections.Counter(r["stage"] for r in kb if r["stage"] != "correct")))
    print("correct and at least as fast   ", pct([r for r in both if (r["speedup"] or 0) >= 1]))


if __name__ == "__main__":
    one() if sys.argv[1] == "--one" else main(sys.argv[1])
