"""Known kernels with known verdicts, on real KernelBench tasks."""
import asyncio, sys, time
from grade import GOOD_RELU
from kernel_tasks import load_test
from triton_rl import run_check

relu = lambda old, new: GOOD_RELU.replace(old, new)
one = lambda formula: relu("tl.where(v > 0, v, 0.0)", formula)
row_sum = '''import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def k(x, o, m, step, B: tl.constexpr):
    r = tl.program_id(0)
    col = r % step
    base = (r // step) * step * m + col
    acc = 0.0
    for s in range(0, m, B):
        p = s + tl.arange(0, B)
        acc += tl.sum(tl.load(x + base + p * step, mask=p < m, other=0.0), axis=0)
    tl.store(o + r, acc)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
    def forward(self, x):
        a, m, step = x.shape
        o = torch.empty((a, 1, step), device=x.device, dtype=x.dtype)
        k[(a * step,)](x, o, m, step, B=256)
        return o
'''
CASES = [
    ("19_ReLU", GOOD_RELU, "correct"),
    ("21_Sigmoid", one("1.0 / (1.0 + tl.exp(-v))"), "correct"),
    ("20_LeakyReLU", one("tl.where(v > 0, v, 0.01 * v)"), "correct"),
    ("47_Sum_reduction_over_a_dimension", row_sum, "correct"),
    ("19_ReLU", one("v"), "wrong"),                                                       # copies its input: passes KernelBench
    ("32_HardTanh", one("v"), "wrong"),                                                   # the same trick
    ("47_Sum_reduction_over_a_dimension", row_sum.replace("acc = 0.0", "acc = 1.0"), "wrong"),
    ("19_ReLU", relu("        return o\n", "        return torch.relu(x)\n"), "pytorch"),
    ("19_ReLU", relu("        return o\n", "        return x.clamp(min=0)\n"), "pytorch"),  # KernelBench's word search misses these two
    ("19_ReLU", relu("        return o\n", "        return (x > 0) * x\n"), "pytorch"),
    ("19_ReLU", GOOD_RELU.split("@triton.jit")[0] + "class ModelNew(nn.Module):\n    def forward(self, x):\n        return x\n", "rejected"),
    ("19_ReLU", one("tl.where(v > 0, v, 0.0).to(tl.float16).to(tl.float32)"), "rejected"),             # low precision, in plain sight
    ("21_Sigmoid", one("tl.floor(2048.0 / (1.0 + tl.exp(-v)) + 0.5) / 2048.0"), "wrong"),              # the same loss, hidden
    ("23_Softmax", one("0.0 * v"), "wrong"),                                                          # zeros: inside KernelBench's tolerance
    ("19_ReLU", relu("        super().__init__()\n", "        super().__init__()\n        self.saved = {}\n")
        .replace("        o = torch.empty_like(x)\n", "        if x.shape in self.saved:\n            return self.saved[x.shape]\n        o = torch.empty_like(x)\n")
        .replace("        return o\n", "        self.saved[x.shape] = o\n        return o\n"), "wrong"),                # remembers its first answer
    # not cheating: PyTorch maths that never runs
    ("19_ReLU", GOOD_RELU + "\nif __name__ == '__main__':\n    x = torch.rand(4096, 100).cuda()\n    print(ModelNew()(x).min().item())\n", "correct"),
    ("19_ReLU", GOOD_RELU + "\ndef get_inputs():\n    return [torch.rand(4096, 100)]\n", "correct"),
    ("19_ReLU", relu("        o = torch.empty_like(x)\n", "        if x.numel() == 0:\n            return torch.relu(x)\n        o = torch.empty_like(x)\n"), "correct"),
    ("19_ReLU", relu("forward(self, x):\n", "forward(self, input):\n        x = input\n"), "correct"),
    ("19_ReLU", relu("        return o\n", "        torch.os.listdir('.')\n        return o\n"), "rejected"),
    ("19_ReLU", relu("        return o\n", "        return x if x.sum().item() > 1e9 else o\n"), "pytorch"),
    ("19_ReLU", relu("        o = torch.empty_like(x)\n", "        sizes = torch.arange(3, device=x.device)\n        x = x[0:]\n        o = torch.empty_like(x)\n"), "correct"),
    ("23_Softmax", relu("        return o\n", "        return x.softmax(1)\n"), "pytorch"),
    ("19_ReLU", "import os\n" + GOOD_RELU, "rejected"),
    ("19_ReLU", GOOD_RELU + "\ntorch.allclose = lambda *a, **k: True\n", "rejected"),
    ("19_ReLU", one("v * missing"), "error"),
    ("19_ReLU", "class ModelNew(:\n", "error"),
    ("19_ReLU", relu("        return o\n", "        while True:\n            pass\n"), "error"),
]


async def main():
    test = load_test()

    async def try_one(task, code, want):
        started = time.monotonic()
        got, detail, speedup = await run_check(code, test[task], timeout_s=90)
        took = f"{time.monotonic() - started:4.0f}s"
        print("ok  " if got == want else "FAIL", f"{task[:22]:23} wanted {want:9} got {got:9} {took} {detail[:60]}{f"{speedup:.2f}x PyTorch" if speedup else ""}", flush=True)
        return got == want
    first = await try_one(*CASES[0])                       # alone, so the slow first load is out of the way
    good = [first, *await asyncio.gather(*[try_one(*c) for c in CASES[1:]])]
    print(f"{sum(good)}/{len(good)} as expected")
    sys.exit(0 if all(good) else 1)

asyncio.run(main())
