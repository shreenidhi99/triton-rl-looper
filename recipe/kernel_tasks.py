"""Tasks in KernelBench's own format. TEST is 20 KernelBench Level 1 tasks, untouched.
TRAIN is KernelBook, after build_train.py has filtered it into train.json."""
import glob, json, os, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
KB = os.environ.get("KERNELBENCH", os.path.join(HERE, "KernelBench"))
TEST_IDS = (5, *range(19, 33), 47, 48, 49, 53, 94)     # elementwise, softmax, reductions, MSE

# KernelBench leaves the model free to keep PyTorch operators. We don't, so we say so.
RULE = """
Extra rule: every calculation must happen inside Triton kernels. PyTorch may only allocate, clone, view and reshape tensors. The input shapes may differ from the ones shown. Answer with one Python code block that holds the full program.
"""


def import_kernelbench():
    """KernelBench imports two LLM clients that we never call; stand-ins save a big install."""
    for name, attr in (("openai", "OpenAI"), ("litellm", "completion")):
        if name not in sys.modules:
            stub = types.ModuleType(name)
            setattr(stub, attr, None)
            sys.modules[name] = stub
    if os.path.join(KB, "src") not in sys.path:
        sys.path.insert(0, os.path.join(KB, "src"))


def prompt(ref):
    import_kernelbench()
    from kernelbench.prompt_constructor_toml import get_prompt_for_backend
    return get_prompt_for_backend(ref, backend="triton", option="one_shot", precision="fp32") + RULE


# New sizes for our own check: small, uneven, two sets. The key is the number of dimensions.
SIZES = ({1: (1031,), 2: (67, 1031), 3: (13, 41, 129), 4: (5, 7, 19, 37)},
         {1: (5000,), 2: (129, 300), 3: (31, 6, 70), 4: (9, 4, 11, 21)})
# For timing: about 16 million numbers, so the work outweighs the cost of launching a kernel.
BIG = {1: (16_000_000,), 2: (4000, 4100), 3: (250, 260, 255), 4: (60, 64, 66, 62)}


def cases(ref, sizes_used=SIZES):
    """The task's inputs at our two sets of sizes. A tensor is {"shape", "kind"}, anything else stays
    as it is. Shapes are read on the 'meta' device, so KernelBench's 6 GB inputs cost nothing."""
    import torch
    space = {}
    exec(ref, space)
    with torch.device("meta"):
        original = space["get_inputs"]()
    out = []
    for sizes in sizes_used:
        new, case = {1: 1}, []
        for x in original:
            if not isinstance(x, torch.Tensor):
                if not isinstance(x, (int, float, bool)):
                    raise ValueError(f"input of type {type(x).__name__}")
                case.append(x)
                continue
            if x.dtype != torch.float32 or not 1 <= x.ndim <= 4:
                raise ValueError(f"tensor input {x.dtype}, {x.ndim} dimensions")
            for place, d in enumerate(x.shape):         # equal sizes stay equal, across all inputs
                new.setdefault(d, next((s for s in (*sizes[x.ndim][place:], *sizes[x.ndim], 23, 47) if s not in new.values()), d))
            case.append({"shape": [new[d] for d in x.shape], "kind": "wide"})
        out.append(case)
    return out


def make_inputs(case, generator, device="cpu"):
    """Fresh random numbers. 'wide' has negatives and values beyond 1, so copying the input can't pass."""
    import torch
    out = []
    for x in case:
        if isinstance(x, dict):
            t = torch.randn(x["shape"], generator=generator) * 2.5
            x = (t.abs() + 0.05 if x["kind"] == "positive" else t).to(device)
        out.append(x)
    return out


def load_test():
    out = {}
    for i in TEST_IDS:
        path, = glob.glob(os.path.join(KB, "KernelBench", "level1", f"{i}_*.py"))
        ref = open(path).read()
        out[os.path.basename(path)[:-3]] = {"ref": ref, "cases": cases(ref)}
    return out


def load_train():
    return json.load(open(os.path.join(HERE, "train.json")))
