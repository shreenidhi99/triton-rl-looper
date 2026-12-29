"""Filters KernelBook into train.json: small, varied tasks our checker can grade, none of them a test task.

    python recipe/build_train.py dataset_permissive.parquet --max-ops 2
"""
import argparse, ast, collections, json, os, random, re, signal
from multiprocessing import get_context

from kernel_tasks import HERE, cases, load_test, make_inputs

VIEWS = {"view", "reshape", "_unsafe_view", "contiguous", "detach", "alias", "expand", "permute", "transpose", "t", "unsqueeze",
         "squeeze", "clone", "empty", "zeros", "ones", "full", "empty_like", "zeros_like", "ones_like", "full_like", "_to_copy",
         "scalar_tensor", "fill_", "zero_", "copy_", "select", "lift_fresh"}
TOO_HARD = re.compile(r"conv|mm|matmul|mv|dot|einsum|sort|topk|cum|fft|norm|pool|upsample|embedding|linalg|inverse|svd|rand|bernoulli|dropout|interpolate|unfold|roll")
# A test task alone is an exam question even with its constant changed, so single operators from this list go too.
TEST_OPS = {"relu", "leaky_relu", "sigmoid", "tanh", "softmax", "_softmax", "log_softmax", "_log_softmax", "silu", "gelu", "elu", "selu",
            "hardsigmoid", "softplus", "hardtanh", "clamp", "clamp_min", "clamp_max", "sum", "mean", "amax", "amin", "max", "min", "mse_loss"}
IMPORTS = {"torch", "torch.nn", "torch.nn.functional", "math", "typing", "__future__"}
BANNED = {"eval", "exec", "open", "compile", "input", "__import__", "getattr", "setattr", "globals", "breakpoint", "exit", "quit"}


class Skip(Exception):
    pass


def to_kernelbench(row):
    """KernelBook's module, rewritten to KernelBench's layout: class Model, get_inputs, get_init_inputs."""
    code, entry = row["python_code"], row["entry_point"]
    if len(code) > 1500:
        raise Skip("long")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        raise Skip("does not parse")
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
        if any(n not in IMPORTS for n in names):
            raise Skip("other imports")
        if isinstance(node, ast.Name) and node.id in BANNED or isinstance(node, ast.Attribute) and node.attr in {"os", "sys", "load", "save", "hub", "cuda"}:
            raise Skip("unsafe or device code")
    if entry != "Model" and re.search(r"\bModel\b", code):
        raise Skip("name clash")
    keep = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_init_inputs":
            value = node.body[-1].value if isinstance(node.body[-1], ast.Return) else None
            try:
                blank = ast.literal_eval(value) in ([[], {}], ([], {}), [])
            except (ValueError, TypeError, SyntaxError):
                blank = False
            if not blank:
                raise Skip("needs constructor arguments")
        else:
            keep.append(node)
    text = ast.unparse(ast.Module(body=keep, type_ignores=[]))
    text = re.sub(rf"\b{re.escape(entry)}\b", "Model", text)
    if "class Model" not in text or "def get_inputs" not in text:
        raise Skip("no module or no inputs")
    return text + "\n\ndef get_init_inputs():\n    return []\n"


def study(row):
    """One row -> (reason it was dropped, None) or ("ok", task)."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    trace = []

    class Trace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.name().split("::")[-1].split(".")[0]
            if name not in VIEWS:
                fixed = [a for a in args if not isinstance(a, torch.Tensor)]
                trace.append((name, repr(fixed), repr(sorted((k, repr(v)) for k, v in (kwargs or {}).items()))))
            return func(*args, **(kwargs or {}))

    def run(model, case, seed):
        inputs = make_inputs(case, torch.Generator().manual_seed(seed))
        with torch.no_grad():
            return inputs, model(*[x.clone() if isinstance(x, torch.Tensor) else x for x in inputs])

    signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError()))
    signal.alarm(20)
    try:
        ref = to_kernelbench(row)
        space = {}
        try:
            exec(ref, space)
            model = space["Model"]()
            if [*model.parameters(), *model.buffers()]:
                raise Skip("has weights")
            both = cases(ref)
        except (Skip, TimeoutError):
            raise
        except Exception:
            raise Skip("inputs we can't make")
        if not any(isinstance(x, dict) for x in both[0]):
            raise Skip("inputs we can't make")
        for kind in ("wide", "positive"):               # positive: for log, sqrt and friends
            both = [[{**x, "kind": kind} if isinstance(x, dict) else x for x in case] for case in both]
            try:
                results = [run(model, case, 1) for case in both]
            except TimeoutError:
                raise
            except Exception:
                raise Skip("fixed to one input size")
            good = all(isinstance(y, torch.Tensor) and y.dtype == torch.float32 and 0 < y.numel() <= 4_000_000 for _, y in results)
            if not good:
                raise Skip("output is not one float32 tensor")
            if all(torch.isfinite(y).all() and y.abs().max() < 1e6 for _, y in results):
                break
        else:
            raise Skip("infinite or huge outputs")
        for inputs, y in results:
            tensors = [x for x in inputs if isinstance(x, torch.Tensor)]
            if any(x.numel() == y.numel() and torch.allclose(x.reshape(-1), y.reshape(-1), rtol=1e-3, atol=1e-4) for x in tensors):
                raise Skip("just copies an input")
            if y.numel() > 1 and (y - y.reshape(-1)[0]).abs().max() < 1e-3:
                raise Skip("constant output")
        if not all(torch.equal(run(model, case, 1)[1], y) for case, (_, y) in zip(both, results)):
            raise Skip("random output")
        inputs = make_inputs(both[1], torch.Generator().manual_seed(1))
        with torch.no_grad(), Trace():
            model(*inputs)
        ops = [t[0] for t in trace]
        if not ops or len(ops) > 8:
            raise Skip("no math" if not ops else "more than 8 operators")
        if any(TOO_HARD.search(o) for o in ops):
            raise Skip("too hard for now (convolutions, matmul, sorting...)")
        scaling = ops[0] in ("mul", "div") and trace[0][1] != "[]"          # x * 3 is the exam's task 5, x * x is not
        if len(ops) == 1 and (ops[0].rstrip("_") in TEST_OPS or scaling):
            raise Skip("TEST TASK")
        for exam in load_test_cached().values():
            space = {}
            exec(exam["ref"], space)
            try:
                twin = space["Model"](*space["get_init_inputs"]())
                same = []
                for inputs, y in results:
                    t = [x for x in inputs if isinstance(x, torch.Tensor)]
                    want = twin(*(t + [3.14] if "s: float" in exam["ref"] else t))
                    same.append(want.numel() == y.numel() and torch.allclose(want.reshape(-1), y.reshape(-1), rtol=1e-3, atol=1e-4))
            except TimeoutError:
                raise
            except Exception:
                continue
            if all(same):
                raise Skip("TEST TASK")
        return "ok", {"ref": ref, "cases": both, "ops": ops, "key": json.dumps(trace)}
    except Skip as e:
        return str(e), None
    except TimeoutError:
        return "timed out", None
    except Exception as e:
        return f"other: {type(e).__name__}", None
    finally:
        signal.alarm(0)


_exam = None


def load_test_cached():
    global _exam
    _exam = _exam or load_test()
    return _exam


def one_thread():
    import torch
    torch.set_num_threads(1)


def main():
    import pandas
    p = argparse.ArgumentParser()
    p.add_argument("parquet")
    p.add_argument("--keep", type=int, default=400)
    p.add_argument("--max-ops", type=int, default=8, help="most operators in a task; 2 gave the results in the README")
    p.add_argument("--same-ops", type=int, default=6, help="tasks allowed with the same set of operators")
    args = p.parse_args()
    rows = pandas.read_parquet(args.parquet, columns=["entry_point", "python_code", "uuid"]).to_dict("records")
    for name in list(os.environ):                        # dataset code never sees a key
        if name.endswith(("_KEY", "_TOKEN")):
            del os.environ[name]
    why, found = collections.Counter(), {}
    with get_context("fork").Pool(os.cpu_count(), one_thread, maxtasksperchild=500) as pool:
        for n, (row, (reason, task)) in enumerate(zip(rows, pool.imap(study, rows, chunksize=8)), 1):
            if task and task["key"] in found:
                reason, task = "duplicate", None
            why[reason] += 1
            if task:
                found[task["key"]] = {**task, "uuid": str(row["uuid"])}
            if n % 2000 == 0:
                print(f"{n}/{len(rows)} read, {len(found)} good", flush=True)
    pool_ = sorted(found.values(), key=lambda t: t["uuid"])
    random.Random(0).shuffle(pool_)
    pool_.sort(key=lambda t: len(t["ops"]))                  # simpler ones first
    seen, kept = collections.Counter(), {}
    for t in pool_:
        kind = " ".join(sorted(set(t["ops"])))
        if len(kept) < args.keep and len(t["ops"]) <= args.max_ops and seen[kind] < args.same_ops:
            seen[kind] += 1
            kept["kb_" + t["uuid"][:12]] = {k: t[k] for k in ("ref", "cases", "ops")}
    json.dump(kept, open(os.path.join(HERE, "train.json"), "w"))
    print("\nwhat happened to each program")
    for reason, n in why.most_common():
        print(f"{n:7}  {reason}")
    print(f"\nkept {len(kept)} training tasks, {len(seen)} different sets of operators")
    print("operators per task:", dict(sorted(collections.Counter(len(t['ops']) for t in kept.values()).items())))


if __name__ == "__main__":
    main()
