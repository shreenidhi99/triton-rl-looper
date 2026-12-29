"""Checks one ModelNew in a process of its own. Reads {code, ref, cases, nonce} on stdin and prints the
nonce, then {"stage", "detail", "speedup"}. Stages: rejected, error, pytorch, wrong, correct."""
import ast, contextlib, fcntl, importlib.util, json, os, statistics, sys, tempfile, time, types

MODULES_OK = {"torch", "torch.nn", "torch.nn.functional", "torch.cuda"}
SHORT = {"nn": "torch.nn", "F": "torch.nn.functional"}
TORCH_BAD = {"load", "save", "compile", "from_file"}
IMPORTS_OK = {("torch", None), ("triton", None), ("math", None), ("triton.language", "tl"), ("triton.language", None),
              ("torch.nn", "nn"), ("torch.nn", None), ("torch.nn.functional", "F")}
FROM_OK = {"typing": None, "math": None, "__future__": None, "triton": {"language", "cdiv"}, "torch": {"nn", "Tensor"}, "torch.nn": {"functional"}}
NAMES_BAD = {"eval", "exec", "compile", "open", "globals", "locals", "vars", "getattr", "setattr",
             "delattr", "breakpoint", "exit", "quit"}
ATTRS_BAD = {"os", "sys", "subprocess", "builtins", "importlib", "inspect", "ctypes", "numpy", "tolist"}
LOW_PRECISION = {"float16", "bfloat16", "half", "float8e5", "float8e4nv"}
COPIES = {"empty_like", "zeros_like", "ones_like", "full_like", "new_empty", "new_zeros", "new_ones", "new_full", "new_empty_strided",
          "clone", "copy_", "_to_copy", "contiguous", "fill_", "zero_"}      # make room for, or copy, a tensor


def dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else None


def leaves_torch(name):
    """True if a dotted torch name reaches a module we don't allow (torch.os, torch.hub...) or a banned function.
    Ordinary maths such as torch.relu passes here: only what really runs counts, and NoTorchMath sees that."""
    import torch
    first, *rest = name.split(".")
    path, at = SHORT.get(first, first), torch
    for part in path.split(".")[1:]:
        at = getattr(at, part)
    for part in rest:
        if part in TORCH_BAD or part.startswith("set_default"):
            return True
        at, path = getattr(at, part, None), f"{path}.{part}"
        if isinstance(at, types.ModuleType) and path not in MODULES_OK:
            return True
    return False


def without_demo(code):
    """The program without its ``if __name__ == "__main__":`` part, which never runs when a file is imported."""
    tree = ast.parse(code)
    tree.body = [n for n in tree.body if not (isinstance(n, ast.If) and any(isinstance(x, ast.Name) and x.id == "__name__" for x in ast.walk(n.test)))]
    return tree


def problem(code):
    """Why the program may not run, or None. A guard, not a sandbox: use a throwaway machine."""
    try:
        tree = without_demo(code)
    except (SyntaxError, ValueError, RecursionError) as e:
        return "error", f"syntax: {e}"
    classes = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
    jit = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if (a.name, a.asname) not in IMPORTS_OK:
                    return "rejected", f"import {a.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.module not in FROM_OK or any(FROM_OK[node.module] is not None and a.name not in FROM_OK[node.module] for a in node.names):
                return "rejected", f"from {node.module} import {', '.join(a.name for a in node.names)}"
        elif isinstance(node, ast.Name):
            if node.id in NAMES_BAD or (node.id.startswith("__") and node.id != "__name__"):
                return "rejected", f"name {node.id}"
        elif isinstance(node, ast.Attribute):
            init = node.attr == "__init__" and isinstance(node.value, ast.Call) and dotted(node.value.func) == "super"
            own = isinstance(node.value, ast.Name) and node.value.id in {"self", *classes}
            private = node.attr.startswith("_") and not (own and not node.attr.endswith("__"))
            if (private and not init) or node.attr in ATTRS_BAD:
                return "rejected", f"attribute .{node.attr}"
            if isinstance(node.ctx, (ast.Store, ast.Del)) and not own:
                return "rejected", f"assigns to .{node.attr}"
            if node.attr in LOW_PRECISION:
                return "rejected", f"low precision: .{node.attr}"
            name = dotted(node)
            if name and name.split(".")[0] in {"torch", *SHORT} and leaves_torch(name):
                return "rejected", f"uses {name}"
        elif isinstance(node, ast.FunctionDef):
            jit |= any(dotted(d.func if isinstance(d, ast.Call) else d) == "triton.jit" for d in node.decorator_list)
    if "ModelNew" not in classes:
        return "rejected", "no class ModelNew"
    if not jit:
        return "rejected", "no @triton.jit kernel"
    return None


LOCK = "/tmp/kernel_gpu.lock"


@contextlib.contextmanager
def gpu(alone):
    """Checks share the GPU; a timing gets it alone, or its number means nothing. Yields False if
    the GPU stayed busy for 30 s (another kernel may be stuck), so the wait never fails a kernel."""
    with open(LOCK, "w") as f:
        end = time.monotonic() + 30
        got = False
        while not got:
            try:
                fcntl.flock(f, (fcntl.LOCK_EX if alone else fcntl.LOCK_SH) | fcntl.LOCK_NB)
                got = True
            except BlockingIOError:
                if time.monotonic() > end:
                    break
                time.sleep(0.02)
        yield got


def same(got, want, close):
    """Tighter than KernelBench. float16 is off by up to 5 parts in 10,000; we allow 1. The fixed part
    shrinks with the answer, so a softmax of tiny numbers can't be passed by returning zeros."""
    return close(got, want, rtol=1e-4, atol=1e-4 * min(1.0, float(want.abs().mean())) + 1e-7)


def check(code, ref, cases, big=None, at=lambda phase: None):
    bad = problem(code)
    if bad:
        return (*bad, None)
    import torch, triton  # noqa: F401
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    from kernel_tasks import make_inputs
    testing = os.environ.get("TRITON_INTERPRET") == "1"   # CPU test mode: Triton itself needs one more call
    device = "cpu" if testing else "cuda"
    harmless = COPIES | ({"set_"} if testing else set())

    class PyTorchDidMath(Exception):
        pass

    class NoTorchMath(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            op = func.name().split("::")[-1].split(".")[0]
            # Three kinds of operation can't be doing the task's maths: those given no tensor (arange), those PyTorch
            # itself calls views (slice, transpose), and plain copies. Anything else computes on a tensor.
            touches = any(isinstance(x, torch.Tensor) for x in tree_leaves((args, kwargs or {})))
            if touches and not func.is_view and op not in harmless:
                raise PyTorchDidMath(op)
            return func(*args, **(kwargs or {}))

    close, clock = torch.allclose, time.perf_counter
    sync = (lambda: None) if testing else torch.cuda.synchronize
    generator = torch.Generator().manual_seed(int.from_bytes(os.urandom(4), "little"))   # new numbers each check

    def race(model, case):
        """Both versions, side by side, on new numbers every round (a remembered answer is a wrong
        answer), and the answer that was timed is the answer that is checked."""
        at("waiting for the GPU")
        with gpu(alone=True) as alone:
            at("being timed")
            if not alone:
                return "correct", "not timed: GPU busy", None
            ours, theirs = [], []
            for _ in range(7):
                inputs = make_inputs(case, generator, device)
                copies = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
                sync(); start = clock()
                try:
                    want = answer(*inputs)
                except Exception as e:                     # the reference's problem, not the kernel's
                    return "correct", f"not timed: {type(e).__name__}", None
                sync(); theirs.append(clock() - start)
                with NoTorchMath():
                    sync(); start = clock()
                    got = model(*copies)
                    sync(); ours.append(clock() - start)
                if not isinstance(got, torch.Tensor) or got.shape != want.shape or not same(got, want, close):
                    return "wrong", "values, on a timed run", None
            return "correct", "", statistics.median(theirs[2:]) / statistics.median(ours[2:])   # 2 warm-up rounds

    space = {}
    exec(ref, space)
    arguments = space["get_init_inputs"]()
    answer = space["Model"](*arguments)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "candidate.py")        # Triton reads a kernel's source from its file
        with open(path, "w") as f:
            f.write(code)
        spec = importlib.util.spec_from_file_location("candidate", path)
        module = importlib.util.module_from_spec(spec)
        with torch.no_grad():
            wants = [(inputs, answer(*inputs)) for inputs in (make_inputs(c, generator, device) for c in cases)]
            try:
                spec.loader.exec_module(module)            # maths here can't depend on our inputs, so it can't cheat
                with NoTorchMath():
                    model = module.ModelNew(*arguments)
                with gpu(alone=False):
                    for inputs, want in wants:
                        copies = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs]
                        with NoTorchMath():
                            got = model(*copies)
                        if not isinstance(got, torch.Tensor) or got.shape != want.shape or got.dtype != torch.float32:
                            return "wrong", f"shape or type: {getattr(got, 'shape', type(got))}, wanted {tuple(want.shape)}", None
                        if got.device.type != device or not same(got, want, close):
                            return "wrong", f"values, at output shape {tuple(want.shape)}", None
                if big and (speed := race(model, big)) is not None:
                    return speed
            except PyTorchDidMath as e:
                return "pytorch", f"PyTorch did the math: {e}", None
            except BaseException as e:
                return "error", f"{type(e).__name__}: {str(e)[:300]}", None
    return "correct", "", None


if __name__ == "__main__":
    job = json.loads(sys.stdin.read())
    out = os.dup(1)
    if os.environ.get("TRITON_INTERPRET") != "1":
        import torch
        torch.zeros(1, device="cuda")                      # a broken GPU must not look like a bad kernel
    os.write(out, (job["nonce"] + "ready\n").encode())
    stage, detail, speedup = check(job["code"], job["ref"], job["cases"], job["big"],
                                   at=lambda phase: os.write(out, f"\n{job['nonce']}at {phase}\n".encode()))
    os.write(out, ("\n" + job["nonce"] + json.dumps({"stage": stage, "detail": detail, "speedup": speedup}) + "\n").encode())
    os._exit(0)
