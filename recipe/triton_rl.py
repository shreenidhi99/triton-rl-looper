"""RL that teaches a model to write correct Triton kernels, on Goaly's Looper.
Trains on KernelBook, tests on KernelBench. Training never touches the test.

    python recipe/triton_rl.py test --name before                           # the untrained model
    python recipe/triton_rl.py train --name run1                 # prints the checkpoint's name
    python recipe/triton_rl.py test --name after --checkpoint run1-ab12cd   # the trained one
"""
import argparse, asyncio, collections, contextlib, dataclasses, json, os, re, statistics, sys, time
from uuid import uuid4

from looper_cookbook import train_rl_async
from looper_cookbook.datasets.tasks import TaskDataset
from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.episode_sessions.base import EpisodeSession, evaluate
from looper_cookbook.verifiers.base import Score, Verifier, last_reply
from grade import GOOD_RELU
from kernel_tasks import BIG, SIZES, cases, load_test, load_train, prompt

HERE = os.path.dirname(os.path.abspath(__file__))
BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)
STAGES = ("no_code", "rejected", "error", "pytorch", "wrong", "correct")
COLUMNS = ("cut_off", *STAGES)


# ---- the reward ----------------------------------------------------------------
MOST = 2.0        # speed beyond twice PyTorch's earns nothing more, so a faked 100x is worth no more than 2x


def reward(stage, speedup=None, speed_weight=0.0):
    """1 for a correct kernel, 0 for everything else. No part marks for a kernel that only runs: Kevin
    (arXiv 2507.11948) tried them and got kernels that compile but aren't correct. Only a correct kernel earns speed."""
    if stage == "correct":
        return 1.0 + speed_weight * min(speedup or 0.0, MOST) / MOST
    return 0.0


# ---- the checker ---------------------------------------------------------------
class CheckerBroken(RuntimeError):
    """The machine failed, not the kernel. Never scored as a 0."""


_slots = None


async def run_check(code, task, timeout_s=120.0, timed=True):
    """``task`` is an entry of load_test() or load_train()."""
    global _slots
    gpu = os.environ.get("TRITON_INTERPRET") != "1"
    if _slots is None:
        _slots = asyncio.Semaphore(max(2, (os.cpu_count() or 2) // 2))
    keep = ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "TRITON_INTERPRET", "LANG")
    env = {k: os.environ[k] for k in keep if k in os.environ}   # no API keys reach the kernel
    env |= {"PYTHONPATH": HERE, "HOME": "/tmp", "TRITON_CACHE_DIR": "/tmp/triton_cache"}
    async with _slots:
        for attempt in range(2):
            nonce = uuid4().hex
            job = json.dumps({"code": code, "ref": task["ref"], "cases": task["cases"], "big": cases(task["ref"], [BIG if gpu else SIZES[1]])[0] if timed else None, "nonce": nonce}).encode()
            process = await asyncio.create_subprocess_exec(
                sys.executable, os.path.join(HERE, "kernel_worker.py"), env=env, cwd="/tmp",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            said = []                                  # what the worker reported, in order

            async def listen(until):
                async for line in process.stdout:
                    line = line.decode(errors="replace").rstrip("\n")
                    if line.startswith(nonce):
                        said.append(line[len(nonce):])
                        if until(said[-1]):
                            return

            errors = asyncio.create_task(process.stderr.read())
            try:
                process.stdin.write(job)
                process.stdin.close()
                await asyncio.wait_for(listen(lambda x: x == "ready"), 180)       # loading PyTorch isn't the kernel's fault
                if said:
                    await asyncio.wait_for(listen(lambda x: x.startswith("{")), timeout_s)
            except asyncio.TimeoutError:
                if said:
                    phase = said[-1][3:] if said[-1].startswith("at ") else "compiling or being checked"
                    return "error", f"timed out while {phase}", None
            finally:
                if process.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        process.kill()
                await process.wait()
                err = await errors
            if said and said[-1].startswith("{"):
                result = json.loads(said[-1])
                return result["stage"], result["detail"], result["speedup"]
            if said:
                return "error", "the kernel crashed its process", None
        raise CheckerBroken(f"the checker could not start: {err.decode(errors='replace')[-600:]}")


class KernelVerifier(Verifier):
    @dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
    class Config:
        task: str
        entry: dict
        log: str
        speed_weight: float = 0.0

        async def build(self):
            return KernelVerifier(self)

    def __init__(self, config):
        self._config = config

    async def verify(self, messages, environment):
        blocks = BLOCK.findall(last_reply(messages))
        started = time.monotonic()
        stage, detail, speedup = await run_check(max(blocks, key=len), self._config.entry) if blocks else ("no_code", "", None)
        with open(self._config.log, "a") as f:
            f.write(json.dumps({"task": self._config.task, "stage": stage, "detail": detail, "speedup": speedup,
                                "check_s": round(time.monotonic() - started, 1),
                                "code": max(blocks, key=len) if blocks else ""}) + "\n")
        return Score(reward=reward(stage, speedup, self._config.speed_weight),
                     metrics={s: float(stage == s) for s in STAGES} | {"fast": float((speedup or 0) >= 1)})


# ---- the runs ------------------------------------------------------------------
def tasks(entries, log, tokens, speed_weight=0.0):
    return [AgentSession.Config(messages=[{"role": "user", "content": prompt(e["ref"])}],
                                verifier=KernelVerifier.Config(task=n, entry=e, log=log, speed_weight=speed_weight), max_episode_tokens=tokens)
            for n, e in entries.items()]


def add_cut_off(log, names, tries):
    """Looper scores an answer that hits the length limit 0 without calling the checker. They count too."""
    done = collections.Counter(json.loads(line)["task"] for line in open(log)) if os.path.exists(log) else {}
    with open(log, "a") as f:
        for name in names:
            for _ in range(tries - done.get(name, 0)):
                f.write(json.dumps({"task": name, "stage": "cut_off", "detail": "hit the length limit", "speedup": None,
                                    "check_s": None, "code": ""}) + "\n")


def table(log):
    rows = collections.defaultdict(collections.Counter)
    seconds, speeds = [], collections.defaultdict(list)
    for line in open(log):
        row = json.loads(line)
        rows[row["task"]][row["stage"]] += 1
        if row["check_s"] is not None:
            seconds.append(row["check_s"])
        if row["speedup"]:
            speeds[row["task"]].append(row["speedup"])
    print(f"\n{'task':42}" + "".join(f"{s:>10}" for s in COLUMNS) + "   speed vs PyTorch")
    for name, c in sorted(rows.items(), key=lambda r: -r[1]["correct"]):
        print(f"{name:42}" + "".join(f"{c[s] or '.':>10}" for s in COLUMNS)
              + (f"{statistics.median(speeds[name]):17.2f}x" if speeds[name] else ""))
    if seconds:
        print(f"a check took {sum(seconds) / len(seconds):.1f} s on average, waiting for a slot included")
    total = sum(sum(c.values()) for c in rows.values())
    good, fast = sum(c["correct"] for c in rows.values()), sum(x >= 1 for each in speeds.values() for x in each)
    print(f"\n{good}/{total} correct = {100 * good / total:.1f}%   |   correct and at least as fast as PyTorch: {fast}/{total} = {100 * fast / total:.1f}%")


async def main(args):
    from transformers import AutoTokenizer
    from looper_cookbook.message_formatters.models import message_formatter
    from looper_sdk import AdamW, Dapo, Lora, SamplerConfig, SamplingParams, ServiceClient, TrainingConfig

    if not os.environ.get("LOOPER_API_KEY"):
        raise SystemExit("LOOPER_API_KEY is not set")
    test = load_test()
    stage, detail, _ = await run_check(GOOD_RELU, test["19_ReLU"])
    if stage != "correct":
        raise SystemExit(f"the checker fails a kernel known to be right ({stage}: {detail}). Fix that before paying for GPUs.")
    print("checker works: a known good kernel passes")

    formatter = message_formatter(args.model, AutoTokenizer.from_pretrained(args.model), enable_thinking=args.thinking)
    tokens = args.max_turn_tokens + 3072      # KernelBench's prompt has a worked example in it
    log = f"{args.name}_{args.mode}.jsonl"
    if os.path.exists(log):
        os.rename(log, f"{log}.{int(time.time())}.old")
    eval_params = SamplingParams(max_tokens=args.max_turn_tokens, temperature=1.0)
    service_config = ServiceClient.Config(base_url=args.url, project=args.project, display_name=args.name)

    async with await service_config.build() as service:
        if args.mode == "test":
            hidden = tasks(test, log, tokens) * args.tries
            source = args.checkpoint or f"base:{args.model}"
            print(f"starting a sampler for {source}, then {len(hidden)} answers: {len(test)} KernelBench tasks, {args.tries} tries each")
            sampler = await service.create_sampling_client(
                SamplerConfig(checkpoint_name=source, max_seq_len=tokens, max_concurrent_sequences=args.concurrency), timeout_s=20 * 60)
            metrics = await evaluate(hidden, EpisodeSession.Runtime(formatter=formatter, params=eval_params), sampler)
            add_cut_off(log, test, args.tries)
            print(f"\n{args.name}, {source}")
            table(log)
            print(f"answers saved in {log}")
            return metrics

        train = load_train()
        clash = {e["ref"] for e in train.values()} & {e["ref"] for e in test.values()}
        if clash:
            raise SystemExit("a test task is in the training set")
        print(f"{len(train)} training tasks from KernelBook, none from KernelBench")
        dataset = TaskDataset(tasks(train, log, tokens, args.speed_weight), batch_size=args.batch_size, seed=0)
        print("starting the run and its sampler; each can take minutes")
        client = await service.create_training_client(TrainingConfig(
            model=args.model, kind=Lora(rank=32), tokens_per_step=args.batch_size * args.group_size * tokens,
            max_seq_len=tokens, optimizer=AdamW(learning_rate=args.learning_rate, max_grad_norm=1.0)), timeout_s=20 * 60)
        sampler = await client.create_sampling_client(
            max_seq_len=tokens, max_concurrent_sequences=args.concurrency, timeout_s=20 * 60)

        def show(r):
            m = r.metrics
            if "reward" in m:
                print(f"step {r.step}: of finished answers: correct {100 * m['correct']:.0f}%  fast {100 * m['fast']:.0f}%  runs but wrong {100 * m['wrong']:.0f}%  "
                      f"used PyTorch {100 * m['pytorch']:.0f}%  reward {m['reward']:.2f}  wait {m['time/wait_s']:.0f}s  "
                      f"train {m['time/train_s']:.0f}s  stale {m['groups_stale']:.0f}  cut off {100 * m.get('truncated', 0):.0f}%", flush=True)

        try:
            reports = await train_rl_async.train(
                client, sampler, dataset,
                train_rl_async.Config(
                    params=SamplingParams(max_tokens=args.max_turn_tokens, temperature=1.0), group_size=args.group_size,
                    loss=Dapo(), drop_tied_groups=True, save_every=args.save_every, max_policy_lag=1),
                formatter=formatter, steps=args.steps, on_step=show)
        except BaseException:
            print("the run failed: saving what it learned before leaving")
            try:
                name = f"{args.name}-rescue-{uuid4().hex[:6]}"
                await (await client.save_state(name)).result(timeout_s=300)
                print(f"saved {name!r}")
            except Exception as e:
                print(f"could not save: {e}")
            raise
        name = f"{args.name}-{uuid4().hex[:6]}"
        saved = await (await client.save_state(name)).result(timeout_s=300)
        ready = await service.wait_checkpoint(saved.id, timeout_s=15 * 60)
        print(f"checkpoint {ready.state.value}. Test it with:\n  python -u recipe/triton_rl.py test --name after --checkpoint {name}")
        return reports


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("test", "train"))
    p.add_argument("--url", default="https://api.looper.goaly.ai")
    p.add_argument("--project", default="my-first-project")
    p.add_argument("--model", default="Qwen/Qwen3.5-9B")
    p.add_argument("--name", default="triton-rl")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--checkpoint", help="a saved checkpoint to test; the untrained model without it")
    p.add_argument("--tries", type=int, default=8, help="answers per test task")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8, help="tasks per step")
    p.add_argument("--group-size", type=int, default=8, help="answers per task")
    p.add_argument("--speed-weight", type=float, default=0.0, help="extra reward for speed; 0 measures it without rewarding it")
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--max-turn-tokens", type=int, default=8192)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=4e-5)
    return p.parse_args(argv)


if __name__ == "__main__":
    asyncio.run(main(parse()))
