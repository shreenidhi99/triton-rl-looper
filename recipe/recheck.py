"""Marks saved answers again with the current checker. No Looper credits.

    python recipe/recheck.py before_test.jsonl --tries 8
"""
import argparse, asyncio, collections, json, shutil, time

from kernel_tasks import load_test
from triton_rl import add_cut_off, run_check, table


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("--tries", type=int, default=8)
    args = p.parse_args()
    test = load_test()
    rows = [json.loads(line) for line in open(args.log)]
    rows = [r for r in rows if r["stage"] != "cut_off"]
    backup = args.log.replace(".jsonl", f"_marked_{int(time.time())}.jsonl")
    shutil.copy(args.log, backup)
    moved, done = collections.Counter(), 0

    async def again(row):
        nonlocal done
        old, start = row["stage"], time.monotonic()
        if row["code"]:
            row["stage"], row["detail"], row["speedup"] = await run_check(row["code"], test[row["task"]])
            row["check_s"] = time.monotonic() - start
        if old != row["stage"]:
            moved[f"{old} -> {row['stage']}"] += 1
        done += 1
        if done % 20 == 0:
            print(f"{done}/{len(rows)}", flush=True)
    await asyncio.gather(*[again(r) for r in rows])
    with open(args.log, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    add_cut_off(args.log, test, args.tries)
    table(args.log)
    print("\nmarks that changed:", dict(moved.most_common()), "\nold marks kept in", backup)
    print("\nwhy the rest failed:")
    why = collections.Counter((r["stage"], r["detail"][:100].replace("\n", " ")) for r in rows if r["stage"] != "correct")
    for (stage, detail), n in why.most_common(25):
        print(f"{n:4} {stage} | {detail}")


asyncio.run(main())
