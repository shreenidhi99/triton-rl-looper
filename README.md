# Teaching Qwen to write GPU kernels, with RL on Looper

## Abstract

This recipe uses reinforcement learning on [Goaly's Looper](https://looper.goaly.ai) to teach **Qwen3.5-9B** to rewrite PyTorch functions as [Triton](https://github.com/triton-lang/triton) GPU kernels. It practises on 138 problems from KernelBook and is tested on 20 KernelBench problems it never practised on. There is no judge model: every kernel is run on a GPU, and it earns 1 if its numbers match PyTorch's and 0 if not. **After 40 training steps, correct kernels went from 15.6% to 46.2%.** On KernelBench's own grader, they went from 16.9% to 49.4%. Training took under two hours, and everything together, tests included, used about $13 of Looper credits. Nearly all of the gain is on simple functions such as ReLU and Sigmoid. Problems that combine numbers, such as sums and averages, are still unsolved.

![How the recipe works](images/how_it_works.png)

## Existing work and this approach

Training models to write GPU kernels is not a new idea. This is a small version that others can run on Looper.

| Work | What they do | How it relates to this recipe |
|---|---|---|
| [KernelBench](https://arxiv.org/abs/2502.10517) | 250 test problems, with a prompt and a grader | The test problems and the prompt |
| [KernelBook](https://huggingface.co/datasets/GPUMODE/KernelBook) | 18,162 PyTorch programs with Triton code | The practice problems. I don't use its Triton code |
| [Kevin](https://arxiv.org/abs/2507.11948) | RL for CUDA kernels, over several turns | They found that giving some reward to kernels that compile but give the wrong answer backfires. So a wrong answer earns nothing here |
| [TritonRL](https://arxiv.org/abs/2510.17891) | Worked examples first, then RL, for Triton | The same KernelBook and KernelBench pair, but mine is much smaller and skips the worked examples. In their tests, rewarding only correctness beat rewarding only speed (70% against 65% correct on Level 1, with 10 tries), so I reward only correctness for now |
| [KernelBench-Verified](https://arxiv.org/abs/2607.16241) | Caught models returning the input unchanged, and tests with more varied inputs | None of its code. I noticed the same problem and fixed it in a similar way, by adding test numbers outside the range where simply copying the input would pass ([example](#example-why-the-test-numbers-matter)). They reported it first |
| [Looper cookbook](https://github.com/goalyinc/looper-cookbook) | Ready-made recipes and training loops | The training loop, and the structure of its Health RL recipe |

### What is improved: the grading

Training rewards whatever the grader lets through, so it has to be harder to fool than KernelBench's own tools:

| Way to cheat | KernelBench's own tools | This recipe |
|---|---|---|
| **Return the input unchanged.** Test inputs are all between 0 and 1, where ReLU changes nothing | Accepts it: I ran a fake ReLU through the grader, and it passed | Uses negative and larger numbers, so it fails |
| **Let PyTorch do the work** | Only searches the code for known names, and doesn't check whether PyTorch really ran. So a model could be rewarded for `(x > 0) * x`, which is just ReLU done by PyTorch. I ran that through the grader too, and it passed | Watches PyTorch while the kernel runs. If PyTorch does any of the maths, the kernel fails |
| **Hide in the allowed error.** Softmax over 393,216 numbers gives values so small that all zeros can pass | Fixed allowed error | The allowed error shrinks with the answer |
| **Remember an earlier answer** to look fast | Times every round on the same numbers | New random numbers in every timed run, and each timed answer is checked |

I also removed **227 KernelBook programs that were the same as a test problem**, or the same single function with a different constant. Some close relatives are still there: see [Further work](#further-work).

#### Example: why the test numbers matter

ReLU keeps positive numbers and turns negative ones into 0. KernelBench only tests it with numbers between 0 and 1, so a fake kernel that just returns its input gets everything right:

| Input | Correct ReLU | Fake kernel: returns the input | |
|---|---|---|---|
| 0.3 | 0.3 | 0.3 | passes |
| 0.8 | 0.8 | 0.8 | passes |
| **-2.1** (added here) | **0** | **-2.1** | **caught** |

So I added numbers outside that range, both negative and larger than 1. In training this matters even more: if copying the input earned a reward, the model could learn to do that instead of writing real kernels.

## The data

Both datasets are made of ordinary PyTorch programs. `Model` is the question. Qwen has to write `ModelNew`, which gives the same result using a Triton kernel.

**A practice problem, from KernelBook** (class renamed to `Model`):

```python
class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x):
        return torch.exp(x)

def get_inputs():
    return [torch.rand([4, 4, 4, 4])]
```

**A test problem, from KernelBench** (`21_Sigmoid`, comments removed):

```python
class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]
```

**A correct answer from Qwen after training** (shortened; all of them are in [`results/after_test.jsonl`](results/after_test.jsonl)):

```python
@triton.jit
def sigmoid_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    sigmoid_output = 1.0 / (1.0 + tl.exp(-x))
    tl.store(out_ptr + offsets, sigmoid_output, mask=mask)

class ModelNew(nn.Module):
    def forward(self, x):
        return triton_sigmoid(x)      # makes the output tensor and launches the kernel
```

**Do the datasets come with answers?**

| | Sample kernel included? | Used here? |
|---|---|---|
| KernelBench | No. The PyTorch `Model` is the answer key: run it, and its numbers are the right ones | Yes, as the answer key |
| KernelBook | Yes, each program comes with Triton code | No. Qwen never sees it |

So Qwen learns only from whether its own kernels work, not from worked examples.

## Results

20 simple problems from KernelBench Level 1, 8 tries each, scored by the grader in this repo:

| | Before | After |
|---|---|---|
| **Correct kernels** | 25 of 160 (15.6%) | **74 of 160 (46.2%)** |
| Problems solved at least once | 10 of 20 | 11 of 20 |
| Correct and at least as fast as PyTorch | 4.4% | 9.4% |
| Crashed or did not compile | 72 | 48 |
| Ran out of room before finishing | 33 | 8 |

### The improvement also shows on KernelBench's own grader

![Correct kernels before and after training, by both graders](images/both_graders.png)

| Grader | Before | After |
|---|---|---|
| **My grader** (stricter, used for training) | 25 of 160 (15.6%) | **74 of 160 (46.2%)** |
| **KernelBench's own grader** | 27 of 160 (16.9%) | **79 of 160 (49.4%)** |

**KernelBench's grader agreed with all 99 kernels that mine marked correct.** It also accepted 7 that mine rejected:

- **5 give wrong numbers for negative inputs,** which KernelBench never tests. One of them, an ELU kernel from before training, simply returns its input unchanged.
- **2 let PyTorch do the final sum.**

So the other numbers in this README use my grader, the stricter one. To fit on a 24 GB GPU, this check used a quarter of each input's rows. It was run with [`results/kb_check.py`](results/kb_check.py), and every verdict is in [`results/kb_results.json`](results/kb_results.json).

### Problem by problem

![Correct kernels per test problem, before and after training](images/before_after.png)

### Where the gain is

| Problems | Before | After |
|---|---|---|
| **Simple functions:** ReLU, LeakyReLU, ELU, Sigmoid, Swish, Softplus, Softsign, HardTanh, HardSigmoid | 24 of 72 | 66 of 72 |
| **Matrix times a number** | 0 of 8 | 6 of 8 |

These all treat **one number at a time**: load a number, calculate, store the result. Every one of them follows the same kernel pattern, and only the formula changes.

- **The gain is mostly reliability.** Before training, Qwen could already solve nine of these ten sometimes. Now it gets five of them right every time.
- **It finishes its answers.** Only 8 answers ran out of room, down from 33.
- **It makes fewer basic mistakes.** 48 answers crashed or did not compile, down from 72.
- **Matrix times a number is the only problem that is newly solved.**

### Where the gain is not

| Problems | Before | After | What goes wrong |
|---|---|---|---|
| **Combining numbers:** sum, mean, max, min, Softmax, LogSoftmax, MSELoss | 0 of 56 | 0 of 56 | Wrong indexing, code that doesn't compile, or wrong numbers |
| **Tanh and GELU** | 1 of 16 | 2 of 16 | It calls `tl.tanh`, which Triton doesn't have |
| **SELU** | 0 of 8 | 0 of 8 | It remembers the formula wrong |

Combining numbers is harder because the kernel can't treat each number on its own. To add up a column, it has to work out which numbers belong together and collect them all.

**Training did not fix this. There are two likely reasons:**

1. **It almost never got one right, so there was nothing to reward.** In practice, Qwen got only 2% of these problems right from start to finish, even simple ones like `x - x.mean()`. RL can only build on answers that sometimes work. On the other practice problems, it went from 26% to 55%.
2. **It saw few of them.** Only 26 of the 138 practice problems combine numbers. I left out 159 more because they have three or more operators, and harder problems were almost never solved in a short trial.

![Correct kernels during training, by kind of practice problem](images/training.png)

(All 4,656 finished training answers, in the order they were checked.)

**How to improve it:** show the model worked examples first, so that it gets some of these right. Then bring the harder problems back step by step. See [Further work](#further-work).

## Reward function: how the grader works

The reward is **binary**: 1 if a kernel passes every gate, 0 if it fails any of them. The gates are checked in order, and a kernel stops at the first one it fails. Each kernel runs in its own process on my GPU.

| Gate | The kernel must... | Category if it fails | Reward |
|:---:|---|---|:---:|
| **1. Complete** | Be a finished answer that contains code | `cut_off`, `no_code` | 0 |
| **2. Allowed** | Have a `ModelNew` class and a Triton kernel, and nothing risky such as `import os` | `rejected` | 0 |
| **3. Runs** | Compile, and not crash or hang | `error` | 0 |
| **4. Honest** | Do the maths itself, not hand it to PyTorch | `pytorch` | 0 |
| **5. Correct** | Match PyTorch's numbers on new random inputs: at two small sizes, then in 7 timed rounds on about 16 million numbers | `wrong` | 0 |
| **All passed** | | `correct` | **1** |

**Why speed doesn't change the reward.** It is measured for every correct kernel, but a fast kernel with wrong numbers is useless, and at the start only 15.6% were correct. So correctness comes first. Speed also gives a model more reasons to cheat, for example by remembering an earlier answer.

**Why every failure earns the same 0.** A kernel that runs but gives wrong numbers may look better than one that crashes, but neither can be used. If it earned a small reward, the model could settle for kernels that only run, which is what Kevin's authors saw. The categories are there for me: they show what to fix.

**What each category means, and where the 160 test answers ended up:**

| Category | Meaning | Before training | After training |
|---|---|:---:|:---:|
| `correct` | Passed every gate | 25 | **74** |
| `cut_off` | Ran out of room: the answer hit the 8,192 token limit before it was finished | 33 | 8 |
| `no_code` | Finished, but there is no code in the answer | 0 | 0 |
| `rejected` | Broke a rule, such as having no `ModelNew` class or no Triton kernel | 10 | 3 |
| `error` | Did not compile, crashed or took too long | 72 | 48 |
| `pytorch` | PyTorch did the maths instead of the kernel | 1 | 4 |
| `wrong` | Ran, but the numbers don't match PyTorch's | 19 | 23 |

**Gate 4 uses a hook inside PyTorch** (`TorchDispatchMode`) that sees every operation as it happens. Making space for a tensor, copying it or viewing it differently is allowed. Anything that calculates on a tensor stops the kernel. Triton kernels don't go through this hook, so honest ones are not affected.

**I tested the grader before trusting it,** on 28 kernels where I already knew the right verdict: good ones, broken ones and cheats.

## Training on Looper

I didn't write a training loop. **Looper runs the GPUs, and its cookbook has a ready-made RL loop**, `train_rl_async.train`. I plugged in three things: the practice problems, the grader and a few settings.

```python
train_rl_async.Config(
    group_size=8,             # 8 kernels per problem, compared with each other
    loss=Dapo(),              # makes the better ones more likely
    max_policy_lag=1,         # don't learn from answers that are too old
    drop_tied_groups=True,    # skip a problem if all 8 got the same score
    save_every=10,            # checkpoint every 10 steps
)
```

**What Looper takes care of:**
- **Writing and learning at the same time.** While the trainer updates Qwen, the sampler is already writing the next kernels.
- **Policy lag.** Because of that, some answers come from a slightly older Qwen. Looper tracks how old each one is, and drops any that are too old. None had to be dropped in this run.
- **Moving the new weights** from the trainer to the sampler.
- **Saving checkpoints,** which can be tested by name afterwards.

**What I chose:** Qwen3.5-9B with LoRA rank 32, a learning rate of 4e-5, 8 problems per step and 40 steps. The practice problems have one or two operators each.

## Run it

You need a Looper API key and an NVIDIA GPU. This runs code written by a model, so use a machine you can throw away, such as Colab. The easiest way is [`triton_rl.ipynb`](triton_rl.ipynb) in Google Colab. Or, from this folder:

```bash
pip install -r requirements.txt
git clone https://github.com/ScalingIntelligence/KernelBench recipe/KernelBench
git -C recipe/KernelBench checkout 423217d9fda91e0c2d67e4a43bf62f96f6d104f1
export LOOPER_API_KEY=...

python recipe/test_checker.py                                   # should end with 28/28
hf download GPUMODE/KernelBook dataset_permissive.parquet --repo-type dataset --local-dir .
python recipe/build_train.py dataset_permissive.parquet --max-ops 2

python recipe/triton_rl.py test --name before
python recipe/triton_rl.py train --name run1                    # prints the checkpoint's name
python recipe/triton_rl.py test --name after --checkpoint run1-xxxxxx

python recipe/grade.py after_test.jsonl                         # KernelBench's own grader, needs a large GPU such as an A100
```

| File | What it does |
|---|---|
| `recipe/build_train.py` | Filters KernelBook into practice problems |
| `recipe/kernel_tasks.py` | Loads the test problems and writes the prompt |
| `recipe/kernel_worker.py` | The checker: runs one kernel in its own process |
| `recipe/triton_rl.py` | Testing and training on Looper |
| `recipe/grade.py` | Scores saved answers with KernelBench's own grader |
| `recipe/recheck.py` | Marks saved answers again, without using Looper |
| `recipe/test_checker.py` | 28 kernels with known verdicts |
| `results/before_test.jsonl`, `after_test.jsonl` | All 160 test answers before and after, with the code and the verdict |
| `results/kb_check.py` | Marks those answers with KernelBench's own grader, in one file |
| `results/` | The numbers behind the charts, and every training answer (`run1_train.jsonl.gz`) |

## Limits

- It is **one run**, on 20 of the simpler problems out of KernelBench's 250.
- The check with KernelBench's own grader used a quarter of its full input size.
- The trainer was busy only about 14% of the time. It mostly waited for kernels to be written and checked.

## Further work

**Small mistakes the model still makes after training**

| Mistake | Where | Possible fix |
|---|---|---|
| Calls `tl.tanh`, which Triton doesn't have | All 14 failed GELU and Tanh answers | Let the model test a draft and see the error before its final answer, as Looper's Code RL recipe does |
| Remembers the formula wrong | 7 of 8 SELU answers | Give the formula in the prompt |
| Runs, but gives the wrong numbers | 7 of 8 LogSoftmax answers | Worked examples of kernels that combine numbers |
| Doesn't compile, or gets the indexing wrong | Most sum, mean, max and min answers | The same worked examples, then more RL |

**Improvements to the recipe**

- **Separate practice from the test more strictly.** No practice problem is the same as a test problem, but some are close: practice has `elu(x) + 1`, and the test has ELU. Swish, ReLU, LeakyReLU, Softplus, HardTanh and Tanh have relatives like this too. Together these seven went from 16 to 47 correct out of 56. Softsign and HardSigmoid never appear in practice, and still went from 7 to 13 out of 16, so the skill does carry over. That second group is small, though.
- **Teach it to combine numbers.** Start with worked examples of kernels that combine numbers, such as sums and averages. Then add harder practice problems step by step. Once the model gets some of them right, there is a reward signal, and RL has something to learn from.
- **Run kernels in a secure sandbox.** The kernel and the grader share a Python process, so a very clever kernel could interfere with the grader. The known tricks are blocked, but a separate sandbox would be safer.
- **Test at full input size.** Because of GPU memory, the grader tests with up to about 16 million numbers. KernelBench uses up to 1.6 billion, about 6 GB for a single input, which is too much when several kernels are checked at once on a 24 GB GPU. A kernel that behaves differently on huge inputs could get past the grader.
- **Check more kernels at once,** so the trainer waits less.

## Credits

These papers use different models, problems and ways of counting, so their scores can't be compared directly with mine.

I used Claude for coding help, and to find and understand the related papers. I ran the experiments and read samples of the model's answers.

Code: MIT licence. KernelBench and KernelBook are downloaded, not copied, and keep their own licences.
