# Learn PAL by rebuilding it

**Pick up at [Session 3](#session-3--finish-the-named-tensor-runtime).** The reliability and gambler's ruin examples already run with Python 3 and NumPy. To start from scratch, try [the first build](#1-rebuild-the-reliability-model) before opening the notebooks.

## The next four days

**Question for a five-minute demo.** When does a compiler avoid storing a whole joint distribution if the very next operation sums out an axis? Use the same transition and inputs for both versions of the benchmark. Keep the public examples and measurements independent of upstream source and private materials.

### Session 3 — Finish the named tensor runtime

Allow 20 minutes on `feat/tensor-runtime`. Keep the existing `State`, `axis`, `add_independent` and prize example in `runtime.py`.

- [ ] **Predict the grids.** Run `python3 -B runtime.py`. The axes are `("bonus", "prize")` and the shape is `(2, 3)`. Draw the prize and bonus values at each of the six positions. Which three cells pay at least two coins?
- [ ] **Type the methods below.** Use the names to find an axis. Explain why removing a variable means changing both the array and the names.
- [ ] **Check the result.** The prize query gives `0.26`. Eliminating bonus recovers `[0.5, 0.3, 0.2]`. Explain why the original distribution comes back.

<details>
<summary>Type along in runtime.py after making your prediction</summary>

Inside `State`, below `add_independent` and above the main block, type these two methods.

```python
    def values(self, name):
        i = self.axis(name)
        shape = [1] * self.mass.ndim
        shape[i] = self.mass.shape[i]
        line = np.arange(shape[i]).reshape(shape)
        return np.broadcast_to(line, self.mass.shape)

    def marginalize(self, name):
        i = self.axis(name)
        names = self.names[:i] + self.names[i + 1:]
        mass = self.mass.sum(axis=i)
        return State(names, np.asarray(mass))
```

For `"prize"`, the line has shape `(1, 3)`. Broadcasting repeats it across the two bonus outcomes. For `"bonus"`, the line has shape `(2, 1)`. The two tuple slices keep everything before and after the removed name. The sum removes the same position in the tensor.

Append this inside the existing main block. Run `python3 -B runtime.py` again.

```python
    prize_values = game.values("prize")
    bonus_values = game.values("bonus")
    total = prize_values + bonus_values
    print(total)
    print(game.mass[total >= 2].sum())

    original = game.marginalize("bonus")
    print(original.names)
    print(original.mass)
```

</details>

**Git checkpoint.** Review `git diff -- runtime.py`, stage that file and use `feat(runtime): add named value grids and marginalization`. Keep this plan in a separate `docs(plan)` commit. Review `git log --oneline main..HEAD` and merge this milestone before starting conditional sampling.

<details>
<summary>Optional follow-up · catch an axis swap with the reliability example</summary>

Use the existing `start` inside the main block. Predict which component occupies the first axis.

```python
    a = start.add_independent("A", [0.2, 0.8])
    ab = a.add_independent("B", [0.4, 0.6])
    print(ab.names, ab.mass)
    keep = (ab.values("A") == 1) | (ab.values("B") == 1)
    kept = State(ab.names, ab.mass * keep)
    evidence = kept.mass.sum()
    print(evidence)
    print(kept.marginalize("B").mass / evidence)
    print(kept.marginalize("A").mass / evidence)
```

New axes go first. In `("B", "A")` order, `ab.mass[0, 1]` is the chance that A works and B fails, or `0.32`. Transpose the table to compare with Session 1. The last three prints should give `0.92`, roughly `[0.1304, 0.8696]` for A and `[0.3478, 0.6522]` for B. Explain which variable each sum eliminates.

</details>

### Day 2 — Learn what an observation changes

- [ ] **60–90 minutes.** In [Project 2](#2-build-a-tensor-runtime), implement conditional sampling, conditioning and posterior normalization. Run the rain and delay example. With axes `("delay", "rain")`, normalize each column over delay. Explain why scaling both wet-weather scores by ten leaves the answer unchanged.
- [ ] **One check.** Predict the two surviving masses, evidence and posterior before printing them. Keep a short example that shows why `add_independent` alone cannot model the dependency.

### Day 3 — Compare two ways to advance a distribution

- [ ] **60–90 minutes.** Start a small NumPy benchmark in `bench.py`. Use the seven-state gambler's ruin example to check the math against `step`. Then use a shared dense column-normalized matrix `T` and a batch of row distributions `prior` of shape `(B, K)`. Compare `(T[None, :, :] * prior[:, None, :]).sum(axis=2)` with `prior @ T.T`. Explain the transpose.
- [ ] Start with `B = 32` and `K = 7, 16, 64`. Match inputs and dtype, compare all output entries, then measure 1 and 100 steps. Predict `B * K * K * itemsize` bytes for a materialized joint. Keep that estimate separate from measured peak memory. Label dense synthetic inputs separately from the two-neighbor betting model.

### Day 4 — Try JAX and explain the result

- [ ] **60–90 minutes.** Port both dense updates to JAX on CPU first. Use [`lax.scan`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html) to carry just the distribution and return `None` for the per-step output. JIT the full run. Follow the [JAX timing guide](https://docs.jax.dev/en/latest/benchmarking.html) to separate transfer, first call and synchronized warm runs. Record the device, dtype, maximum error and median of 20 warm runs using [Project 7](#7-test-one-optimization).
- [ ] **If a GPU is available**, repeat the same cases and inspect a trace for the predicted intermediate. If access or setup takes too long, finish with CPU measurements. Timing alone cannot establish fusion.
- [ ] **Show the work.** Write a short `README.md` with the question, one command to reproduce the experiment, one results table, one limitation and one open question. An informative slowdown is a useful result. Keep the scope to the two updates until a measurement motivates a kernel.

## Longer learning plan

**Finish line.** Take a small probabilistic program, predict what arrays PAL will generate, verify every answer against an independent implementation, and show where one optimization saves memory or time. Bring a five-minute demo and one open question to a research conversation.

| Week | Four sessions of 75–90 minutes | What you can show |
| --- | --- | --- |
| 1 | [Reliability](#1-rebuild-the-reliability-model) × 1 and [a tensor runtime](#2-build-a-tensor-runtime) × 3 | Two ways to get the same answer |
| 2 | [A small compiler](#3-compile-a-small-language) × 4 | One model, two evaluators, a bug your tests catch |
| 3 | [A state estimator](#4-follow-a-hidden-state) × 2 and [a memory pass](#5-shrink-the-largest-tensor) × 2 | A loop with bounded state and a before/after trace |
| 4 | [Real PAL](#6-trace-real-pal) × 1 and [one performance experiment](#7-test-one-optimization) × 3 | A reproducible result and a short research note |

Use these as estimates. Split a session if needed. Move on when you can pass the check and explain **why** it works. The workbook numbers refer to `pal_interactive_workbook_v2.ipynb`. The draft is your local copy of *Tensorizing Probabilistic Programs for Accelerated Exact Inference*.

**How to redo an exercise.** Write the axis names, shape and total mass you expect before running anything. Implement it from a blank file, then open the matching workbook exercise. Two days later, rebuild the hardest function in a scratch file with different input sizes. A week later, break it on purpose and make sure a test catches you. Commit the test with the working version.

## 1. Rebuild the reliability model

Two independent components A and B work with probabilities 0.8 and 0.6. The system succeeds if **at least one** works. Given success, how likely is each component to be working?

- [ ] **First 10 minutes.** Draw all four outcomes. Use 0 for failed and 1 for working. Cross out the impossible outcome. Predict how learning about B changes your belief about A once you know the system works.
- [ ] **Next 20.** Write `enumerate_system(pa, pb, rule)` with two loops. Then write `tensor_system(pa, pb, rule)` independently using NumPy, with A on rows and B on columns. Each takes `"or"` or `"xor"` and returns three numbers in order — probability of success, then the probabilities that A and B work given success.
- [ ] **Last 15.** Run the check below from the repo root. For XOR, success requires exactly one working component. Explain why A and B were independent before the observation and become dependent after it.

<details>
<summary>Run after predicting both answers</summary>

```bash
python3 - <<'PY'
from reliability import enumerate_system, tensor_system
from numpy.testing import assert_allclose

for solve in (enumerate_system, tensor_system):
    assert_allclose(solve(.8, .6, "or"),  [.92, 20/23, 15/23])
    assert_allclose(solve(.8, .6, "xor"), [.44, 8/11, 3/11])
    assert_allclose(solve(.6, .8, "or"),  [.92, 15/23, 20/23])
print("Both implementations passed all three cases.")
PY
```

If only the swapped case fails, label each axis before every sum. If both posteriors look plausible but success has probability 1, check when you normalized.

</details>

**Look back** at the final mini-project in `pal_ramp_hours_1_2.ipynb` and workbook exercises 1–6. Use the six-hour notebook’s Parts II–IV only for operations you had to look up.

## 2. Build a tensor runtime

In `runtime.py`, pair an array of unnormalized mass with an ordered tuple of variable names. One finite variable occupies one axis. One complete assignment chooses one entry. That entry gives the mass still consistent with the evidence. **Start with scalar mass 1 and no axes.**

- [ ] **Session 1.** Make a value grid for a named variable using `arange`, reshape and broadcasting. Use the draft's convention of prepending new axes. Sampling A then B gives `(B, A)`, so align the names before comparing to Project 1. Test a 2 × 3 case and a 2 × 2 case with unequal probabilities.
- [ ] **Session 2.** Implement `sample`, `condition`, `marginalize` and `posterior`. Normalize sample scores over the new axes separately for each old assignment, then multiply by prior mass. Conditioning masks entries. Marginalizing sums out one named axis. Normalize for a posterior only when the surviving total is positive.
- [ ] **Session 3.** Rebuild the delay example. Rain has probability 0.1. Delay has probability 0.7 in rain and 0.3 in dry weather. Observe delay, then remove its axis. Check the two remaining masses before computing the probability of rain. Repeat with both scores for the wet case multiplied by 10. Why should the answer stay fixed? Try a zero-score row and an impossible observation.

<details>
<summary>Check the evidence and two different zero cases</summary>

Dry and wet retain `[0.27, 0.07]`. Evidence is 0.34 and the posterior rain probability is 7/34. Multiplying one conditional row by a positive constant cancels during local normalization.

Give the wet case two zero scores instead. For this runtime, give that row zero mass. A masked-out row must leave the other rows finite. A reachable zero row drops its incoming mass. Separately, if **all** evidence is impossible, return evidence 0 and raise a clear error on a posterior request. Test each case.

</details>

**Read after building** — draft §§2, 4 and 7, especially Figure 8(a). Redo workbook exercises 7–9 and 17–18. Use `pal_quick_reference.md` to check your explanation.

## 3. Compile a small language

Think back to your C++ autodiff project. There, you could follow an operation through a computation graph and ask where its gradient went. Here, follow a variable through the program and ask which axis holds it, what each entry means and when the axis can disappear. Make the program itself a list of instructions so you can run it two ways.

- [ ] **Session 1 · `ir.py`.** Represent constants, variable reads, comparisons, sampling, conditions, marginalization and return with Python dataclasses. Write the delay model as a list of these instructions. A Python parser can wait.
- [ ] **Session 2 · `reference.py`.** Generalize the two loops into an interpreter over a dictionary from assignments to masses. Use small rational weights with `fractions.Fraction`. Keep this path independent of NumPy and the runtime. Accumulate mass when different assignments collapse to the same output.
- [ ] **Session 3 · `compiler.py`.** Walk the instructions once to produce a reusable sequence of array operations. Resolve names to axes, record shapes, and arrange results in return order. Print the operation trace. Run the same compiled delay model with two different priors.
- [ ] **Session 4.** Add deterministic XOR using one-hot scores and rerun Project 1. Add `If` by splitting mass with complementary masks, applying each branch, aligning output axes and adding. Reproduce Figure 8(b). Check that the merged mass is 0.75 and the posterior for the binary output is `[0.7, 0.3]`. Explain how normalizing inside either branch can erase its weight.

**Pass when** `python3 -m unittest discover -s tests` compares every named output entry and the evidence for 30 small, seeded programs. Include equal-sized axes, reversed returns and a masked zero row. Deliberately swap two equal-sized axes. Keep a minimal failing example as a regression test and fix the swap.

**Read after building** — workbook exercises 10–11 and 19, draft §§5–8. Explain why the right shape and total mass alone cannot establish compiler correctness.

## 4. Follow a hidden state

Build `chain.py` for a two-state machine. Start in state 0. The transition matrix has **next states on rows** and **current states on columns**.

```text
T = [[0.9, 0.3],
     [0.1, 0.7]]
```

- [ ] **Session 1.** Add bounded repetition. Compare an explicit loop, repeated matrix multiplication and your compiled step for 0, 1, 2 and 20 transitions. Draw the temporary `(next, current)` tensor. Point to the exact operation that makes it safe to forget the old state.
- [ ] **Session 2.** After each transition a sensor reports 1 with probability 0.2 in state 0 and 0.9 in state 1. Observe `[1, 0, 1]`. Enumerate all eight paths, then solve it carrying just the current two masses. Change the order of observation and transition and explain the difference.

<details>
<summary>Check your loop and sensor model</summary>

Without observations, step 2 gives `[0.84, 0.16]` and step 20 gives approximately `[0.75000914, 0.24999086]`. With the three observations, the final masses are `[0.027702, 0.018711]`. They sum to 0.046413. The posterior probability of state 1 is about 0.40314136.

</details>

**Redo** workbook exercise 12 and draw Figure 8(c) from memory. As a stretch, run a long observation sequence and track log scale to preserve the evidence when ordinary probabilities underflow.

## 5. Shrink the largest tensor

**How much memory can you save without changing a single probability?** Work through workbook exercises 13–16 and draft §§7 and 11 alongside this experiment.

- [ ] **Session 1 · `liveness.py`.** Start with a straight-line program over binary variables. Sample X, sample Y from X, sample Z from Y, observe Z = 1, sample W from X, return W. Use a fair X and the transition table from Project 4 for each dependency. Mark each last use on paper. Walk the program backward from the returned variables and insert a sum immediately after each last use. Explain why X must survive the observation.
- [ ] **Session 2 · `memory.py`.** Run once with all sums deferred until return and once with your pass. At each instruction log live names, shape, entries and bytes. Count the newly expanded joint before reducing it. Compare every output mass. Then compare XOR of all input bits at once with a running parity bit. Run small sizes and predict the cost for 24 bits on paper.

<details>
<summary>Check last uses and storage estimates</summary>

Y dies after sampling Z, Z after the observation, and X after sampling W. Keep W. With a dense joint and this order the largest joint goes from 16 entries to 8. Evidence is 0.34. Before sampling W the masses for X are `[0.08, 0.26]`. The final masses for W are `[0.15, 0.19]`.

The 24-bit input joint alone has 16,777,216 entries, or 128 MiB in float64. Running parity carries two entries between steps. Include temporary arrays when estimating the peak. A largest-array estimate and an observed process or device memory peak measure different things.

</details>

## 6. Trace real PAL

Open the **separate Waterloo PAL checkout** or its GitLab browser view. Use the README for your revision. These landmarks correspond to `pal-dev` at `8d9dce16`. Keep the draft, correspondence, upstream source and generated code outside this repo.

- [ ] Rebuild gambler's ruin in your own runtime. Start at 3 coins, win one with probability 0.45 and lose one otherwise. States 0 and 6 are absorbing. After 20 steps, check that the probabilities at 0 and 6 round to 0.602 and 0.330. Where is the remaining mass?
- [ ] Compare with `examples/gamblers_ruin.py`. Trace `front_end` in `pal/src/main.py`, the last-use pass in `eager.py`, then `compile_sample`, `compile_if_then_else` and `compile_kills` in `compile.py`. Follow the result into `pal/query.py`. Explain how the returned array and log scale together represent unnormalized mass.
- [ ] If the upstream environment is ready, run the commands below there. Keep reordering fixed so you isolate early marginalization. Otherwise trace the source in the browser and run the comparison on Project 5. Mark which findings you measured.

```bash
python examples/gamblers_ruin.py --numpy --no-reorder --lva --print-parsed --print-compiled --print-static-ndim-peak
python examples/gamblers_ruin.py --numpy --no-reorder --no-lva --print-static-ndim-peak
```

**Revisit the 0/0 question.** The draft gives zero mass in the formal rule and mentions NaN in an earlier implementation. The revision above documents zero-mass rows and provides `--print-zero-mass`. Predict which Project 2 cases should report lost mass. Compare that behavior with a strict version that raises on any zero denominator. Would strict checking reject a program solely because an unreachable branch was evaluated? Write down a minimal example.

## 7. Test one optimization

**Hypothesis.** A batch of hidden-state updates can use less temporary storage if you combine multiplication and summation. First try to disprove it on the CPU. A compiler may already fuse the operations.

- [ ] **Session 1 · `bench.py`.** Generalize Project 4 to B independent rows of K state probabilities, with a shared column-normalized transition matrix. Compare explicit broadcast multiplication and summation over the previous state with `prior @ T.T`. Start with B = 32 and K = 2, 16, 64. Use identical seeded inputs, dtype and observations. Check the full output and evidence against the original small model before timing. Predict the size of the `(B, K, K)` intermediate.
- [ ] **Session 2.** Measure one step and 100 repeated steps. For NumPy record 20 warm runs and report the median. If JAX is available, port the loop to [`lax.scan`](https://docs.jax.dev/en/latest/_autosummary/jax.lax.scan.html) with a fixed carry shape and dtype. Separate transfers, first call including compilation, and warm calls. [Wait for each result](https://docs.jax.dev/en/latest/benchmarking.html) with `.block_until_ready()` before stopping its timer.
- [ ] **Session 3.** Use a [JAX trace](https://docs.jax.dev/en/latest/profiling.html) on an available accelerator, or profile your NumPy version locally. Identify one expensive operation. If a GPU trace shows a large intermediate or repeated launches, sketch a specialized kernel and specify what it would avoid. If the library already handles it efficiently, explain the evidence and pick the next bottleneck.

Save a row per run configuration in `results.csv`. Use the same dtype across implementations. Label estimated bytes separately from measured peak memory and leave unavailable measurements blank.

```text
revision,device,backend,dtype,B,K,steps,variant,cold_ms,warm_median_ms,estimated_bytes,measured_peak_bytes,max_abs_error
```

## Finish with a five-minute demo

- [ ] **One minute.** Draw the mapping from a program variable to an axis and from an assignment to an entry. Explain why exact inference still has rounding error.
- [ ] **Two minutes.** Run the branch or sensor model both ways. Show the test that caught a real mistake, then trace one axis through the compiler until it disappears.
- [ ] **Two minutes.** Show one table from `results.csv`. In `findings.md`, state the prediction, observation, strongest alternative explanation and next experiment. A well-explained slowdown counts.

**Final redo, one week later.** Without opening the code, implement a three-state version with a missing sensor reading. Predict whether skipping the observation changes total mass at that step. Check it against enumeration, then use the final mastery questions in `pal_interactive_workbook_v2.ipynb` to find any gap.

**Next readings.** After PAL, take the gambler's ruin model to *On Iteration in Discrete Probabilistic Programming*. What changes if you run until absorption? Then read *Exact Recursive Probabilistic Programming* (PERPL) and sketch a recursive model that a fixed iteration count cannot express exactly.
