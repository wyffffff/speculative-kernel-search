# Speculative Kernel Search (SKS)

Speculative Kernel Search allocates a fixed budget of GPU evaluations. A single proposal can produce a **main implementation** that applies a set of edits and an **executable backup** that retains the proposed core. SKS tests the main implementation first. If it misses its target, the backup can compete for a later evaluation slot.

## Motivation

Two edits can accelerate a kernel together even when the first edit alone slows it down. A greedy search that accepts only immediate improvements can miss that combination. Trying the combination directly creates a different problem. If it fails, its measured runtime tells us little about the performance of a smaller subset. SKS keeps such a subset executable so the search can test it later when it is worth a slot.

[![Edit granularity in existing search trajectories, a rejected intermediate edit, and an untested subset of a composite edit](figures/motivation.png)](figures/motivation.pdf)

*Figure 1. Panel (a) summarizes edit granularity in this study's search traces. Panels (b) and (c) illustrate the two failure modes. Best-of-N appears in the trace analysis. The benchmark authors describe repeated sampling in their KernelBench study.* [Ouyang et al., §5.1.1](https://arxiv.org/html/2502.10517v1#S5.SS1.SSS1)

## Method

[![SKS selects one action and tests Main first. A correct speedup updates the incumbent, and an eligible Backup competes for a later evaluation slot.](figures/method.png)](figures/method.pdf)

1. **Select an action.** Starting from the fastest correct program seen so far, the model proposes two composite edits, a local refinement, and an alternative design. The controller ranks them using predicted gains and observed outcomes. When a proposal can leave a backup, the controller also considers what testing it later could gain over the best direct action. With one slot left, this prospective bonus is zero.
2. **Construct the implementation.** For a composite proposal, the model marks edits as core or extra in a single patch. Applying all edits produces the main program. For example, if the proposal designates `A+C` as the core of `A+B+C`, the controller can reconstruct `A+C` from the same parent. A proposal can also specify replay on an eligible ancestor or omit the backup. Local refinement and alternative design produce a single candidate.
3. **Allocate the next evaluation.** Any correct program that runs faster can become the incumbent. If the main program fails or its speedup over the incumbent is below 1.01×, a distinct, successfully reconstructed backup becomes eligible. Testing it uses one candidate slot and requires no further code-generation call. It competes with fresh proposals, including for the last slot.

## Baselines and attribution

All six baselines use the same KernelBench task interfaces, correctness checks, and GPU timing protocol. The links below identify the search logic used in each case. The benchmark and all external source revisions are pinned in the repository. [KernelBench paper, Ouyang et al. (ICML 2025)](https://proceedings.mlr.press/v267/ouyang25a.html) · [Source manifest](configs/sources.json) · [BibTeX references](references.bib)

| Baseline | Search rule used in this comparison | Reference | Implementation |
| --- | --- | --- | --- |
| Greedy | Generate from the fastest correct incumbent. Replace it only after a strict improvement. | [Russell & Norvig, *Artificial Intelligence: A Modern Approach*, §4.1.1 (hill climbing)](https://aima.cs.berkeley.edu/algorithms.pdf#page=8) | [Local baseline](sks/baselines/greedy.py) |
| GEPA | Reflect on execution traces across tasks and select prompts from a Pareto frontier. | [Agrawal et al., ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html) | [GEPA](https://github.com/gepa-ai/gepa/tree/ce5b0d6e3d6af6c6dbec6de2c54536bbb961d309) · [Adapter](sks/baselines/gepa.py) |
| K-Search | Use a world model to track optimization hypotheses and plan subsequent kernel edits. | [Cao et al., 2026](https://arxiv.org/abs/2602.19128) | [K-Search](https://github.com/caoshiyi/K-Search/tree/53c8fab9a5e8fab2c86610d24fbec5067f90e115) · [Adapter](sks/baselines/ksearch.py) |
| EvoX | Evolve candidate programs and the search strategies that propose them. | [Liu et al., 2026](https://arxiv.org/abs/2602.23413) | [SkyDiscover](https://github.com/skydiscover-ai/skydiscover/tree/0d932b690670a7e544388ad362e9876c8bd256a0) · [Adapter](sks/baselines/evox.py) |
| KernelFoundry | Maintain a quality-diversity archive of kernel implementations and evolve the prompts used to generate candidates. | [Wiedemann et al., ICML 2026](https://proceedings.mlr.press/v306/wiedemann26a.html) | [KernelFoundry](https://github.com/isl-org/kernelfoundry/tree/93ee9227068a9fed379c0e3bff9a7570a87b77db) · [Adapter](sks/baselines/kernelfoundry.py) |
| KernelBand | Select optimization strategies with a hardware-aware multi-armed bandit that uses behavioral clusters and profiling feedback. | [Ran et al., ICML 2026](https://proceedings.mlr.press/v306/ran26b.html) | [KernelBand](https://github.com/TongmingLAIC/KernelBand/tree/89dbcb25a3ead1c527d3726ec5efa86a26d4505c) · [Adapter](sks/baselines/kernelband.py) |

## Code map

| Component | Files |
| --- | --- |
| Action scoring and backup reconstruction | [sks/policy.py](sks/policy.py) |
| SKS search loop and model prompts | [sks/search.py](sks/search.py) · [sks/prompts.py](sks/prompts.py) |
| Shared GPU evaluation and final scoring | [sks/worker.py](sks/worker.py) · [sks/report.py](sks/report.py) |
| Search and scoring cohorts | [configs/cohort.json](configs/cohort.json) |

## Reconstruct a recorded proposal

Run the following from the repository root with Python and Git. The example uses a recorded proposal for KernelBench Level 1 task 44 (1D average pooling) and runs on the CPU without an API key. Open `seed.py`, `main.py`, and `backup.py` in the output directory to compare the original program, the full edit, and its designated core.

```bash
python -m sks fetch --methods sks
python -m sks example --output runs/example
```

## Run the main experiment

The paper configuration uses Linux, an RTX 4090, PyTorch 2.6.0+cu124, Triton 3.2.0, and `gpt-6-luna` with high reasoning effort. The setup script requires Python 3.10, Python 3.12, and the CUDA toolchain. It creates separate environments for GPU evaluation and the evolutionary baselines. KernelBand uses Nsight Compute (`ncu` on `PATH`) for hardware profiling.

```bash
bash scripts/setup.sh
export SKS_GPU_PYTHON="$PWD/.venv-gpu/bin/python"
export SKS_EVO_PYTHON="$PWD/.venv-evo/bin/python"
# Set OPENAI_API_KEY in this shell. For a custom endpoint, also set OPENAI_BASE_URL.
"$SKS_GPU_PYTHON" -m sks run --gpu 0 --output runs/paper
"$SKS_GPU_PYTHON" -m sks finalize --output runs/paper
"$SKS_GPU_PYTHON" -m sks report --output runs/paper
```

The default run searches 60 tasks and scores the 59 tasks in the paper's common comparison. Each method has up to 20 candidate slots per task. Planning and reflection calls are recorded separately. For a two-slot SKS run, add `--methods sks --task L1_44_Average_Pooling_1D.py --slots 2` to the `run` command and use a separate output directory.
