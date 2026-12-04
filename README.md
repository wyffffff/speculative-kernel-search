# SKS: Speculative Kernel Search with Budget-Aware Backup Selection

**Yifan Wu** · [Paper (PDF)](paper/SKS-preprint.pdf) · [LaTeX source (ZIP)](paper/SKS-arXiv-source.zip)

Speculative Kernel Search (SKS) optimizes GPU kernels under a limited number of candidate evaluations. A single generation call can produce a complete implementation (**Main**) and identify a core set of edits from which SKS reconstructs an independently testable **Backup**. SKS evaluates Main first. When choosing a composite proposal, the controller accounts for both Main's expected gain and the value of having the Backup available for a later slot.

## Motivation

A search that accepts only immediate speedups can discard an edit before a later edit makes it useful. Testing several edits together captures their joint effect, but the combined timing can hide a useful subset. In a KernelFoundry trace on KernelBench L2-58, increasing both the spatial tile size and the warp count raised latency from **1.748 ms** to **1.778 ms**. Increasing only the tile size reduced latency to **1.168 ms**, a **1.50×** speedup over the parent and **1.52×** over the full composite.

[![Edit granularity across seven methods, two limits of edit-by-edit and composite search, and the KernelFoundry L2-58 example](figures/motivation.png)](figures/motivation.pdf)

*Figure 1. The edit-granularity analysis covers 7,628 parent–candidate pairs across seven methods and baselines, including Best-of-N. The right panel shows the tile-only subset in the KernelFoundry trace.* [KernelBench's Best-of-N protocol, §5.1.1](https://arxiv.org/html/2502.10517v1#S5.SS1.SSS1)

## Method

[![The SKS search loop, from action selection and the Main test to Backup admission and competition for a later evaluation slot](figures/method.png)](figures/method.pdf)

1. **Choose an action.** The controller compares composite proposals, a local refinement of the current design, an architectural alternative, and eligible stored backups. Before generating a composite, it estimates what the prospective Backup could add over direct refinement or architectural exploration if Main misses its target. This bonus is zero when only one slot remains.
2. **Construct Main and Backup.** In the Figure 2 example, edit `A` changes the spatial tile size and `B` changes the warp count. One model response tags `A` as core and `B` as extra. Replaying `A+B` on the parent produces Main. Replaying `A` alone on that same parent produces Backup. A designated core can also contain several mutually dependent edits.
3. **Test Main and decide what to keep.** A correct Main that beats the incumbent becomes the new incumbent. If Main fails validation or falls below the admission threshold, a successfully reconstructed, distinct, untested Backup becomes eligible for a later slot. Both outcomes can occur when Main improves by less than the threshold. Testing a stored Backup consumes a candidate slot and reuses its saved code.

## Results

Table 1 of the paper compares seven methods on the same **59 KernelBench tasks** with at most **20 candidate slots per task**. Speedups are relative to PyTorch eager on an NVIDIA RTX 4090.

| Method | Geometric mean speedup | Tasks reaching ≥1.05× |
| --- | ---: | ---: |
| **SKS** | **2.196×** | **37/59** |
| Greedy Search | 2.136× | 29/59 |
| GEPA | 2.133× | 24/59 |
| K-Search | 2.009× | 29/59 |
| EvoX | 2.000× | 25/59 |
| KernelFoundry | 1.871× | 21/59 |
| KernelBand | 1.811× | 25/59 |

Greedy Search had the highest geometric mean speedup on the Level 2 subset (**3.113×**). Across all tasks, SKS tested **133 backups**. Of these, 75 passed correctness checks and 11 improved the fastest correct kernel found so far. Four tasks first reached the 1.05× target through a Backup.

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
