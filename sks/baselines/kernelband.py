"""Hardware masking, NCU profiling, behavioral clustering and bandit selection via OptimAgent."""
from pathlib import Path
from types import SimpleNamespace
from sks import gpu
from sks.common import ModelLimit, ROOT, read, sha, write


def profile_candidate(s, name, source, iteration):
    from kernelband.pruning.ncu_profiler import NCUProfilingResult

    obs = gpu.batch(
        s.cfg,
        s.rows[name],
        [(source, {"action": "profile", "iteration": 0})],
        s.run / "profiles" / sha(source),
    )[0]
    return NCUProfilingResult(**obs["profile"]) if obs.get("profile") else None


def run(s, name):
    import sys
    import yaml

    repo = Path(s.cfg["upstream"]) / "kernelband"
    sys.path.insert(0, str(repo))
    from kernelband.agents.optim_agent import OptimAgent
    from kernelband.dataloaders.problem_state import ProblemState
    from kernelband.dataloaders.tritonbench import TritonBench

    d = s.workspace
    task = s.tasks[name]
    src = task["source"]

    class Dataset:
        calculate = TritonBench.calculate
        gpu_peak_bandwidth = gpu_peak_tflops = None
        py_folder = str(d)
        perf_ref_folder = str(d / "ref")
        problem_states = [ProblemState(filename=name, label=src, instruction=task["instruction"])]

        def __len__(self):
            return 1

        def test_opt_correctness(self, code, filename, tmp_dir, exe_dir):
            r = s.measure(name, code)
            if r["correct"]:
                write(Path(exe_dir) / "timing.json", read(r["performance_json"]))
            return (
                r["pass_call"] or r["correct"],
                r["correct"],
                "",
                r["feedback"],
                "",
                r["feedback"],
                {},
            )

        def write_perf_file(self, input_folder_path, results_path, tmp_dir):
            write(
                Path(results_path) / (name[:-3] + ".json"),
                read(Path(input_folder_path) / "timing.json"),
            )

        def run_perf_scripts(self, **kwargs):
            pass

        def write_file(self, path, **kwargs):
            write(Path(path), {"task": name, "observed": s.count(name)})

    class Model:
        def generate(self, messages, **kw):
            return s.call(
                name, "generation" if kw.get("max_tokens") == 16384 else "reflection", messages
            )

    conf = yaml.safe_load((ROOT / "configs/kernelband.yaml").read_text())
    corpus = repo / "data/TritonBench/corpus/train_crawl.json"
    if not corpus.exists():
        corpus = repo / "data/TritonBench/data/train_crawl.json"
    if not corpus.is_file():
        raise FileNotFoundError(corpus)
    # Hardware properties are read once, from a real leased GPU during the original preflight.
    class BenchAgent(OptimAgent):
        def _get_hardware_info(self, gpu_id=0):
            return gpu.batch(s.cfg, s.rows[name], [(src, {"action": "hardware"})], d / "hardware")[
                0
            ]

    ds = Dataset()
    write(Path(ds.perf_ref_folder) / (name[:-3] + ".json"), [{"ms": s.seed(name)["ms"]}])
    config = {**conf["mab_config"], "ncu_cache_dir": str(d / "ncu_cache")}
    agent = BenchAgent(
        model=Model(),
        dataset=ds,
        corpus_path=str(corpus),
        mab_config=config,
        max_tokens=16384,
        keep_perf_logs=True,
    )
    agent.ncu_enabled = True
    agent.ncu_profiler = SimpleNamespace(
        profile_best_code=lambda kernel_name, best_code, iteration: profile_candidate(
            s, name, best_code, iteration
        )
    )
    (d / "outputs").mkdir(exist_ok=True)
    try:
        agent.run(
            output_path=str(d / "outputs" / "result.jsonl"),
            multi_thread=False,
            thread_num=1,
            datalen=1,
            iteration_num=s.limit,
            temperature=1.0,
        )
    except ModelLimit:
        pass
    return {"upstream": "OptimAgent.run", "slots": s.count(name)}
