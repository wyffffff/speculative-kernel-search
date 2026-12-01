"""K-Search world-model loop with the paper GPU evaluator and common API."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
import time
from sks.common import ModelLimit, read, reference, write, write as write_json


def transport_context(transport, **fields):
    method = getattr(transport, "context", None)
    return method(**fields) if callable(method) else nullcontext()


def make_generator(upstream, *, transport, run_dir, **kwargs):
    """Subclass for observation/context only; all decisions remain upstream."""
    root = Path(run_dir)

    class ObservedGenerator(upstream.WorldModelKernelGeneratorWithBaseline):
        def __init__(self):
            super().__init__(
                **kwargs, api_key="unused", artifacts_dir=str(root / "upstream_artifacts")
            )
            self.client = transport
            self.codegen_calls = 0
            self.world_model_calls = 0
            original_call = self._wm._llm_call

            def counted_world_model(prompt):
                self.world_model_calls += 1
                number = self.world_model_calls
                (root / "world_model_calls").mkdir(parents=True, exist_ok=True)
                (root / "world_model_calls" / f"{number:04d}.prompt.txt").write_text(
                    prompt, encoding="utf-8"
                )
                with transport_context(transport, phase="world_model", world_model_call=number):
                    text = original_call(prompt)
                write_json(root / "world_model_calls" / f"{number:04d}.json", {"text": text})
                return text

            self._wm._llm_call = counted_world_model

        def _generate_code_from_prompt(self, prompt):
            self.codegen_calls += 1
            number = self.codegen_calls
            folder = root / "codegen" / f"{number:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
            started = time.monotonic()
            with transport_context(transport, phase="codegen", candidate_round=number):
                result = super()._generate_code_from_prompt(prompt)
            write_json(
                folder / "generation.json", {**result, "wall_seconds": time.monotonic() - started}
            )
            return result

    return ObservedGenerator()


def run(s, name):
    import sys

    sys.path.insert(0, str(Path(s.cfg["upstream"]) / "ksearch"))
    from k_search.kernel_generators import kernel_generator_world_model as km
    from k_search.tasks import kernelbench_task as kt, task_base as base

    row = s.rows[name]
    d = s.workspace

    class Client:
        phase = "generation"

        def __init__(self):
            self.responses = self
            self.chat = SimpleNamespace(completions=self)

        @contextmanager
        def context(self, phase, **_):
            old = self.phase
            self.phase = "world_model" if phase == "world_model" else "generation"
            try:
                yield
            finally:
                self.phase = old

        def create(self, **kwargs):
            msgs = kwargs.get("messages") or [{"role": "user", "content": kwargs["input"]}]
            reply = s.call(name, self.phase, msgs)
            return SimpleNamespace(
                output_text=reply, choices=[SimpleNamespace(message=SimpleNamespace(content=reply))]
            )

    class Task(kt.KernelBenchTask):
        def _load_reference_problem(self):
            self._ref_code = reference(Path(s.cfg["upstream"]) / "kernelbench", row)[0]
            self._problem_name = name

        def run_benchmark(self, *, solution, config=None, dump_traces=False, round_num=None):
            src = solution.sources[0].content
            r = s.measure(name, src)
            self._solutions[solution.name] = solution
            ms = read(r["performance_json"])[0]["ms"] if r["correct"] else None
            self._last_round_trace_logs_for_prompt = r["feedback"]
            self._last_round_passed_count = int(r["correct"])
            self._last_round_total_workloads = 1
            self._last_round_summary_line = r["feedback"]
            return base.EvalResult(
                status="passed" if r["correct"] else "failed",
                latency_ms=ms,
                reference_latency_ms=s.seed(name)["ms"],
                speedup_factor=r["score"] if ms else None,
                mean_vs_baseline_factor=r["score"] if ms else None,
                log_excerpt=r["feedback"],
                metrics={"score": r["score"]},
            )

    t = Task(
        level=row["level"],
        problem_id=row["number"],
        gpu="RTX4090",
        backend="triton",
        dataset_src="local",
        artifacts_dir=str(d / "upstream_artifacts"),
        name=name[:-3],
    )
    ref = t.make_solution_from_generated_code(
        cleaned_code=s.tasks[name]["source"],
        raw_code=s.tasks[name]["source"],
        round_num=0,
        model_name="official_eager_seed",
        target_gpu="RTX4090",
        language="triton",
    )
    write(d / "seed_solution.json", ref.to_dict())
    g = make_generator(
        km,
        transport=Client(),
        run_dir=d,
        model_name=s.cfg["model"],
        reasoning_effort=s.cfg["effort"],
        language="triton",
        target_gpu="RTX4090",
    )
    try:
        g.generate(
            task=t,
            max_opt_rounds=s.limit,
            wm_stagnation_window=7,
            continue_from_solution=str(d / "seed_solution.json"),
        )
    except ModelLimit:
        pass
    return {"upstream": "WorldModelKernelGeneratorWithBaseline.generate", "slots": s.count(name)}
