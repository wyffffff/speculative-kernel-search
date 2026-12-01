"""KernelFoundry search, targeting whole Triton modules and portfolio evaluation."""
import random
import subprocess
import numpy as np
from omegaconf import OmegaConf
from kernelfoundry.algorithm.controller import Controller
from kernelfoundry.algorithm.evolve_database_optimization_aware import OptimizationAwareDatabase
from kernelfoundry.algorithm.prompts.prompt_constructor import PromptConstructor
from kernelfoundry.algorithm.schemas import Program, EvalResult
from kernelfoundry.algorithm.utils.token_usage import zero_token_usage
from kernelfoundry.eval_pipeline.utils.gpu_specs import ARCH_TO_NAME, ARCH_TO_SPECS
from pathlib import Path
from sks.common import read as data, extract_module
from sks.prompts import SYSTEM as CODE_SYSTEM


class PortfolioController(Controller):
    def __init__(self, session, task):
        self.session, self.name = session, task
        cfg_root = Path(session.cfg["upstream"]) / "kernelfoundry/kernelfoundry/configs"
        cfg = OmegaConf.load(cfg_root / "experiment/paper_cuda_aicudaengineer_l2.yaml")
        prompt = OmegaConf.merge(
            OmegaConf.load(cfg_root / "prompt/default.yaml"),
            OmegaConf.load(cfg_root / "prompt/meta_prompting.yaml"),
        )
        prompt.meta_prompting.inference = None
        # The paper evaluator consumes one complete Python module per candidate.
        prompt.allow_templated = False
        prompt.diff_format = False
        cfg.prompt = prompt
        cfg.language, cfg.gpu_arch = "triton", "Ada_RTX4090"
        cfg.use_feedback_llm = False
        cfg.task_name, cfg.logdir = task, str(session.workspace)
        hw = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(session.cfg["gpu"]),
                "--query-gpu=name,compute_cap,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).splitlines()
        if not hw or any("RTX 4090" not in line for line in hw):
            raise RuntimeError("Expected the RTX 4090 server")
        device, capability, memory = [x.strip() for x in hw[0].split(",")]
        ARCH_TO_NAME[cfg.gpu_arch] = device
        ARCH_TO_SPECS[cfg.gpu_arch] = {"compute capability": capability, "device memory": memory}
        db_cfg = OmegaConf.load(cfg_root / "database/evolve_db_optimization_aware.yaml").config
        for name in ("use_gradient_tracking", "gradient_sampling_weight", "gradient_config"):
            db_cfg[name] = cfg[name]
        self.config = cfg
        self.program_database = OptimizationAwareDatabase(db_cfg)
        self.evolve_mode, self.resource_allocator = True, None
        self._token_usage_totals = zero_token_usage()
        self.prompt_constructor = PromptConstructor(
            "triton", cfg.gpu_arch, prompt, reference_language="Triton"
        )
        self.llm_server = self.generate
        self.setup_prompt_evolution()
        self._meta_prompting_manager.set_llm_server(self.meta)

    def generate(self, messages, **kwargs):
        messages = [dict(m) for m in messages]
        messages[0]["content"] += "\n" + CODE_SYSTEM
        value = self.session.call(self.name, "generation", messages)
        # Transport is authoritative for actual token usage and costs.
        return (
            [value],
            {"model": self.session.cfg["model"], "input_tokens": None, "output_tokens": None},
        )

    def meta(self, messages, **kwargs):
        value = self.session.call(self.name, "meta", messages)
        return [value], {}


def program(name, source, value, ordinal, parent=None):
    pid = f"program-{ordinal:03}"
    p = Program(
        id=pid,
        code={name: [source]},
        language="triton",
        iteration_found=ordinal,
        parent_id=parent.id if parent else None,
        generation=parent.generation + 1 if parent else 0,
        is_program0=parent is None,
    )
    ok = value["correct"]
    elapsed = sum(x["ms"] for x in data(value["performance_json"])) if ok else -1
    pass_call = value.get("pass_call") is True
    if ok:
        stage = 5
    elif not source:
        stage = 0
    elif pass_call:
        stage = 2
    else:
        stage = 1
    score = EvalResult(
        compiled=ok or pass_call,
        correctness=ok,
        perf_score=stage,
        runtime=elapsed,
        runtime_improvement=value["score"] if ok else -1,
        runtime_stats={"hardware": "RTX 4090"},
        eval_log=f'{value["feedback"]} | speedup={value["score"]:.5f}; sum_case_ms={elapsed}',
    )
    p.add_eval_results(score)
    return p


def run(s):
    task = s.cfg["tasks"][0]
    t = s.tasks[task]
    random.seed(42)
    np.random.seed(42)
    c = PortfolioController(s, task)
    db = c.program_database
    db.add(program(task, t["source"], s.valid_seed(task), 0))
    batch_size = int(c.config.branches_per_iteration)
    while s.count(task) < s.cfg["limit"]:
        batch = []
        # All siblings see the same archive; publish their measurements together.
        for _ in range(min(batch_size, s.cfg["limit"] - s.count(task))):
            raw, _, parent, _, prompt_id = c.evolve_prompt_and_inference(
                task, t["source"], s.count(task) + 1
            )
            n = s.count(task)
            batch.append((n, raw, parent, prompt_id))
        for n, raw, parent, prompt_id in batch:
            try:
                source = extract_module(raw)
            except (SyntaxError, ValueError) as exc:
                source, score = "", {"correct": False, "score": 0.0, "feedback": str(exc)}
                s.trail("invalid_response", task=task, ordinal=n, **score)
            else:
                score = s.measure(task, source, ordinal=n)
            child = program(task, source, score, n, parent)
            c.report_prompt_fitness(
                prompt_id,
                child.metrics["combined_score"],
                child.id,
                child.code_as_str,
                child.metrics,
            )
            if source:
                db.add(child, iteration=n)
                db.increase_island_counter_and_switch()
                if db.should_migrate():
                    db.migrate_programs()
            s.trail(
                "kernel_foundry_child",
                ordinal=n,
                parent=parent.id,
                child=child.id,
                prompt=prompt_id,
                coordinates=list(db._calculate_feature_coords(child)),
                score=score["score"],
            )
    c._meta_prompting_manager.save()
    return {
        "archive_cells": len(db.feature_map),
        "registered_programs": len(db.programs),
        "prompt_statistics": c._meta_prompting_manager.get_statistics(),
        "branches": batch_size,
        "strategy_calls": s.count(task, "meta"),
        "termination": "per_task_candidate_cap",
    }
