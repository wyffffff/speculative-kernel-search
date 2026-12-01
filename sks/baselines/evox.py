"""Run SkyDiscover's actual EvoX solution and strategy controllers."""
import copy
import os
from hashlib import sha256
from functools import partial
from unittest.mock import patch
from skydiscover.optimize.api import run_discovery
from skydiscover.optimize.config import load_config
from skydiscover.optimize.llm.base import LLMResponse
from skydiscover.optimize.search.evox import controller as evox
from pathlib import Path
from sks.prompts import SYSTEM as CODE_SYSTEM


class Model:
    def __init__(self, s, task, purpose, config):
        self.s, self.task, self.purpose = s, task, purpose
        self.config = config

    async def generate(self, system_message, messages, **kwargs):
        if kwargs.get("max_tokens") == 1 and messages == [{"role": "user", "content": "ping"}]:
            self.s.trail("local_transport_probe", purpose=self.purpose)
            return LLMResponse(text="ready")
        messages = [{"role": "system", "content": system_message}] + list(messages)
        return LLMResponse(text=self.s.call(self.task, self.purpose, messages))


def connect(cfg, s, task, purpose):
    for attribute, role in (
        ("models", purpose),
        ("guide_models", "planning"),
        ("evaluator_models", "planning"),
    ):
        group = [copy.copy(m) for m in getattr(cfg.llm, attribute)]
        for m in group:
            m.name = s.cfg["model"]
            m.api_base = "inprocess://portfolio-transport"
            m.init_client = partial(Model, s, task, role)
        setattr(cfg.llm, attribute, group)


def run(s):
    task = s.cfg["tasks"][0]
    s.valid_seed(task)
    seed = s.workspace / task
    seed.write_text(s.tasks[task]["source"])
    cfg = load_config(
        Path(s.cfg["upstream"]) / "skydiscover/skydiscover/optimize/configs/evox.yaml"
    )
    cfg.context_builder.system_message = (
        CODE_SYSTEM.replace(
            "Return one complete Python module, optionally in one python code fence, without explanations or tests.",
            "Return a SEARCH/REPLACE edit of the parent module using the upstream diff format.",
        )
        + "\n"
        + s.tasks[task]["instruction"]
    )
    cfg.search.share_llm = True
    cfg.monitor.enabled = False
    cfg.search.output_dir = str(s.workspace / "evox-strategies")
    cfg.evaluator.cascade_evaluation = False
    cfg.evaluator.max_retries = 0
    # GPU dispatch may queue while another user owns the card.
    cfg.evaluator.timeout = 86400
    cfg.diff_based_generation = True
    cfg.language = "python"
    connect(cfg, s, task, "generation")
    original_setup = evox.setup_search
    original_switch = evox.CoEvolutionController._switch_to_new_search_algorithm
    switches = []

    def record_switch(controller, candidate):
        accepted = original_switch(controller, candidate)
        code = (candidate.child_program_dict or {}).get("solution", "")
        digest = sha256(code.encode()).hexdigest()
        s.trail("evox_strategy_switch", accepted=bool(accepted), strategy_sha256=digest)
        if accepted:
            switches.append(digest)
        return accepted

    def setup_strategy(*args, **kwargs):
        state, initial = original_setup(*args, **kwargs)
        connect(state.config, s, task, "meta")
        return state, initial

    os.environ["EVOLUTION_JOB"] = str(s.job)
    # Upstream copies all three pool configs from the solution. Bind their transport roles
    # separately in the inner controller so strategy edits cannot consume a kernel slot.
    with patch.object(evox, "setup_search", setup_strategy), patch.object(
        evox.CoEvolutionController, "_switch_to_new_search_algorithm", record_switch
    ):
        res = run_discovery(
            str(Path(__file__).with_name("evox_evaluator.py")),
            str(seed),
            config=cfg,
            iterations=s.cfg["limit"],
            output_dir=str(s.workspace / "evox"),
            cleanup=False,
        )
    if s.count(task) == 0:
        raise RuntimeError("EvoX produced no candidate requests")
    return {
        "termination": "upstream_finished",
        "best_score": res.best_score,
        "accepted_strategy_switches": len(switches),
        "strategy_calls": s.count(task, "meta"),
        "guide_calls": s.count(task, "planning"),
    }
