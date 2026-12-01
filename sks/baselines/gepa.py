"""Upstream GEPA reflects on traced, batched GPU code-editing episodes."""
import json
from collections import Counter
from gepa import optimize
from gepa.core.adapter import EvaluationBatch
from sks.common import BudgetExhausted
from sks.prompts import SYSTEM as CODE_SYSTEM


class KernelEpisodes:
    propose_new_texts = None

    def __init__(self, session):
        self.s = session

    def evaluate(self, batch, candidate, capture_traces=False):
        steps = self.s.cfg["refinements"]
        if any(
            self.s.count(t) + steps * multiplicity > self.s.cfg["limit"]
            for t, multiplicity in Counter(batch).items()
        ):
            raise BudgetExhausted("A full GEPA episode would exceed a task's candidate budget")
        outputs, scores, traces = [], [], []
        for name in batch:
            task = self.s.tasks[name]
            messages = [
                {"role": "system", "content": CODE_SYSTEM},
                {
                    "role": "user",
                    "content": candidate["instruction"]
                    + "\n"
                    + task["instruction"]
                    + "\nOriginal source\n"
                    + task["source"],
                },
            ]
            history = []
            for _ in range(steps):
                src, value = self.s.candidate(name, messages)
                entry = {
                    "score": value["score"],
                    "correct": value["correct"],
                    "feedback": value["feedback"],
                    "source": src,
                }
                history.append(entry)
                messages = messages + [
                    {"role": "assistant", "content": src},
                    {
                        "role": "user",
                        "content": "Measured feedback: "
                        + json.dumps({k: v for k, v in entry.items() if k != "source"})
                        + "\nReturn the next complete candidate.",
                    },
                ]
            winner = max(history, key=lambda h: h["score"])
            outputs.append({"task": name, "score": winner["score"]})
            scores.append(winner["score"])
            traces.append({"task": name, "original": task["source"], "attempts": history})
        return EvaluationBatch(
            outputs=outputs, scores=scores, trajectories=traces if capture_traces else None
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {
            k: [
                {
                    "Task": t["task"],
                    "Original program": t["original"],
                    "Edits and verifier feedback": t["attempts"],
                }
                for t in eval_batch.trajectories
            ]
            for k in components_to_update
        }


def run(s):
    tasks = s.cfg["tasks"]
    if len(tasks) < 2:
        raise ValueError("Cross-task GEPA needs at least two tasks")
    for t in tasks:
        s.valid_seed(t)

    def reflect(prompt):
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        return s.call("_portfolio", "reflection", messages)

    try:
        res = optimize(
            seed_candidate={"instruction": "Optimize the supplied Triton module on RTX 4090."},
            trainset=tasks,
            valset=tasks,
            adapter=KernelEpisodes(s),
            reflection_lm=reflect,
            reflection_minibatch_size=min(3, len(tasks)),
            candidate_selection_strategy="pareto",
            skip_perfect_score=False,
            max_metric_calls=len(tasks) * s.cfg["limit"] // s.cfg["refinements"],
            run_dir=str(s.workspace / "gepa"),
            seed=0,
            raise_on_exception=True,
        )
        return {
            "termination": "upstream_finished",
            "prompt_candidates": len(res.candidates),
            "best_prompt_index": res.best_idx,
        }
    except BudgetExhausted as exc:
        return {"termination": "per_task_candidate_cap", "detail": str(exc)}
