"""Per-method receipts and the common candidate-to-measurement interface."""
import collections
import json
from pathlib import Path

from . import gpu, transport
from .common import (
    BudgetExhausted,
    ModelLimit,
    atomic_text,
    cohort,
    extract_module,
    freeze,
    lock,
    read,
    reference,
    sha,
    write,
)
from .prompts import SYSTEM


class Session:
    def __init__(self, job):
        self.job = Path(job).resolve()
        self.cfg = read(self.job)
        self.run = self.job.parent
        self.method = self.cfg["method"]
        self.workspace = self.run / "engine"
        self.limit = self.cfg["limit"]
        self.positions = collections.Counter()
        self.rows = {n: cohort_row for n, cohort_row in cohort().items() if n in self.cfg["tasks"]}
        self.tasks = {}
        for name, meta in self.rows.items():
            ref, source = reference(Path(self.cfg["upstream"]) / "kernelbench", meta)
            self.tasks[name] = {
                "task": name,
                "source": source,
                "instruction": SYSTEM + "\nOfficial reference:\n" + ref,
            }

    def count(self, task, kind="generation"):
        return self.positions[task, kind]

    def trail(self, kind, **details):
        with lock(self.run / "events.lock"):
            with (self.run / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"event": kind, **details}, ensure_ascii=False) + "\n")

    def request(self, task, purpose, messages, cap):
        if task not in self.tasks and not (task == "_portfolio" and purpose == "reflection"):
            raise ValueError(f"Unknown task owner: {task}")
        n = self.count(task, purpose) + 1
        if purpose == "generation" and n > self.limit:
            if self.method in ("kernelband", "ksearch"):
                raise ModelLimit()
            raise BudgetExhausted(task)
        folder = self.run / "calls" / task / purpose / f"{n:03d}"
        with lock(folder / "request.lock"):
            reply = transport.complete(self.cfg, folder, messages, purpose, cap)
        self.positions[task, purpose] = n
        if purpose == "generation":
            write(self.run / "active" / (task + ".json"), {"ordinal": n})
        return reply["text"], {k: reply[k] for k in ("key", "purpose", "usage")}

    def call(self, task, kind, messages, fixture_reply=None):
        msgs = [dict(m) for m in messages]
        if kind == "generation":
            if msgs and msgs[0]["role"] == "system":
                msgs[0]["content"] += "\n" + SYSTEM
            else:
                msgs.insert(0, {"role": "system", "content": SYSTEM})
        return self.request(task, kind, msgs, 16384 if kind == "generation" else 8192)[0]

    def seed(self, task):
        src = self.tasks[task]["source"]
        folder = Path(self.cfg["output"]) / "seeds" / task
        raw = gpu.batch(self.cfg, self.rows[task], [(src, {})], folder)[0]
        if not raw["correct"]:
            raise RuntimeError(f"Original KernelBench control failed: {folder}")
        return self._value(task, raw, folder, 1.0)

    def _value(self, task, raw, folder, score):
        ok = raw["correct"]
        ms = raw.get("unrounded_latency_ms") if ok else None
        path = folder / "performance.json"
        if ok:
            freeze(path, [{"input_size": self.rows[task]["case_shapes"][0], "ms": ms}])
        return {
            "correct": ok,
            "ms": ms,
            "score": score,
            "pass_call": raw.get("official", {}).get("compiled", False),
            "performance_json": str(path) if ok else None,
            "case_count": int(ok),
            "feedback": f"End-to-end latency {ms:.6g} ms"
            if ok
            else str(raw.get("error", ""))[-1600:],
            "error": raw.get("error"),
            "gpu": raw.get("gpu_uuid"),
        }

    def valid_seed(self, task):
        return self.seed(task)

    def measure(self, task, source, ordinal=None):
        base = self.seed(task)
        if source == self.tasks[task]["source"]:
            return base
        if ordinal is None:
            ordinal = self.count(task) or read(self.run / "active" / (task + ".json"))["ordinal"]
        if not 1 <= ordinal <= self.limit:
            raise ValueError("Unadmitted candidate")
        folder = self.run / "measure" / task / f"{ordinal:03d}-{sha(source)[:20]}"
        raw = gpu.batch(self.cfg, self.rows[task], [(source, {})], folder)[0]
        v = self._value(
            task, raw, folder, base["ms"] / raw["unrounded_latency_ms"] if raw["correct"] else 0.0
        )
        freeze(folder / "value.json", {"slot": ordinal, "source_sha256": sha(source), **v})
        return v

    def candidate(self, task, messages):
        reply = self.call(task, "generation", messages)
        try:
            source = extract_module(reply)
        except (ValueError, SyntaxError) as exc:
            failure = {
                "correct": False,
                "score": 0.0,
                "feedback": str(exc),
                "source": "parse_failure",
            }
            self.trail("invalid_response", task=task, ordinal=self.count(task), **failure)
            return "", failure
        return source, self.measure(task, source)
