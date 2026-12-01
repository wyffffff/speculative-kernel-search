"""One generation per slot from the fastest correct incumbent in this task."""
import json

from sks.common import ROOT, extract, freeze, read, sha
from sks.prompts import SYSTEM


def run(s, name):
    task, meta = s.tasks[name], s.rows[name]
    seed = task["source"]
    incumbent = {"id": 0, "source": seed, "value": s.seed(name)}
    reference_commit = read(ROOT / "configs/sources.json")["kernelbench"]["commit"]
    contract = {
        "entry": "ModelNew.forward",
        "task": name,
        "reference_commit": reference_commit,
        "original_label_sha256": sha(seed),
        "reference_sha256": meta["paper_sha256"],
        "evaluator": {
            k: v["paper_bytes"] for k, v in read(ROOT / "configs/evaluator.json").items()
        },
    }
    known = {seed: incumbent["value"]}
    for slot in range(1, s.limit + 1):
        parent = incumbent["source"]
        rate = incumbent["value"]
        dims = meta["case_shapes"][0]
        case = {
            "input_size": dims,
            "ms": rate["ms"],
            "weight": 1.0,
            "case_key": json.dumps({"input_size": dims}, sort_keys=True, separators=(",", ":")),
        }
        feedback = {
            "available": True,
            "total_ms": rate["ms"],
            "case_count": 1,
            "largest_contributors": [case],
        }
        payload = {
            "task_instruction": task["instruction"],
            "immutable_initial_module": seed,
            "selected_mechanism": "refine",
            "mechanism_contract": "Edit the current best correct program, preserving its successful structure.",
            "concrete_step": "Produce a faster correct implementation of the supplied parent; choose any legal Triton optimization while preserving the full interface.",
            "agent_reason": "Greedy policy continues from the fastest correct observed parent.",
            "selected_parents": [
                {
                    "id": incumbent["id"],
                    "module": parent,
                    "source_sha256": sha(parent),
                    "score": rate["score"],
                    "error": None,
                    "case_feedback": feedback,
                }
            ],
            "incumbent_score": rate["score"],
            "template_id": None,
            "template_guidance": None,
            "template_translation": "Use legal Triton primitives, launch and layout choices; never emit CUDA intrinsics into Triton.",
            "required_contract": contract,
        }
        messages = [
            {
                "role": "system",
                "content": SYSTEM
                + " Return one complete Python module unless the caller requests a patch.",
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        raw, ref = s.request(name, "generation", messages, 16384)
        candidate = None
        try:
            candidate = extract(raw)
        except (ValueError, SyntaxError) as exc:
            result = {"correct": False, "score": 0.0, "feedback": str(exc)}
        else:
            result = known.get(candidate) or s.measure(name, candidate, slot)
            if result["correct"]:
                known[candidate] = result
        freeze(
            s.run / "slots" / f"{slot:02d}" / "result.json",
            {
                "slot": slot,
                "parent": incumbent["id"],
                "source_sha256": sha(candidate) if candidate else None,
                "call": ref,
                "measurement": result,
            },
        )
        if result["score"] > rate["score"]:
            incumbent = {"id": slot, "source": candidate, "value": result}
    return {"slots": s.limit, "best_slot": incumbent["id"]}
