"""Online SKS with the designated-core policy used for the main table."""
import ast
import json
import math

from .common import atomic_text, extract, freeze, read, sha
from .policy import (
    WIN_RATIO,
    default_menu,
    family,
    numbered,
    select_action,
    source_pair,
    validate_menu,
)
from .prompts import FREE_SYSTEM, MENU_SYSTEM, PATCH_SYSTEM


def syntax_id(source):
    return sha(ast.dump(ast.parse(source), include_attributes=False))


def pending_recoveries(rows):
    tested = {r["semantic"] for r in rows if r["semantic"]}
    pending, seen = [], set()
    for r in reversed(rows):
        key = r.get("fallback_sha")
        if key and r["recoverable"] and key not in seen and r["fallback_semantic"] not in tested:
            pending.append(r)
            seen.add(key)
    return pending


def feedback(rows):
    return [
        {
            "slot": r["slot"],
            "action": r["action"],
            "parent": r["parent"],
            "core": r["core"],
            "status": r["status"],
            "mean_case_ms": r["ms"],
            "error": r.get("error"),
            "fallback_available": bool(r.get("fallback_sha")),
            "gain_over_previous_best": r["log_gain"],
        }
        for r in rows
        if r["slot"]
    ]


def invoke(session, name, purpose, system, data):
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        },
    ]
    return session.request(name, purpose, messages, 16384)


def run(session, name):
    task = session.tasks[name]
    blobs = session.run / "sources"

    def store(source):
        key = sha(source)
        path = blobs / (key + ".py")
        if not path.exists():
            atomic_text(path, source)
        if sha(path.read_bytes().decode()) != key:
            raise ValueError("Source archive mismatch")
        return key

    def load(key):
        source = (blobs / (key + ".py")).read_bytes().decode()
        if sha(source) != key:
            raise ValueError("Source archive mismatch")
        return source

    control = session.seed(name)
    rows = [
        {
            "slot": 0,
            "action": "original",
            "parent": None,
            "source_sha": store(task["source"]),
            "semantic": syntax_id(task["source"]),
            "correct": True,
            "ms": control["ms"],
        }
    ]
    for slot in range(1, session.limit + 1):
        stage = session.run / "slots" / f"{slot:02d}"
        parent = min((r for r in rows if r["correct"]), key=lambda r: r["ms"])
        ancestor = rows[parent["parent"]] if parent["parent"] is not None else None
        source = load(parent["source_sha"])
        older = load(ancestor["source_sha"]) if ancestor else None
        inputs = {
            "task": name,
            "instruction": task["instruction"],
            "case_shapes": session.rows[name]["case_shapes"],
            "parent": numbered(source),
            "ancestor": numbered(older) if older else None,
            "measured_feedback": feedback(rows),
        }
        raw, plan_ref = invoke(session, name, "planning", MENU_SYSTEM, inputs)
        try:
            menu = validate_menu(raw, ancestor is not None)
            menu_error = None
        except (ValueError, TypeError, KeyError) as exc:
            menu_error = str(exc)
            menu = default_menu(menu_error)
        pending = pending_recoveries(rows)
        remaining = session.limit - slot + 1
        chosen, ranking = select_action(menu, rows, pending, remaining, recovery_aware=True)
        freeze(
            stage / "decision.json",
            {"menu": menu, "menu_error": menu_error, "ranking": ranking, "chosen": chosen},
        )
        action = chosen["id"]
        prop = chosen["proposal"]
        refs = [plan_ref]
        main = backup = error = backup_error = None
        lineage = parent["slot"]
        if action == "recover":
            prior = rows[chosen["from_slot"]]
            main = load(prior["fallback_sha"])
            lineage = prior["fallback_parent"]
        else:
            bundled = action.startswith("bundle")
            raw, gen_ref = invoke(
                session,
                name,
                "generation",
                PATCH_SYSTEM if bundled else FREE_SYSTEM,
                {**inputs, "selected": prop},
            )
            refs.append(gen_ref)
            try:
                if bundled:
                    main, backup, backup_error = source_pair(source, raw, prop, older)
                else:
                    main = extract(raw)
            except (ValueError, SyntaxError, KeyError, TypeError) as exc:
                error = f"{type(exc).__name__}: {exc}"
        main_id = syntax_id(main) if main else None
        duplicate = next((r for r in rows if main_id and r["semantic"] == main_id), None)
        if duplicate:
            correct, ms, error = duplicate["correct"], duplicate["ms"], duplicate.get("error")
            status = "duplicate"
        elif main:
            measured = session.measure(name, main, slot)
            correct, ms, error = measured["correct"], measured["ms"], measured["error"]
            status = "passed" if correct else "native_failure"
        else:
            correct, ms, status = False, None, "invalid_generation"
        gain = math.log(parent["ms"] / ms) if correct and not duplicate else 0.0
        key = "recover_" + prop["fallback"] if action == "recover" else family(prop)
        evidence = [[key, gain]]
        if action.startswith("bundle") and prop["fallback"] != "none" and not backup:
            evidence.append(["recover_" + prop["fallback"], 0.0])
        row = {
            "slot": slot,
            "action": action,
            "core": prop["core"],
            "proposal": prop,
            "parent": lineage,
            "source_sha": store(main) if main else None,
            "semantic": main_id,
            "status": status,
            "correct": correct,
            "ms": ms,
            "error": error[-1400:] if error else error,
            "log_gain": gain,
            "evidence": evidence,
            "fallback_sha": store(backup) if backup else None,
            "fallback_semantic": syntax_id(backup) if backup else None,
            "fallback_error": backup_error,
            "fallback_parent": ancestor["slot"]
            if prop["fallback"] == "ancestor" and ancestor
            else parent["slot"],
            "recoverable": bool(backup) and (not correct or gain < math.log(WIN_RATIO)),
            "from_slot": chosen.get("from_slot"),
            "incumbent_before": parent["slot"],
            "calls": refs,
        }
        freeze(stage / "result.json", row)
        rows.append(row)
    return {"slots": session.limit, "recoveries": sum(r["action"] == "recover" for r in rows)}
