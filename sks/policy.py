"""Finite-budget SKS action selection and deterministic source-edit replay."""
import ast
import hashlib
import json
import math
import re

MODES = ("bundle1", "bundle2", "refine", "explore")
PRIOR_WEIGHT = 2.0
WIN_RATIO = 1.01


def content_id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_object(text):
    text = text.strip()
    if text.startswith("```"):
        m = re.fullmatch(r"```(?:json)?\s*\n([\s\S]*?)\n?```", text)
        if not m:
            raise ValueError("Expected a single JSON document")
        text = m[1]
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def number(item, name, maximum):
    x = item[name]
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= maximum:
        raise ValueError("Invalid forecast " + name)
    return float(x)


def validate_menu(text, has_ancestor):
    items = parse_object(text)["options"]
    if not isinstance(items, list) or len(items) != 4 or {i["id"] for i in items} != set(MODES):
        raise ValueError("Menu needs two bundles, a refinement and an architecture alternative")
    out = {}
    for i in items:
        k = i["id"]
        fb = i["fallback"]
        if fb not in ("drop_extra", "ancestor", "none") or (k in ("refine","explore") and fb != "none"):
            raise ValueError("Invalid fallback type")
        if not isinstance(i["core"], str) or not i["core"].strip() or not isinstance(i["extra"], str):
            raise ValueError("Missing textual plan")
        if fb == "drop_extra" and not i["extra"].strip():
            raise ValueError("Dropping a modification requires a named second edit")
        if fb == "ancestor" and not has_ancestor:
            raise ValueError("No measured alternative parent")
        out[k] = {"id":k, "core":i["core"], "extra":i["extra"], "fallback":fb,
                  "p":number(i,"p",1), "gain":number(i,"gain",1000),
                  "rp":number(i,"rp",1), "rgain":number(i,"rgain",1000)}
    return [out[k] for k in MODES]


def default_menu(error):
    return [{"id":"refine","core":"Optimize the largest source-visible avoidable cost while preserving all calls and precision.",
             "extra":"","fallback":"none","p":0.5,"gain":5.0,"rp":0.0,"rgain":0.0}]


def family(action):
    return "bundle" if action["id"] in ("bundle1","bundle2") else action["id"]


def posterior(p, gain, evidence):
    # Forecasts are proposals; observed gains and misses gradually replace them.
    count = len(evidence)
    win = (PRIOR_WEIGHT*p + sum(x >= math.log(WIN_RATIO) for x in evidence)) / (PRIOR_WEIGHT+count)
    value = (PRIOR_WEIGHT*p*math.log1p(gain/100) + sum(max(0,x) for x in evidence)) / (PRIOR_WEIGHT+count)
    return win, value


def select_action(menu, history, pending, remaining, *, recovery_aware):
    if remaining < 1:
        raise ValueError("No candidate slot")
    obs = {}
    for r in history:
        # An unmaterializable fallback lowers its future ex ante valuation too.
        for key, value in r.get("evidence", []):
            obs.setdefault(key, []).append(value)
    ranked = []
    for a in menu:
        p, immediate = posterior(a["p"], a["gain"], obs.get(family(a), []))
        ranked.append({"proposal":a, "id":a["id"], "p":p, "immediate":immediate, "option":0.0, "score":immediate})
    def recovery_value(a):
        return posterior(a["rp"], a["rgain"], obs.get("recover_"+a["fallback"], []))[1]
    free = max((e["immediate"] for e in ranked if e["id"] in ("refine","explore")), default=0)
    for e in ranked:
        a = e["proposal"]
        if remaining >= 2 and a["fallback"] != "none":
            e["option"] = (1-e["p"])*max(0, recovery_value(a)-free)
        if recovery_aware:
            e["score"] += e["option"]
    for item in pending:
        a = item["proposal"]
        value = recovery_value(a)
        ranked.append({"proposal":a,"id":"recover","from_slot":item["slot"],"source_sha":item["fallback_sha"],
                       "immediate":value,"option":0.0,"score":value})
    # With the same predicted score prefer a prepared source that needs no model call.
    return max(ranked, key=lambda x:(x["score"], x["id"]=="recover")), ranked


def numbered(src):
    return "\n".join(f"{i:4d} | {line}" for i,line in enumerate(src.splitlines(),1))


def hunks(raw, parent, mode):
    edits = parse_object(raw)["edits"]
    lines = parent.splitlines()
    if not isinstance(edits,list) or not edits:
        raise ValueError("Empty edit script")
    result = []
    for edit in edits:
        a,b,tag,new = (edit[k] for k in ("start","end","group","text"))
        if type(a) is not int or type(b) is not int or not 1 <= a <= b <= len(lines):
            raise ValueError("Edit interval outside the parent")
        if tag not in ("core","extra") or not isinstance(new,str) or len(new.encode()) > 200000:
            raise ValueError("Invalid edit group or replacement")
        old = lines[a-1:b]
        new_lines = new.splitlines()
        if old == new_lines:
            raise ValueError("Unchanged edit")
        result.append((a-1,b,tag,old,new_lines))
    result.sort(key=lambda h:h[0])
    if any(left[1]>right[0] for left,right in zip(result,result[1:])):
        raise ValueError("Overlapping edits cannot be isolated")
    groups = {h[2] for h in result}
    if "core" not in groups or (mode == "drop_extra" and "extra" not in groups):
        raise ValueError("Both named parts must be realized for subset recovery")
    return result


def render(lines, replacements):
    out = list(lines)
    for a,b,new in sorted(replacements, reverse=True):
        out[a:b] = new
    source = "\n".join(out) + "\n"
    if len(source.encode()) > 200000:
        raise ValueError("Oversize program")
    ast.parse(source)
    return source


def apply_edits(parent, changes, *, only_core=False):
    return render(parent.splitlines(), [(a,b,new) for a,b,tag,old,new in changes if not only_core or tag=="core"])


def on_ancestor(ancestor, changes):
    """Require unique complete original spans and the same edit order on the alternate parent."""
    lines = ancestor.splitlines()
    targets = []
    for a,b,tag,old,new in changes:
        hits = [i for i in range(len(lines)-len(old)+1) if lines[i:i+len(old)]==old]
        if len(hits) != 1:
            raise ValueError("Original edit span absent or ambiguous in ancestor")
        start = hits[0]
        if targets and start < targets[-1][1]:
            raise ValueError("Rebased spans overlap or change order")
        targets.append((start,start+len(old),new))
    return render(lines,targets)


def source_pair(parent, raw, proposal, ancestor=None):
    changes = hunks(raw,parent,proposal["fallback"])
    joined = apply_edits(parent,changes)
    # Failure to reproduce the alternate does not invalidate the primary candidate.
    try:
        fb = proposal["fallback"]
        if fb == "drop_extra":
            other = apply_edits(parent,changes,only_core=True)
        elif fb == "ancestor" and ancestor is not None:
            other = on_ancestor(ancestor,changes)
        else:
            return joined,None,None
        if other == joined:
            raise ValueError("Recovered source identical to first candidate")
        return joined,other,None
    except (ValueError,SyntaxError) as exc:
        return joined,None,str(exc)
