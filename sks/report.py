"""Final scoring, identical to the two-seed, original-fallback column of the paper."""
import math
import random
import statistics
from pathlib import Path

from .common import cohort, digest, read, sha, write


def paired_score(selected, ratios):
    if len(ratios) != 2 or not all(math.isfinite(x) and x > 0 for x in ratios):
        raise ValueError("Expected two positive finite eager-to-candidate ratios")
    return statistics.geometric_mean(ratios) if selected else 1.0


def table(data, methods):
    if not data:
        raise ValueError("No complete scored tasks")
    print(f"{'Method':16}  {'All GM / Fast':>15}  {'L1 GM / Fast':>15}  {'L2 GM / Fast':>15}")
    for m in methods:
        cells = []
        for level in (0, 1, 2):
            x = [row[m] for n, row in data.items() if not level or n.startswith(f"L{level}_")]
            cells.append(
                f"{statistics.geometric_mean(x):.3f}  {sum(v>=1.05 for v in x)}/{len(x)}"
                if x
                else "—"
            )
        print(f"{m:16}  " + "  ".join(f"{v:>15}" for v in cells))


def score_task(cfg, name, methods):
    from . import gpu
    from .common import reference

    row = cohort()[name]
    out = Path(cfg["output"])
    original = reference(Path(cfg["upstream"]) / "kernelbench", row)[1]
    folder = out / "final" / name
    winners = {}
    for method in methods:
        unit = out / "units" / method / ("_portfolio" if method == "gepa" else name)
        if not (unit / "complete.json").is_file():
            raise ValueError(f"Search is incomplete: {unit}")
        vals = [read(f) for f in (unit / "measure" / name).glob("*/value.json")]
        pool = [v for v in vals if v["correct"]]
        if pool:
            v = min(pool, key=lambda v: (v["ms"], v["slot"]))
            h = v["source_sha256"]
            file = unit / "measure" / name / f"{v['slot']:03d}-{h[:20]}" / "sources" / (h + ".py")
            src = file.read_bytes().decode()
            if sha(src) != h:
                raise ValueError("Finalist source differs from its search record")
            winners[method] = (v, src)

    refspec = (original, {"action": "reference_time", "torch_compile": False})
    order = [m for m in methods if m in winners]
    random.Random(digest([name, "paired"])).shuffle(order)
    specs = [refspec, (original, {"action": "reference_time", "torch_compile": True})]
    for seed, seq in [(42, order), (149, reversed(order))]:
        specs.extend((winners[m][1], {"seed": seed}) for m in seq)
    specs.append(refspec)
    vals = gpu.batch(cfg, row, specs, folder / "batch")
    before, after = vals[0], vals[-1]
    if not all(v["reference_valid"] for v in (before, after)):
        raise ValueError("Fresh eager reference timing unavailable")
    measured = {m: [] for m in methods}
    for m, v in zip(order + order[::-1], vals[2:-1]):
        measured[m].append(v)
    base = read(out / "seeds" / name / "results.json")[0]["unrounded_latency_ms"]
    results = {}
    for m in methods:
        winner = winners.get(m)
        use = bool(winner and winner[0]["ms"] < base)
        passed = len(measured[m]) == 2 and all(v["correct"] for v in measured[m])
        ratios = (
            [
                b["stats"]["mean"] / v["official"]["runtime"]
                for b, v in zip((before, after), measured[m])
            ]
            if passed
            else []
        )
        results[m] = {
            "source_sha256": winner[0]["source_sha256"] if winner else None,
            "slot": winner[0]["slot"] if winner else None,
            "search_selected": use,
            "both_correct": passed,
            "ratios": ratios,
            "speedup": paired_score(use, ratios) if ratios else 1.0,
        }
    write(folder / "result.json", {"task": name, "methods": results, "order": order})
    return {m: r["speedup"] for m, r in results.items()}
