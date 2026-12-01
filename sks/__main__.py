"""Public entry point for the main paper experiment."""
import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from .common import (
    EVOLUTION,
    METHODS,
    ROOT,
    cohort,
    digest,
    freeze,
    lock,
    read,
    reference,
    sha,
    write,
)
from . import report, sources


def method_list(p):
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS), metavar="METHOD")


def upstream(p):
    p.add_argument(
        "--upstream",
        type=Path,
        default=Path(os.getenv("SKS_UPSTREAM", ROOT / "upstream")),
        help="directory containing the pinned checkouts",
    )


def parser():
    p = argparse.ArgumentParser(
        prog="python -m sks", description="Speculative Kernel Search on KernelBench"
    )
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("tasks", help="print the ordered 60-task search and 59-task scoring manifest")
    fetch = sub.add_parser("fetch", help="fetch and verify exactly the upstream revisions needed")
    upstream(fetch)
    method_list(fetch)
    check = sub.add_parser(
        "check", help="verify upstream fingerprints and all 60 reference programs"
    )
    upstream(check)
    method_list(check)
    example = sub.add_parser("example", help="replay an archived SKS proposal without an API")
    upstream(example)
    example.add_argument("--output", type=Path, default=Path("runs/example"))
    example.add_argument("--gpu", help="optionally validate the main program on this RTX 4090")
    example.add_argument("--gpu-python", default=os.getenv("SKS_GPU_PYTHON", sys.executable))
    run = sub.add_parser("run", help="start or resume searches, using the selected API and GPU")
    upstream(run)
    method_list(run)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--task", action="append", help="repeat for a subset; default: all 60")
    run.add_argument("--slots", type=int, default=20)
    run.add_argument("--refinements", type=int, default=5, help="GEPA refinements per episode")
    run.add_argument("--gpu", default="0", help="physical nvidia-smi index or UUID")
    run.add_argument("--gpu-python", default=os.getenv("SKS_GPU_PYTHON", sys.executable))
    run.add_argument("--evo-python", default=os.getenv("SKS_EVO_PYTHON"))
    run.add_argument("--model", default=os.getenv("SKS_MODEL", "gpt-6-luna"))
    run.add_argument("--effort", default="high")
    run.add_argument(
        "--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    final = sub.add_parser(
        "finalize", help="independently remeasure finalists and eager references"
    )
    final.add_argument("--output", required=True, type=Path)
    final.add_argument("--task", action="append", help="finalize only these scored tasks")
    rpt = sub.add_parser("report", help="summarize a finalized experiment")
    rpt.add_argument(
        "--output", type=Path, required=True, help="directory containing the finalized run"
    )
    return p


def interpreter(value):
    path = shutil.which(str(value)) if value else None
    if path is None:
        raise ValueError(
            f"Interpreter unavailable: {value}. For evolution baselines set --evo-python."
        )
    # Preserve the venv symlink. Resolving it would silently select the system Python.
    return os.path.abspath(path)


def signature():
    files = sorted((ROOT / "sks").rglob("*.py")) + sorted((ROOT / "configs").glob("*"))
    return digest(
        [(p.relative_to(ROOT).as_posix(), sha(p.read_text(encoding="utf-8"))) for p in files]
    )


def select(names, population):
    if names is None:
        return list(population)
    missing = set(names).difference(population)
    if missing or len(names) != len(set(names)):
        raise ValueError(f"Unknown or duplicate selection: {sorted(missing) or names}")
    return [n for n in population if n in names]


def configure(a):
    if sys.platform != "linux":
        raise ValueError(
            "Online GPU experiments require Linux. The paper report and policy tests run on Windows too."
        )
    methods = select(a.methods, METHODS)
    tasks = select(a.task, cohort())
    if not 1 <= a.slots <= 20:
        raise ValueError("--slots must be between 1 and 20 for this release")
    if "gepa" in methods and (len(tasks) < 2 or not 1 <= a.refinements <= a.slots):
        raise ValueError("GEPA needs at least two tasks and 1 <= refinements <= slots")
    uri = urlsplit(a.base_url)
    if (
        uri.scheme not in ("http", "https")
        or not uri.hostname
        or uri.username
        or uri.password
        or uri.query
        or uri.fragment
    ):
        raise ValueError(
            "--base-url must be an endpoint without embedded credentials or query parameters"
        )
    base = a.upstream.resolve()
    sources.prepare(base, methods)
    for n in tasks:
        reference(base / "kernelbench", cohort()[n])
    from .gpu import device_info

    gpu_id, gpu_name, driver = device_info(a.gpu)
    gpu_py = interpreter(a.gpu_python)
    env_probe = "import json,platform,torch,triton; print(json.dumps(dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,triton=triton.__version__)))"
    versions = json.loads(subprocess.check_output([gpu_py, "-c", env_probe], text=True))
    versions.update(device=gpu_name, driver=driver)
    return dict(
        tasks=tasks,
        methods=methods,
        limit=a.slots,
        refinements=a.refinements,
        model=a.model,
        effort=a.effort,
        base_url=a.base_url.rstrip("/"),
        gpu=gpu_id,
        gpu_python=gpu_py,
        environment=versions,
        evo_python=interpreter(a.evo_python) if set(methods) & EVOLUTION else None,
        output=str(a.output.resolve()),
        upstream=str(base),
        implementation=signature(),
    )


def run_unit(job):
    from .session import Session

    path = job.parent
    with lock(path / "unit.lock"):
        if (path / "complete.json").is_file():
            return
        s = Session(job)
        # Search engines with their own checkpoint semantics replay against the same durable
        # request/measurement receipts; never silently resume an unrelated upstream state.
        engine = path / "engine"
        if engine.exists():
            archive = path / "prior-engine"
            archive.mkdir(exist_ok=True)
            engine.rename(archive / str(len(list(archive.iterdir())) + 1))
        engine.mkdir()
        if s.method == "sks":
            from .search import run
        else:
            run = importlib.import_module(".baselines." + s.method, __package__).run
        result = run(s) if s.method in EVOLUTION else run(s, s.cfg["tasks"][0])
        if not any(s.count(t) for t in s.cfg["tasks"]):
            raise RuntimeError(f"{s.method} ended without producing a candidate")
        write(
            path / "complete.json",
            {
                "method": s.method,
                "termination": result,
                "calls": {
                    t: {p: s.count(t, p) for name, p in s.positions if name == t}
                    for t, _ in s.positions
                },
            },
        )


def run_all(a):
    cfg = configure(a)
    out = Path(cfg["output"])
    with lock(out / "manifest.lock"):
        freeze(out / "protocol.json", cfg)
    for m in cfg["methods"]:
        batches = (
            [("_portfolio", cfg["tasks"])] if m == "gepa" else [(n, [n]) for n in cfg["tasks"]]
        )
        for batch, tasks in batches:
            path = out / "units" / m / batch
            job = path / "job.json"
            with lock(path / "job.lock"):
                freeze(job, {**cfg, "method": m, "tasks": tasks})
            if (path / "complete.json").exists():
                continue
            print(f"{m}: {batch}", flush=True)
            py = cfg["evo_python"] if m in EVOLUTION else cfg["gpu_python"]
            roots = [ROOT]
            if m in EVOLUTION:
                vendor = {
                    "gepa": "gepa/src",
                    "evox": "skydiscover",
                    "kernelfoundry": "kernelfoundry",
                }[m]
                roots.append(Path(cfg["upstream"]) / vendor)
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                PYTHONPATH=os.pathsep.join(map(str, roots)),
                PYTHONHASHSEED="0",
            )
            subprocess.run([py, "-m", "sks", "_unit", str(job)], cwd=ROOT, env=env, check=True)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "_unit":
        return run_unit(Path(sys.argv[2]))
    a = parser().parse_args()
    if a.command == "tasks":
        for n, row in cohort().items():
            print(("score   " if row["paper"] else "run only") + "  " + n)
    elif a.command in ("fetch", "check"):
        base = a.upstream.resolve()
        sources.prepare(base, a.methods, fetch=a.command == "fetch")
        for row in cohort().values():
            reference(base / "kernelbench", row)
        print(
            f"Verified {len(sources.needed(a.methods))} upstream sources and {len(cohort())} KernelBench tasks."
        )
    elif a.command == "example":
        from .example import replay

        base = a.upstream.resolve()
        sources.prepare(base, ["sks"])
        replay(
            base,
            a.output.resolve(),
            a.gpu,
            interpreter(a.gpu_python) if a.gpu is not None else None,
        )
    elif a.command == "run":
        run_all(a)
    else:
        out = a.output.resolve()
        cfg = read(out / "protocol.json")
        names = [n for n in cfg["tasks"] if cohort()[n]["paper"]]
        if a.command == "finalize":
            if signature() != cfg["implementation"]:
                raise ValueError("Release differs from the frozen search protocol")
            for n in select(a.task, names):
                print("Finalizing " + n, flush=True)
                report.score_task(cfg, n, cfg["methods"])
        else:
            data = {}
            for n in names:
                path = out / "final" / n / "result.json"
                if not path.is_file():
                    raise ValueError(f"Missing final measurements: {n}. Run finalize first.")
                row = read(path)
                if row["task"] != n or set(row["methods"]) != set(cfg["methods"]):
                    raise ValueError(f"Incomplete final grid: {path}")
                data[n] = {m: r["speedup"] for m, r in row["methods"].items()}
            report.table(data, cfg["methods"])


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
