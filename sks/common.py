"""Small, dependency-free utilities shared with the offline table command."""
import ast
import hashlib
import io
import json
import os
import re
import tempfile
import tokenize
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("sks", "greedy", "gepa", "ksearch", "evox", "kernelfoundry", "kernelband")
EVOLUTION = {"gepa", "evox", "kernelfoundry"}


def read(path):
    return json.loads(Path(path).read_bytes())


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(text.encode("utf-8"))
        tmp = f.name
    os.replace(tmp, path)


def write(path, value):
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(
                f"Inputs differ from the saved run at {path}. Choose a fresh output directory."
            )
    else:
        write(path, value)


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest(value):
    return sha(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


@contextmanager
def lock(path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def cohort():
    return {r["task"]: r for r in read(ROOT / "configs/cohort.json")}


def reference(data, row):
    path = Path(data) / "KernelBench" / f"level{row['level']}" / row["task"].split("_", 1)[1]
    src = path.read_text(encoding="utf-8")
    if sha(src) != row["sha256"]:
        raise ValueError(f"KernelBench source hash mismatch: {path}")
    tokens = tokenize.generate_tokens(io.StringIO(src).readline)
    seed = tokenize.untokenize(
        t._replace(string="ModelNew") if t.type == tokenize.NAME and t.string == "Model" else t
        for t in tokens
    )
    return src, seed


def extract(raw):
    code = raw.strip()
    if code.startswith("```"):
        matches = re.findall(r"```(?:python|py)?\s*\n([\s\S]*?)```", code)
        if len(matches) != 1:
            raise ValueError("Expected one complete module")
        code = matches[0].strip()
    if not code or len(code.encode()) > 200000:
        raise ValueError("Empty/oversize module")
    ast.parse(code)
    return code + "\n"


def extract_module(text):
    """Evolution adapters use the upstream fence parser, including its whitespace."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n([\s\S]*?)```", text)
    if len(blocks) > 1:
        raise ValueError("Expected a single complete module")
    source = blocks[0] if blocks else text
    if not source.strip() or len(source.encode()) > 200000:
        raise ValueError("Empty or oversized module")
    ast.parse(source)
    return source


class BudgetExhausted(RuntimeError):
    pass


class ModelLimit(BaseException):
    """Propagate the slot limit through upstream controllers that catch Exception."""
