"""Fetch exact upstream revisions, or verify an existing source export."""
from pathlib import Path
import subprocess
import tempfile

from .common import ROOT, read, sha


def needed(methods):
    mapping = {
        "gepa": "gepa",
        "evox": "skydiscover",
        "kernelfoundry": "kernelfoundry",
        "kernelband": "kernelband",
        "ksearch": "ksearch",
    }
    return ["kernelbench"] + [mapping[m] for m in methods if m in mapping]


def verify(path, pin):
    if (path / ".git").exists():
        head = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != pin["commit"]:
            raise ValueError(f"Expected {pin['commit']} at {path}, found {head}")
    for name, expected in pin["files"].items():
        file = path / name
        if not file.is_file() or sha(file.read_text(encoding="utf-8")) != expected:
            raise ValueError(f"Missing or changed upstream file: {file}")


def prepare(base, methods, fetch=False):
    pins = read(ROOT / "configs/sources.json")
    for name in needed(methods):
        pin = pins[name]
        path = base / name
        if fetch and not path.exists():
            base.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="fetch-", dir=base) as tmp:
                work = Path(tmp) / "source"
                subprocess.run(["git", "init", "-q", str(work)], check=True)
                subprocess.run(
                    ["git", "-C", str(work), "remote", "add", "origin", pin["url"]], check=True
                )
                subprocess.run(
                    ["git", "-C", str(work), "fetch", "--depth=1", "origin", pin["commit"]],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(work), "checkout", "--detach", "FETCH_HEAD"], check=True
                )
                verify(work, pin)
                work.rename(path)
        verify(path, pin)
