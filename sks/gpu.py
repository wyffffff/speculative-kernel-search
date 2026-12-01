"""Serialize native measurements on the selected GPU; one interpreter per program."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

from .common import ROOT, atomic_text, freeze, lock, read, reference, sha, write


def device_info(device):
    cmd = [
        "nvidia-smi",
        "-i",
        str(device),
        "--query-gpu=uuid,name,driver_version",
        "--format=csv,noheader",
    ]
    uuid, name, driver = subprocess.check_output(cmd, text=True).strip().split(", ")
    if name != "NVIDIA GeForce RTX 4090":
        raise RuntimeError(f"The paper configuration requires RTX 4090, got {name}")
    return uuid, name, driver


def active(uuid):
    cmd = ["nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    return {int(x) for x in subprocess.check_output(cmd, text=True).split() if x.isdigit()}


def belongs_to(pid, worker):
    while pid > 1:
        if pid == worker:
            return True
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except FileNotFoundError:
            return True
    return False


def child_environment(uuid):
    # Model credentials stay in the controller. Generated GPU code runs in a separate process.
    allow = (
        "PATH",
        "HOME",
        "USER",
        "TMPDIR",
        "LANG",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "XDG_CACHE_HOME",
        "TORCH_EXTENSIONS_DIR",
        "TRITON_CACHE_DIR",
        "CUDA_DEVICE_ORDER",
    )
    env = {k: os.environ[k] for k in allow if k in os.environ}
    env.update(
        PYTHONPATH=str(ROOT),
        CUDA_VISIBLE_DEVICES=uuid,
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PYTHONDONTWRITEBYTECODE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    return env


def _one(cfg, uuid, request, folder):
    folder.mkdir(parents=True, exist_ok=True)
    param = folder / "request.json"
    result = folder / "observation.json"
    write(param, request)
    deadline = time.monotonic() + (
        1200 if request["is_reference"] or request.get("action") else 180
    )
    with (folder / "worker.log").open("wb") as log:
        proc = subprocess.Popen(
            [cfg["gpu_python"], "-m", "sks.worker", str(param), str(result)],
            cwd=folder,
            env=child_environment(uuid),
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while proc.poll() is None:
                foreign = sorted(pid for pid in active(uuid) if not belongs_to(pid, proc.pid))
                if foreign:
                    write(
                        folder / "interference.json",
                        {"gpu": uuid, "worker": proc.pid, "other_pids": foreign},
                    )
                    raise RuntimeError(
                        f"GPU interference from {foreign}; retry the uncommitted batch: {folder}"
                    )
                if time.monotonic() > deadline:
                    break
                time.sleep(0.8)
        finally:
            # Inductor can leave helpers in this worker's private process group after its leader exits.
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    if proc.returncode == 0 and result.is_file():
        return read(result)
    if request.get("action") == "reference_time" and request["torch_compile"]:
        return {"reference_valid": False, "error": f"Inductor worker exited {proc.returncode}"}
    log_text = (folder / "worker.log").read_text(errors="replace")[-2400:]
    if (
        request["is_reference"]
        or request.get("action")
        or "Traceback (most recent call last)" in log_text
    ):
        raise RuntimeError(f"Worker infrastructure error. See {folder/'worker.log'}\n{log_text}")
    return {
        "correct": False,
        "status": "failed",
        "gpu_uuid": uuid,
        "source_sha256": request["code_sha"],
        "error": f"Candidate process exit or timeout {proc.returncode}",
    }


def batch(cfg, info, programs, folder):
    """Run all specs on one card. A partial or interfered batch is rerun as a unit."""
    folder = Path(folder)
    original = reference(Path(cfg["upstream"]) / "kernelbench", info)[1]
    specs = []
    for source, options in programs:
        key = sha(source)
        p = folder / "sources" / f"{key}.py"
        if not p.exists():
            atomic_text(p, source)
        specs.append(
            {
                "row": info,
                "data": str(Path(cfg["upstream"]) / "kernelbench"),
                "upstream": cfg["upstream"],
                "code": str(p),
                "code_sha": key,
                "is_reference": source == original,
                "seed": 42,
                **options,
            }
        )
    with lock(folder / "batch.lock"):
        freeze(folder / "specs.json", specs)
        dest = folder / "results.json"
        if dest.exists():
            return read(dest)
        uuid, _, _ = device_info(cfg["gpu"])
        with lock(Path(tempfile.gettempdir()) / f"sks-{os.getuid()}-{uuid}.lock"):
            if active(uuid):
                raise RuntimeError(f"{uuid} is occupied. Resume this run on the assigned idle GPU.")
            attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=folder))
            values = [_one(cfg, uuid, spec, attempt / str(i)) for i, spec in enumerate(specs)]
        write(dest, values)
        return values
