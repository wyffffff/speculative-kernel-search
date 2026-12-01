"""Reconstruct one archived proposal with the public policy and official parent."""
from pathlib import Path
from .common import ROOT, atomic_text, cohort, read, reference, sha, write
from .policy import select_action, source_pair, validate_menu


def replay(upstream, output, gpu_id=None, gpu_python=None):
    fixture = read(ROOT / "examples/avgpool1d.json")
    row = cohort()[fixture["task"]]
    _, parent = reference(upstream / "kernelbench", row)
    menu = validate_menu(fixture["planning"], has_ancestor=False)
    choice, ranking = select_action(menu, [], [], fixture["budget"], recovery_aware=True)
    if choice["id"] != fixture["action"]:
        raise ValueError("The example selected a different search action")
    main, backup, error = source_pair(parent, fixture["generation"], choice["proposal"])
    if error:
        raise ValueError(error)
    for label, code in [("seed", parent), ("main", main), ("backup", backup)]:
        if sha(code) != fixture[label + "_sha256"]:
            raise ValueError("The archived " + label + " source did not reproduce")
        atomic_text(output / (label + ".py"), code)
    write(output / "decision.json", {"task": row["task"], "chosen": choice, "ranking": ranking})
    print(
        f"{row['task']}: {choice['id']}; seed, main and backup match the archived SHA-256 hashes."
    )
    if gpu_id is not None:
        from .gpu import batch, device_info

        cfg = {"gpu_python": gpu_python, "upstream": str(upstream), "gpu": device_info(gpu_id)[0]}
        val = batch(cfg, row, [(main, {})], output / "main-check")[0]
        if not val["correct"]:
            raise RuntimeError(f"The main program did not pass the GPU evaluator: {val['error']}")
        print(
            f"Main passed correctness and timing: {val['unrounded_latency_ms']:.4f} ms on {val['gpu_uuid']}"
        )
