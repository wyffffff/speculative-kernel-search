"""Fresh-process KernelBench evaluation; call via python -m sks.worker."""
import ast
import json
import math
import os
import statistics
import sys


def worker(req, dest):
    from sks.common import read, reference, sha, write
    from pathlib import Path
    import torch

    # Only this entry imports torch/CUDA. Both baseline and candidate use official weights, inputs and trials.
    spec = read(req)
    data = Path(spec["data"])
    ref, seed = reference(data, spec["row"])
    code = Path(spec["code"]).read_text(encoding="utf8")
    if sha(code) != spec["code_sha"]:
        raise ValueError("Worker input source changed")
    sys.path.insert(0, str(data / "src"))
    from kernelbench import eval as kb, timing
    from kernelbench.kernel_static_checker import validate_kernel_static

    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    name = torch.cuda.get_device_name(0)
    if name != "NVIDIA GeForce RTX 4090":
        raise ValueError("Unexpected GPU " + name)
    if spec.get("action") == "hardware":
        sys.path.insert(0, str(Path(spec["upstream"]) / "kernelband"))
        from kernelband.agents.optim_agent import OptimAgent

        write(dest, OptimAgent._get_hardware_info(None, 0))
        return
    if spec.get("action") == "reference_time":
        use_compile = spec["torch_compile"]
        samples = []
        get_stats = timing.get_timing_stats

        def capture(v, *a, **kw):
            samples.extend(float(x) for x in v)
            return get_stats(v, *a, **kw)

        timing.get_timing_stats = capture
        stats = timing.measure_ref_program_time(
            ref_arch_name=spec["row"]["task"],
            ref_arch_src=ref,
            num_trials=100,
            timing_method="cuda_event",
            use_torch_compile=use_compile,
            torch_compile_backend="inductor",
            torch_compile_options="default",
            device=torch.device("cuda:0"),
            precision="fp32",
        )
        ok = bool(
            stats and len(samples) == 100 and all(math.isfinite(x) and x > 0 for x in samples)
        )
        write(
            dest,
            dict(
                status="passed" if ok else "unavailable",
                reference_valid=ok,
                stats=stats,
                samples_ms=samples,
                baseline="inductor_default" if use_compile else "eager",
                gpu_uuid=gpu,
            ),
        )
        return
    if spec.get("action") == "profile":
        sys.path.insert(0, str(Path(spec["upstream"]) / "kernelband"))
        from kernelband.pruning.ncu_profiler import NCUProfiler

        profiler = NCUProfiler(cache_dir=str(Path(dest).parent / "ncu"))

        def driver(best_code, kernel_name):
            # The upstream parser, cache, measurements and hardware signature remain in use.
            tail = (
                "\nimport runpy, torch\nif __name__ == '__main__':\n"
                "    ref = runpy.run_path("
                + repr(
                    str(
                        data
                        / "KernelBench"
                        / ("level" + str(spec["row"]["level"]))
                        / spec["row"]["task"].split("_", 1)[1]
                    )
                )
                + ")\n"
                "    torch.manual_seed(42)\n"
                "    args = ref['get_init_inputs']()\n"
                "    model = ModelNew(*[a.cuda() if torch.is_tensor(a) else a for a in args]).cuda()\n"
                "    xs = [a.cuda() if torch.is_tensor(a) else a for a in ref['get_inputs']()]\n"
                "    with torch.no_grad():\n        model(*xs)\n    torch.cuda.synchronize()\n"
            )
            return best_code + tail

        profiler._generate_kernel_script = driver
        p = profiler.profile_best_code(
            kernel_name=spec["row"]["task"], best_code=code, iteration=spec["iteration"]
        )
        write(dest, dict(profile=vars(p) if p is not None else None, gpu_uuid=gpu))
        return
    out = {
        "correct": False,
        "status": "failed",
        "gpu_uuid": gpu,
        "gpu_name": name,
        "source_sha256": spec["code_sha"],
        "speedup_factor": None,
        "synthetic_fixture": False,
        "seed": spec["seed"],
        "case_contract": {"cases": 1},
    }
    error = None
    if code != seed:
        try:
            tree = ast.parse(code)
            if not any(isinstance(n, ast.ClassDef) and n.name == "ModelNew" for n in tree.body):
                raise ValueError("Expected ModelNew")
            good, errors, warnings = validate_kernel_static(
                code, backend="triton", precision="fp32"
            )
            out["static_warnings"] = warnings
            if not good:
                raise ValueError(" | ".join(errors))
        except (SyntaxError, ValueError) as exc:
            error = str(exc)
    samples = []
    get_stats = timing.get_timing_stats

    def record(values, *args, **kwargs):
        samples.append([float(v) for v in values])
        return get_stats(values, *args, **kwargs)

    timing.get_timing_stats = record
    if error is None:
        try:
            result = kb.eval_kernel_against_ref(
                ref,
                code,
                seed_num=spec["seed"],
                num_correct_trials=5,
                num_perf_trials=100,
                measure_performance=True,
                timing_method="cuda_event",
                device=torch.device("cuda:0"),
                backend="triton",
                precision=torch.float32,
                build_dir=str(Path(dest).parent / "build"),
                check_for_excessive_speedup=True,
            )
            if result is None:
                raise RuntimeError("Official evaluator returned no result")
            out["official"] = json.loads(json.dumps(vars(result), default=str))
            if (
                not result.correctness
                or len(samples) < 2
                or min(result.runtime, result.ref_runtime) <= 0
            ):
                error = str(result.metadata)
            else:
                if not all(
                    len(s) == 100 and all(math.isfinite(t) and t > 0 for t in s)
                    for s in samples[:2]
                ):
                    raise ValueError("Missing official raw timing trials")
                ms, base = (statistics.fmean(s) for s in samples[:2])
                out.update(
                    correct=True,
                    status="passed",
                    latency_ms=ms,
                    unrounded_latency_ms=ms,
                    reference_latency_ms=base,
                    speedup_factor=base / ms,
                    samples_ms=samples[:2],
                )
        except (
            RuntimeError,
            ValueError,
            AssertionError,
            TypeError,
            ImportError,
            OSError,
            AttributeError,
            IndexError,
            KeyError,
        ) as exc:
            error = f"{type(exc).__name__}: {exc}"
    if error is not None:
        out["error"] = error[-4000:]
        out["cuda_oom"] = (
            "cuda" in error.lower() and "out of memory" in error.lower()
        ) or "torch.outofmemoryerror" in error.lower()
        out["reference_dtype_incompatible"] = bool(
            spec["is_reference"]
            and any(
                k in error.lower()
                for k in (
                    "expected scalar type long but found float",
                    "expected scalar type long but got float",
                    "expected condition to be a boolean tensor",
                    "only supports integer dtypes for index",
                )
            )
        )
    write(dest, out)


if __name__ == "__main__":
    worker(*sys.argv[1:])
