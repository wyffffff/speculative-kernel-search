import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sks.common import atomic_text, sha, write
from sks.report import score_task


class ReportingTest(unittest.TestCase):
    def test_fallback_uses_search_selection_and_both_independent_measurements(self):
        name = "L1_44_Average_Pooling_1D.py"
        methods = ["sks", "greedy", "gepa"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"output": tmp, "upstream": tmp}
            write(root / "seeds" / name / "results.json", [{"unrounded_latency_ms": 10}])
            for method, ms in zip(methods, [8, 12, 7]):
                unit = root / "units" / method / ("_portfolio" if method == "gepa" else name)
                write(unit / "complete.json", {})
                key = sha(method)
                folder = unit / "measure" / name / ("001-" + key[:20])
                write(
                    folder / "value.json",
                    {"ms": ms, "slot": 1, "correct": True, "source_sha256": key},
                )
                atomic_text(folder / "sources" / (key + ".py"), method)

            def measure(cfg, row, specs, folder):
                result = []
                for source, opts in specs:
                    if opts.get("action") == "reference_time":
                        result.append({"reference_valid": True, "stats": {"mean": 10}})
                    else:
                        ok = source != "gepa" or opts["seed"] != 149
                        result.append(
                            {"correct": ok, "official": {"runtime": 12 if source == "sks" else 2}}
                        )
                return result

            with patch("sks.common.reference", return_value=("ref", "seed")), patch(
                "sks.gpu.batch", side_effect=measure
            ):
                scores = score_task(cfg, name, methods)
            self.assertTrue(math.isclose(scores["sks"], 10 / 12))
            self.assertEqual(scores["greedy"], 1)
            self.assertEqual(scores["gepa"], 1)
