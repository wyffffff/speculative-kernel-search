import unittest
import json
from sks.policy import apply_edits, hunks, on_ancestor, select_action, source_pair, validate_menu


def option(name, p, g, fb="none", rp=0, rg=0):
    return dict(
        id=name,
        core="change block scheduling",
        extra="alter width",
        fallback=fb,
        p=p,
        gain=g,
        rp=rp,
        rgain=rg,
    )


class PolicyTest(unittest.TestCase):
    def test_option_changes_only_first_ranking_and_disappears_at_last_slot(self):
        menu = [option("bundle1", 0.45, 10, "drop_extra", 0.9, 50), option("refine", 0.7, 11)]
        self.assertEqual(select_action(menu, [], [], 2, recovery_aware=False)[0]["id"], "refine")
        self.assertEqual(select_action(menu, [], [], 2, recovery_aware=True)[0]["id"], "bundle1")
        self.assertEqual(select_action(menu, [], [], 1, recovery_aware=True)[0]["id"], "refine")

    def test_low_value_recovery_never_bonus(self):
        menu = [option("bundle1", 0.45, 10, "drop_extra", 0.1, 3), option("refine", 0.7, 11)]
        best, ranking = select_action(menu, [], [], 2, recovery_aware=True)
        self.assertEqual(best["id"], "refine")
        self.assertEqual(ranking[0]["option"], 0)

    def test_feedback_updates_realized_action(self):
        menu = [option("bundle1", 0.8, 10), option("refine", 0.7, 10)]
        rows = [{"evidence": [["bundle", 0]]} for _ in range(3)]
        self.assertEqual(select_action(menu, rows, [], 3, recovery_aware=True)[0]["id"], "refine")

    def test_nonprefix_and_ancestral_replay(self):
        p = "warps = 8\nstride = 1\nwidth = 2\n"
        o = "warps = 4\nstride = 1\nwidth = 2\n"
        raw = json.dumps(
            dict(
                edits=[
                    dict(start=2, end=2, group="core", text="stride = 3"),
                    dict(start=3, end=3, group="extra", text="width = 4"),
                ]
            )
        )
        both, only, _ = source_pair(p, raw, {"fallback": "drop_extra"})
        self.assertEqual(both, "warps = 8\nstride = 3\nwidth = 4\n")
        self.assertEqual(only, "warps = 8\nstride = 3\nwidth = 2\n")
        self.assertEqual(
            source_pair(p, raw, {"fallback": "ancestor"}, o)[1],
            "warps = 4\nstride = 3\nwidth = 4\n",
        )
        self.assertIsNone(source_pair(p, raw, {"fallback": "ancestor"}, o + "stride = 1\n")[1])

    def test_overlap_is_not_a_controlled_edit(self):
        raw = json.dumps(
            dict(edits=[dict(start=1, end=1, group=k, text="i = 2") for k in ("core", "extra")])
        )
        with self.assertRaises(ValueError):
            hunks(raw, "i = 1\n", "drop_extra")

    def test_menu_and_forecast_validation(self):
        opts = [
            option(k, 0.5, 10, "drop_extra" if k.startswith("bundle") else "none")
            for k in ("bundle1", "bundle2", "refine", "explore")
        ]
        self.assertEqual(len(validate_menu(json.dumps({"options": opts}), False)), 4)
        opts[0]["fallback"] = "ancestor"
        with self.assertRaises(ValueError):
            validate_menu(json.dumps({"options": opts}), False)

    def test_recovered_source_competes_with_free_generation(self):
        plan = option("bundle1", 0.1, 2, "drop_extra", 0.9, 40)
        menu = [option("refine", 0.3, 5)]
        alt = {"proposal": plan, "slot": 2, "fallback_sha": "blob"}
        self.assertEqual(
            select_action(menu, [], [alt], 1, recovery_aware=False)[0]["id"], "recover"
        )


if __name__ == "__main__":
    unittest.main()
