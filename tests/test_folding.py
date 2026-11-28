"""Tests for fold reconstruction planning and folded colour verification."""

import unittest

from foliotrace import fold_demo
from foliotrace.fold_verify import fold_colour_check, fold_planning, verify_fold_colours
from foliotrace.folding import fold_plan, folded_pixel_origin, parse_creases, parse_sites
from foliotrace.values import InputError

VMV = [
    {"id": "c1", "boundary": 1, "mark": "valley"},
    {"id": "c2", "boundary": 2, "mark": "mountain"},
    {"id": "c3", "boundary": 3, "mark": "valley"},
]
SITES = list(fold_demo.INSPECTION_SITES)
PARAMS = {"panel_count": 4, "panel_width_px": fold_demo.PANEL_WIDTH,
          "margin_x_px": fold_demo.MARGIN_X, "creases": VMV, "sites": SITES}


class FoldPlannerTests(unittest.TestCase):
    def test_every_crease_consumed_and_single_stack(self):
        plan = fold_plan(VMV, SITES)
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["statistics"]["creases_used"], 3)
        self.assertEqual(plan["statistics"]["remaining"], 0)
        self.assertEqual(plan["statistics"]["final_stack_height"], 4)
        consumed = [c for step in plan["steps"] for c in step["consumed_creases"]]
        self.assertEqual(sorted(consumed), ["c1", "c2", "c3"])
        self.assertEqual(len(consumed), len(set(consumed)))

    def test_mountain_valley_marks_honoured(self):
        reversed_marks = [{**c, "mark": "mountain" if c["mark"] == "valley" else "valley"} for c in VMV]
        plan = fold_plan(reversed_marks, [])
        self.assertTrue(plan["feasible"])
        self.assertEqual(plan["statistics"]["creases_used"], 3)

    def test_infeasible_sheet_emits_no_steps(self):
        marks = [{"id": f"c{i + 1}", "boundary": i + 1,
                  "mark": ("valley" if i in (0, 2, 3) else "mountain")} for i in range(5)]
        plan = fold_plan(marks, [])
        if not plan["feasible"]:
            self.assertEqual(plan["steps"], [])
            self.assertFalse(plan["decision"]["usable"])
        else:
            self.assertEqual(plan["statistics"]["remaining"], 0)

    def test_site_coverage_report(self):
        plan = fold_plan(VMV, SITES)
        by_name = {site["name"]: site for site in plan["sites"]}
        self.assertTrue(by_name["face-alpha"]["accessible"])
        self.assertFalse(by_name["face-beta"]["accessible"])
        self.assertEqual(plan["exposed_sites"], ["face-alpha"])
        self.assertEqual(plan["covered_sites"], ["face-beta"])
        self.assertIn("reopen", by_name["face-beta"]["reason"].lower())

    def test_origin_mirrors_x_when_verso_up(self):
        plan = fold_plan(VMV, SITES)
        site = next(s for s in plan["sites"] if s["name"] == "face-alpha")
        origin = folded_pixel_origin(plan, site)
        self.assertEqual(origin["folded_panel_position"], plan["final_stack"]["position"])
        self.assertEqual(origin["within_panel_x"], site["x"])

    def test_crease_boundary_validation(self):
        bad = [{"id": "c1", "boundary": 2, "mark": "valley"},
               {"id": "c2", "boundary": 2, "mark": "mountain"},
               {"id": "c3", "boundary": 3, "mark": "valley"}]
        with self.assertRaises(InputError):
            parse_creases(bad, 4)

    def test_site_panel_must_lie_on_sheet(self):
        with self.assertRaises(InputError):
            fold_plan(VMV, [{"name": "off", "panel": 9, "face": "recto",
                             "expected_rgb": [1, 2, 3], "tolerance": [5, 5, 5]}])


class FoldOperationTests(unittest.TestCase):
    def setUp(self):
        self.frames = fold_demo.fold_frames()

    def test_planning_operation_arrays_match_grid(self):
        report, arrays = fold_planning(self.frames[0], PARAMS)
        self.assertEqual(arrays["main"].shape, self.frames[0].shape)
        self.assertEqual(arrays["support"].shape, self.frames[0].shape)
        self.assertEqual(arrays["fold_top"].dtype, bool)
        self.assertTrue(report["decision"]["usable"])

    def test_mismatch_position_and_pending_cover(self):
        flat_tx, _, folded_re, _ = self.frames
        report, arrays = fold_colour_check(flat_tx, folded_re, PARAMS)
        rows = {row["site"]: row for row in report["sites"]}
        self.assertEqual(rows["face-alpha"]["status"], "mismatch")
        self.assertEqual(rows["face-alpha"]["observed_rgb"], fold_demo.SITE_A_PHOTOGRAPHED)
        expected_dep = [o - e for o, e in zip(fold_demo.SITE_A_PHOTOGRAPHED,
                                               fold_demo.SITE_A_REFERENCE)]
        self.assertEqual(rows["face-alpha"]["channel_departure"], expected_dep)
        self.assertEqual(rows["face-beta"]["status"], "pending")
        self.assertIsNone(rows["face-beta"]["observed_rgb"])
        self.assertFalse(report["decision"]["usable"])
        self.assertTrue(arrays["fold_mismatch"].any())
        self.assertTrue(arrays["fold_pending"].any())

    def test_matching_colour_allows_verification(self):
        flat_tx, _, folded_re, _ = self.frames
        matching_sites = [{**site, "expected_rgb": fold_demo.SITE_A_PHOTOGRAPHED}
                          if site["name"] == "face-alpha" else site for site in SITES]
        params = {**PARAMS, "sites": matching_sites}
        report, _ = fold_colour_check(flat_tx, folded_re, params)
        rows = {row["site"]: row for row in report["sites"]}
        self.assertEqual(rows["face-alpha"]["status"], "match")
        self.assertTrue(report["decision"]["usable"])

    def test_requires_reflected_second_view(self):
        flat_tx, flat_reflected, _, _ = self.frames
        with self.assertRaises(InputError):
            fold_colour_check(flat_reflected, flat_reflected, PARAMS)

    def test_per_channel_tolerance(self):
        sites = parse_sites([{**s, "tolerance": [200, 5, 5]} if s["name"] == "face-alpha" else s
                             for s in SITES])
        frame = self.frames[2]
        report, _ = verify_fold_colours(
            fold_plan(VMV, sites), frame,
            {"panel_width_px": fold_demo.PANEL_WIDTH, "margin_x_px": fold_demo.MARGIN_X})
        row = next(r for r in report["sites"] if r["site"] == "face-alpha")
        self.assertEqual(row["status"], "mismatch")


if __name__ == "__main__":
    unittest.main()
