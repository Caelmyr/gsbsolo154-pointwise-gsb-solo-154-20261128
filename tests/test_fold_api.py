"""End-to-end Flask checks for the fold reconstruction workbench."""

import json
import tempfile
import unittest

from foliotrace.web import create_app
from foliotrace import fold_demo


class FoldApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        app = create_app(self.tmp.name)
        app.testing = True
        self.client = app.test_client()
        created = self.client.post("/api/workspaces/fold-demo").get_json()
        self.workspace_id = created["id"]
        overview = self.client.get(f"/api/workspaces/{self.workspace_id}").get_json()
        self.captures = overview["captures"]
        self.transmitted = next(c for c in self.captures if c["measurement"]["light_mode"] == "transmitted")
        self.folded = next(c for c in self.captures
                           if "Folded reflected" in c["measurement"]["name"])
        self.params = {
            "panel_count": 4, "panel_width_px": fold_demo.PANEL_WIDTH,
            "margin_x_px": fold_demo.MARGIN_X,
            "creases": fold_demo.CREASE_MARKS, "sites": fold_demo.INSPECTION_SITES,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_tools_include_fold_operations(self):
        tools = self.client.get("/api/tools").get_json()["tools"]
        self.assertIn("fold-plan", tools)
        self.assertIn("fold-colour", tools)

    def test_save_fold_plan_finding(self):
        body = {"operation": "fold-plan", "captures": [self.transmitted["id"]],
                "params": self.params, "save": True}
        response = self.client.post(f"/api/workspaces/{self.workspace_id}/measure", json=body)
        self.assertEqual(response.status_code, 201)
        result = response.get_json()
        self.assertEqual(result["operation"], "fold-plan")
        self.assertTrue(result["report"]["decision"]["usable"])
        self.assertEqual(len(result["report"]["steps"]), 3)

    def test_fold_colour_finding_blocks_verify_on_mismatch(self):
        body = {"operation": "fold-colour",
                "captures": [self.transmitted["id"], self.folded["id"]],
                "params": self.params, "save": True}
        result = self.client.post(f"/api/workspaces/{self.workspace_id}/measure", json=body).get_json()
        result_id = result["id"]
        self.assertFalse(result["report"]["decision"]["usable"])
        detail = self.client.get(f"/api/results/{result_id}").get_json()
        self.assertFalse(detail["review"]["eligibility"]["eligible"])
        review = self.client.post(f"/api/results/{result_id}/review",
                                  json={"status": "verified", "reviewer": "AB", "revision": 0})
        self.assertEqual(review.status_code, 400)

    def test_matching_fold_colour_allows_verify_and_reproduces(self):
        matching_sites = [{**site, "expected_rgb": fold_demo.SITE_A_PHOTOGRAPHED}
                          if site["name"] == "face-alpha" else site
                          for site in fold_demo.INSPECTION_SITES]
        params = {**self.params, "sites": matching_sites}
        body = {"operation": "fold-colour",
                "captures": [self.transmitted["id"], self.folded["id"]],
                "params": params, "save": True}
        result = self.client.post(f"/api/workspaces/{self.workspace_id}/measure", json=body).get_json()
        result_id = result["id"]
        self.assertTrue(result["report"]["decision"]["usable"])
        detail = self.client.get(f"/api/results/{result_id}").get_json()
        self.assertTrue(detail["review"]["eligibility"]["eligible"])
        review = self.client.post(f"/api/results/{result_id}/review",
                                  json={"status": "verified", "reviewer": "AB", "revision": 0})
        self.assertEqual(review.status_code, 201)
        reproduce = self.client.post(f"/api/results/{result_id}/reproduce", json={}).get_json()
        self.assertTrue(reproduce["match"])

    def test_fold_light_comparison_still_available(self):
        # The original paired fold-light operation must remain functional.
        flat_reflected = next(c for c in self.captures if c["measurement"]["name"].endswith("Flat reflected surface"))
        body = {"operation": "fold-light",
                "captures": [self.transmitted["id"], flat_reflected["id"]],
                "params": {"points": [[20, 30], [280, 30], [280, 100], [20, 100]]},
                "save": False}
        response = self.client.post(f"/api/workspaces/{self.workspace_id}/measure", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertIn("statistics", response.get_json()["report"])


if __name__ == "__main__":
    unittest.main()
