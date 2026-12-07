"""Unit tests for ML cold-start demand forecasting and dynamic price tiers."""
from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import MagicMock

from fastapi import HTTPException
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.main import app
from app import db
from app.services import ml_forecast


class TestMLForecastAndDynamicTiers(unittest.TestCase):
    def test_dynamic_tiers_lookup_and_mapping(self):
        all_tiers = ml_forecast.get_dynamic_tiers()
        self.assertIn("sunflower_oil", all_tiers)
        self.assertIn("sona_masoori_rice", all_tiers)
        self.assertIn("ragi", all_tiers)

        oil = ml_forecast.get_dynamic_tiers("cooking-oil")
        self.assertEqual(oil["unit"], "litre")
        self.assertEqual(len(oil["price_tiers"]), 4)

        pool_tiers = ml_forecast.get_dynamic_tiers_for_pool("sona-masoori-rice")
        self.assertIsNotNone(pool_tiers)
        self.assertEqual(pool_tiers[0]["from_qty"], 0)
        self.assertIsNone(pool_tiers[-1]["to_qty"])

        self.assertIsNone(ml_forecast.get_dynamic_tiers_for_pool("non-existent-item"))
        with self.assertRaises(HTTPException) as ctx:
            ml_forecast.get_dynamic_tiers("non-existent-item")
        self.assertEqual(ctx.exception.status_code, 404)

    def test_ml_tier_fallback_anchored_to_base_price(self):
        tiers = ml_forecast.resolve_dynamic_tiers_for_product(
            name="Cooking oil (sunflower)",
            category="Cooking oil",
            base_price=160.0,
        )
        self.assertIsNotNone(tiers)
        self.assertEqual(len(tiers), 4)
        self.assertEqual(tiers[0]["from_qty"], 0)
        self.assertEqual(tiers[0]["price"], 160.0)
        # Subsequent tiers strictly decrease
        for i in range(1, len(tiers)):
            self.assertLess(tiers[i]["price"], tiers[i - 1]["price"])

        # Non-ML product returns None so caller falls back to flat base_price
        self.assertIsNone(
            ml_forecast.resolve_dynamic_tiers_for_product(
                name="Amul Milk",
                category="Milk and dairy",
                base_price=50.0,
            )
        )

    def test_cold_start_forecast_known_test_village(self):
        res = ml_forecast.forecast_village(None, "v_09", year_month="2026-11")
        self.assertEqual(res["village_id"], "v_09")
        self.assertEqual(res["village_name"], "Tekal_Dry")
        self.assertEqual(res["year_month"], "2026-11")
        self.assertEqual(len(res["forecasts"]), 13)

        by_pg = {item["product_group"]: item for item in res["forecasts"]}
        # Seasonal fertilizers should be gated to 0 in November
        self.assertEqual(by_pg["urea-fertiliser"]["pred_qty"], 0.0)
        self.assertEqual(by_pg["dap-fertiliser"]["pred_qty"], 0.0)

        oil = by_pg["cooking-oil"]
        self.assertGreater(oil["pred_qty"], 0.0)
        self.assertIsNotNone(oil["dynamic_tier_status"])
        self.assertGreater(len(oil["brands"]), 0)
        total_share = sum(b["pred_brand_share"] for b in oil["brands"])
        self.assertAlmostEqual(total_share, 1.0, places=3)

    def test_cold_start_forecast_new_db_village(self):
        mock_db = MagicMock()
        mock_db.villages.find_one.return_value = {
            "_id": 99,
            "name": "Nandi_Test_Village",
            "village_code": "NTV",
        }
        mock_db.households.count_documents.return_value = 65

        res = ml_forecast.forecast_village(mock_db, "99", year_month="2026-11")
        self.assertEqual(res["village_id"], "99")
        self.assertEqual(res["village_name"], "Nandi_Test_Village")
        self.assertEqual(res["verified_households"], 65)
        self.assertEqual(len(res["forecasts"]), 13)

    def test_forecast_http_routes(self):
        mock_db = MagicMock()
        app.dependency_overrides[db.get_db] = lambda: mock_db
        try:
            client = TestClient(app, raise_server_exceptions=True)

            r_tiers = client.get("/api/forecast/tiers")
            self.assertEqual(r_tiers.status_code, 200)
            self.assertIn("sunflower_oil", r_tiers.json())

            r_oil = client.get("/api/forecast/tiers/cooking-oil")
            self.assertEqual(r_oil.status_code, 200)
            self.assertEqual(r_oil.json()["unit"], "litre")

            r_fc = client.get("/api/forecast/v_09?year_month=2026-11")
            self.assertEqual(r_fc.status_code, 200)
            body = r_fc.json()
            self.assertEqual(body["village_name"], "Tekal_Dry")
            self.assertEqual(len(body["forecasts"]), 13)
        finally:
            app.dependency_overrides.pop(db.get_db, None)


if __name__ == "__main__":
    unittest.main()
