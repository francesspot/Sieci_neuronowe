"""Integrity, anti-leakage, and end-to-end verification tests."""

from __future__ import annotations

import json
import py_compile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.modeling_common import (
    EXCLUDED_TECHNOLOGIES,
    QUANTILE,
    TECH_SUM_COLS,
    feature_columns,
    prepare_labeled_dataset,
)
from src.technology_map import classify_company_text

ROOT = Path(__file__).resolve().parent.parent


class TestPipelineIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(ROOT / "config.yaml")
        cls.panel = pd.read_csv(cls.config.final_dataset, low_memory=False)
        cls.cy = cls.panel.drop_duplicates(["country_iso3", "year"]).sort_values(["country_iso3", "year"])

    def test_python_syntax_all_modules(self) -> None:
        py_files = [ROOT / "main.py", *sorted((ROOT / "src").glob("*.py"))]
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_two_stage_defense_classifier_rules(self) -> None:
        self.assertFalse(classify_company_text("Kingdom Rush", "games", "tower defense", "fun strategy game").is_defense_tech)
        self.assertFalse(classify_company_text("Smith Law", "legal", "", "criminal defense attorney").is_defense_tech)
        self.assertFalse(classify_company_text("GlowSkin", "cosmetics", "", "skin defense moisturizer").is_defense_tech)
        self.assertFalse(classify_company_text("GenericAI", "software", "saas", "ai workflow for retail").is_defense_tech)

        drone = classify_company_text("ShieldUAV", "hardware", "defense", "autonomous military drone for tactical reconnaissance")
        self.assertTrue(drone.is_defense_tech)
        self.assertEqual(drone.primary_technology, "Autonomous Systems & Robotics")

        cyber = classify_company_text("ZeroThreat", "security", "cybersecurity", "network security and threat detection platform")
        self.assertTrue(cyber.is_defense_tech)
        self.assertEqual(cyber.primary_technology, "Cybersecurity")

    def test_panel_keys_and_regions_clean(self) -> None:
        dups = int(self.panel.duplicated(subset=["country_iso3", "technology", "year"]).sum())
        self.assertEqual(dups, 0)
        self.assertEqual(int(self.panel["region"].isna().sum()), 0)

    def test_gdp_per_capita_realistic_scale(self) -> None:
        gdp_pc = self.cy["gdp_per_capita"].dropna()
        self.assertGreater(float(gdp_pc.median()), 1000.0)
        self.assertLess(float(gdp_pc.median()), 50000.0)
        self.assertLess(float(gdp_pc.max()), 300000.0)

    def test_no_cross_technology_or_gap_lag_leakage(self) -> None:
        # Earliest year per country must never inherit a lag1 from a prior technology's 2025/2026 row
        first_years = self.cy.sort_values(["country_iso3", "year"]).drop_duplicates("country_iso3", keep="first")
        self.assertTrue(first_years["military_spending_lag1"].isna().all())
        self.assertTrue(first_years["gdp_per_capita_lag1"].isna().all())

        # Verify exact calendar year t-1 alignment for USA
        usa = self.cy[self.cy["country_iso3"] == "USA"].set_index("year")
        for yr in (2005, 2008, 2011):
            if yr in usa.index and (yr - 1) in usa.index:
                self.assertAlmostEqual(
                    float(usa.loc[yr, "military_spending_lag1"]),
                    float(usa.loc[yr - 1, "military_spending"]),
                    places=6,
                )

    def test_consecutive_year_growth_only(self) -> None:
        # Any row where previous year (t-1) does not exist for that country must have NaN military_spending_growth
        has_yr = set(zip(self.cy["country_iso3"], self.cy["year"], strict=True))
        missing_prev = [
            (iso, yr)
            for iso, yr in zip(self.cy["country_iso3"], self.cy["year"], strict=True)
            if (iso, yr - 1) not in has_yr
        ]
        sub = self.cy.set_index(["country_iso3", "year"]).loc[missing_prev]
        self.assertTrue(sub["military_spending_growth"].isna().all())

    def test_funding_rounds_never_zero_filled(self) -> None:
        rnd = pd.read_csv(ROOT / "data/processed/funding_rounds_clean.csv")
        non_null = rnd["round_amount_usd"].dropna()
        self.assertTrue((non_null > 0).all())

    def test_ml_split_and_threshold_use_train_only(self) -> None:
        labeled, split, reliability, threshold = prepare_labeled_dataset(self.config)
        self.assertTrue(reliability.reliable)
        self.assertLess(max(split.train_years), min(split.test_years))
        train_df = labeled.loc[labeled["_train_mask"]]
        self.assertAlmostEqual(float(threshold), float(train_df["future_funding"].quantile(QUANTILE)), places=4)

    def test_features_exclude_target_and_future(self) -> None:
        cat_cols, num_cols, miss_cols = feature_columns()
        features = set(cat_cols + num_cols + miss_cols)
        self.assertTrue(features.isdisjoint({"future_funding", "target_high_funding", "year"}))

    def test_excluded_category_and_missing_counts(self) -> None:
        labeled, _, _, _ = prepare_labeled_dataset(self.config)
        self.assertFalse(labeled["technology"].isin(EXCLUDED_TECHNOLOGIES).any())
        self.assertFalse(labeled[list(TECH_SUM_COLS)].isna().any().any())

    def test_saved_metrics_are_complete(self) -> None:
        metrics = json.loads((self.config.outputs_models / "metrics.json").read_text(encoding="utf-8"))
        labeled, _, _, _ = prepare_labeled_dataset(self.config)
        n_test = int(labeled["_test_mask"].sum())
        for name in ("dummy", "decision_tree", "gaussian_nb", "mlp"):
            scores = metrics["test"][name]
            for key in ("accuracy", "precision", "recall", "f1_macro", "roc_auc"):
                self.assertTrue(0.0 <= scores[key] <= 1.0)
            self.assertEqual(int(np.sum(scores["confusion_matrix"])), n_test)
        self.assertGreater(metrics["mlp_seed_stability"]["f1_macro"]["std"], 0.0)


if __name__ == "__main__":
    unittest.main()
