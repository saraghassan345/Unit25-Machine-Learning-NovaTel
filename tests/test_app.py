"""Unit, edge-case and interface tests. Run:  python -m unittest -v tests.test_app"""
import unittest
from pathlib import Path

import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest

from churn.core import FEATURES, prepare, score, unseen_values

ROOT = Path(__file__).resolve().parent.parent
BUNDLE = joblib.load(ROOT / "churn" / "model.joblib")
SAMPLE = pd.read_csv(ROOT / "data" / "unseen_customers.csv")


def one(**changes):
    row = SAMPLE.iloc[[0]].copy()
    for key, value in changes.items():
        row[key] = [value]
    return row


class EdgeCases(unittest.TestCase):
    def test_01_new_customer(self):
        """E01 | tenure 0 | scored"""
        ranked, bad = score(BUNDLE, one(tenure=0))
        self.assertEqual((len(ranked), len(bad)), (1, 0))

    def test_02_upper_boundary(self):
        """E02 | tenure 120 and 121 | 120 accepted, 121 rejected"""
        self.assertEqual(len(score(BUNDLE, one(tenure=120))[0]), 1)
        self.assertEqual(len(score(BUNDLE, one(tenure=121))[1]), 1)

    def test_03_negative_charge(self):
        """E03 | charge -1 | rejected"""
        self.assertIn("monthly charge", score(BUNDLE, one(MonthlyCharges=-1))[1].problem.iloc[0])

    def test_04_text_number(self):
        """E04 | charge 'abc' | rejected"""
        self.assertEqual(len(score(BUNDLE, one(MonthlyCharges="abc"))[1]), 1)

    def test_05_blank_category(self):
        """E05 | blank contract | rejected"""
        self.assertEqual(len(score(BUNDLE, one(Contract=""))[1]), 1)

    def test_06_unseen_category(self):
        """E06 | new contract type | scored and warned"""
        ranked, _ = score(BUNDLE, one(Contract="Five year"))
        self.assertIn("Contract", unseen_values(BUNDLE["model"], ranked))

    def test_07_missing_column(self):
        """E07 | no tenure column | clear error"""
        with self.assertRaisesRegex(ValueError, "tenure"):
            prepare(SAMPLE.drop(columns="tenure"))

    def test_08_empty_file(self):
        """E08 | header only | clear error"""
        with self.assertRaises(ValueError):
            prepare(SAMPLE.head(0))

    def test_09_protected_attributes(self):
        """E09 | changing gender and age group | identical score"""
        a = score(BUNDLE, one(gender="Female", SeniorCitizen=0))[0].churn_risk.iloc[0]
        b = score(BUNDLE, one(gender="Male", SeniorCitizen=1))[0].churn_risk.iloc[0]
        self.assertEqual(a, b)
        self.assertNotIn("gender", FEATURES)

    def test_10_extreme_profiles(self):
        """E10 | loyal two-year customer scores below new month-to-month fibre customer"""
        loyal = one(tenure=72, Contract="Two year", InternetService="DSL", MonthlyCharges=50)
        risky = one(tenure=1, Contract="Month-to-month", InternetService="Fiber optic",
                    MonthlyCharges=95, PaymentMethod="Electronic check")
        self.assertLess(score(BUNDLE, loyal)[0].churn_risk.iloc[0],
                        score(BUNDLE, risky)[0].churn_risk.iloc[0])

    def test_11_ranking(self):
        """E11 | list sorted from highest risk"""
        ranked, _ = score(BUNDLE, SAMPLE)
        self.assertTrue(ranked.churn_risk.is_monotonic_decreasing)

    def test_12_input_untouched(self):
        """E12 | caller's data is not modified"""
        before = SAMPLE.copy()
        score(BUNDLE, SAMPLE)
        pd.testing.assert_frame_equal(before, SAMPLE)


class Interface(unittest.TestCase):
    def test_13_app_loads(self):
        """I13 | app opens with three tabs and no exception"""
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.tabs), 3)

    def test_14_single_customer(self):
        """I14 | button shows a risk and an action"""
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        app.button[0].click().run()
        self.assertEqual(len(app.success), 1)
        self.assertIn("Churn risk", [m.label for m in app.metric])


if __name__ == "__main__":
    unittest.main()
