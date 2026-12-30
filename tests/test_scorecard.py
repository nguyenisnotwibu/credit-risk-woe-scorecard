import json
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestCreditScorecard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        res = subprocess.run([sys.executable, str(ROOT / "src" / "credit_scorecard_ml.py")], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stderr)

    def test_woe_scorecard_metrics_and_svg(self) -> None:
        report = json.loads((ROOT / "data" / "credit_model_evaluation.json").read_text(encoding="utf-8"))
        lr = report["models_benchmark"]["woe_weighted_logistic_scorecard"]
        self.assertGreaterEqual(lr["roc_auc"], 0.70)
        self.assertGreaterEqual(lr["ks_statistic"], 0.30)
        ET.fromstring((ROOT / "assets" / "credit_scorecard_tiers.svg").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
