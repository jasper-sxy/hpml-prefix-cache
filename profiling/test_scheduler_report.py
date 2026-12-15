"""Offline checks with synthetic measurements."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profiling.scheduler_report import CONFIG, analyze, summarize


class SchedulerReportTests(unittest.TestCase):
    def test_active_only(self):
        rows = summarize(["1\t0\t3000\t4000", "2\t4\t1000\t2000"])
        self.assertEqual(rows["active_calls"], 1)
        self.assertEqual(rows["calls"], 2)
        self.assertEqual(rows["cpu_mean_us"], 1)
        self.assertEqual(rows["wall_p99_us"], 2)
        with self.assertRaises(ValueError):
            summarize(["1\t1\t0\t0", "3\t1\t0\t0"])
        with self.assertRaises(ValueError):
            summarize(["1\t0\t0\t0"])

    def test_pairs(self):
        cfg = yaml.safe_load(CONFIG.read_text())
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "missing runs"):
                analyze(root)
            for row in cfg["runs"]:
                d = root / row["label"]
                d.mkdir()
                info = dict(label=row["label"], status="done", config={**cfg["defaults"], **row})
                (d / "experiment.json").write_text(json.dumps(info))
                cpu = 1000 if row["policy"] == "lru" else 3000
                (d / "scheduler_timing.tsv").write_text(f"1\t10\t{cpu}\t5000\n")
            result = analyze(root)
            self.assertEqual(len(result["runs"]), 6)
            self.assertEqual(result["df_minus_lru"]["cpu_mean_us"]["by_seed"], [2, 2, 2])
            self.assertEqual(result["df_minus_lru"]["wall_mean_us"]["mean"], 0)


if __name__ == "__main__":
    unittest.main()
