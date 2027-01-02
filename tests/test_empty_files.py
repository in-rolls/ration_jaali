"""Synthetic manifests only. No bucket, photos or real records."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from jaali import cluster_review, exact, forensics, issues, report


class TestEmptyFiles(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.manifest = self.out / "manifest.parquet"

    def group(self, sizes):
        n = len(sizes)
        frame = pd.DataFrame(
            {
                "name": [f"{i}.jpg" for i in range(n)],
                "card_id": [str(i) for i in range(n)],
                "content_type": "image/jpeg",
                "md5": ["blank" if size in (0, 2) else "other" for size in sizes],
                "size": pd.array(sizes, dtype="Int64"),
                "crc32c": "test",
            }
        )
        frame.to_parquet(self.manifest)
        return exact.find_exact(self.manifest, self.out)

    def summarize(self):
        # One repeated key distinguishes a count of joined rows from a file count.
        pd.DataFrame(
            {
                "Ration_Card_Number": [0, 1, 2, 3, 3],
                "Card_Type": "APL",
                "Applicant_Name": "-",
                "Father_Name": "-",
                "FPS_Code": 0,
                "Village_Code": 0,
                "District_Code": 0,
            }
        ).to_csv(self.out / forensics.RC, index=False)
        return forensics.run(self.out, self.out)

    def test_only_empty_objects(self):
        count, excess, groups = self.group([0, 0])
        self.assertEqual((count, excess), (0, 0))
        self.assertTrue(groups.empty)
        self.assertTrue(pd.read_csv(self.out / "exact_edges.csv").empty)
        flagged = issues.build_issues(self.out, self.manifest, exact_groups=groups)
        self.assertEqual(flagged.issue.tolist(), ["zero_byte", "zero_byte"])
        self.assertEqual(self.summarize()["photo_clusters"], 0)
        with patch.object(cluster_review, "get_bucket") as bucket:
            with self.assertRaisesRegex(ValueError, "No nonempty duplicate groups"):
                cluster_review.build(self.out, "unused")
            bucket.assert_not_called()

    def test_missing_sizes_cannot_make_a_group(self):
        self.assertEqual(self.group([None, None, 3])[:2], (0, 0))
        flagged = issues.build_issues(self.out, self.manifest)
        self.assertEqual(flagged.issue.tolist(), ["unknown_size", "unknown_size"])

    def test_positive_files_survive(self):
        count, excess, groups = self.group([0, 0, 3, 3])
        self.assertEqual((count, excess), (1, 1))
        self.assertEqual(groups.total_bytes.tolist(), [6])
        self.assertEqual(groups.member_count.tolist(), [2])

    def test_preexisting_groups(self):
        self.group([2, 2, 3, 3])
        groups = pd.read_csv(self.out / "exact_groups.csv")
        groups.loc[groups.md5 == "blank", "total_bytes"] = 0
        groups.to_csv(self.out / "exact_groups.csv", index=False)
        stats = self.summarize()
        self.assertEqual(stats["photo_clusters"], 1)
        self.assertEqual(stats["photo_dup_cards_matched"], 3)
        summary = report.write_summary(self.out).read_text()
        self.assertIn("Duplicate groups: **1**", summary)
        self.assertIn("Copies beyond the first file per group: **1**", summary)
        self.assertNotIn("blank", summary)
