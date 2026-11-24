import unittest

from research.frozen_split import validate_kb
from vicare_safe.data import build_kb


class FrozenSplitTest(unittest.TestCase):
    def setUp(self):
        self.kb = build_kb({
            "train": [{"id": "1", "question": "Câu train", "answer": "Train", "link": ""}],
            "test": [{"id": "1", "question": "Câu test", "answer": "Test", "link": ""}],
        })
        self.manifest = {
            "documents": {
                "train-1": {
                    "sha256": "e99c90db87c0e400832edcedcc1b14e33cff7559988f4d7032337e17401b2945",
                    "url": "",
                },
                "test-1": {
                    "sha256": "532eaabd9574880dbf76b9b8cc00832c20a6ec113d682299550d7a6e0f345e25",
                    "url": "",
                },
            },
            "queries": [
                {"query_id": "train-1", "original_split": "train", "gold_id": "train-1",
                 "partition": "historical_dev", "historical_id": "d000"},
                {"query_id": "test-1", "original_split": "test", "gold_id": "test-1",
                 "partition": "test"},
            ],
        }

    def test_returns_only_historical_queries(self):
        self.assertEqual(validate_kb(self.kb, self.manifest), [
            {"id": "d000", "query_id": "train-1", "question": "Câu train", "gold_doc_ids": ["train-1"]},
        ])

    def test_rejects_gold_mismatch(self):
        self.manifest["queries"][1]["gold_id"] = "train-1"
        with self.assertRaisesRegex(ValueError, "Gold mismatch"):
            validate_kb(self.kb, self.manifest)
