from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path


class FutureUtilityDatasetSamplingTests(unittest.TestCase):
    def test_derive_sampling_metadata_labels_reasoning_and_length_buckets(self) -> None:
        # Given: a GSM8K-style row with several calculation spans.
        from future_utility.dataset_sampling import derive_sampling_metadata

        row = {
            "unique_id": "row-1",
            "question": " ".join(["word"] * 60),
            "answer": "a <<1+1=2>> b <<2+2=4>> c <<3+3=6>> d <<4+4=8>> e <<5+5=10>>",
        }

        # When: derived sampling metadata is computed.
        metadata = derive_sampling_metadata(row)

        # Then: the row is labelled with stable proxy categories.
        self.assertEqual(metadata.reasoning_steps, 5)
        self.assertEqual(metadata.reasoning_step_bucket, "step_5")
        self.assertEqual(metadata.question_words, 60)
        self.assertEqual(metadata.question_length_bucket, "q_xlong")
        self.assertEqual(metadata.stratum_key, "step_5|q_xlong")

    def test_balanced_sampling_mixes_derived_strata(self) -> None:
        # Given: a small JSONL file whose first rows come from the same easy stratum.
        from future_utility.dataset_sampling import select_jsonl_samples

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "gsm8k.jsonl"
            rows = [
                {"unique_id": "easy-0", "question": "short question", "answer": "plain"},
                {"unique_id": "easy-1", "question": "short question", "answer": "plain"},
                {
                    "unique_id": "hard-0",
                    "question": " ".join(["long"] * 80),
                    "answer": "<<1+1=2>> <<2+2=4>> <<3+3=6>> <<4+4=8>> <<5+5=10>> <<6+6=12>>",
                },
                {
                    "unique_id": "medium-0",
                    "question": " ".join(["mid"] * 40),
                    "answer": "<<1+1=2>> <<2+2=4>> <<3+3=6>>",
                },
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))

            # When: a balanced subset is selected.
            selected = select_jsonl_samples(path, limit=3, strategy="balanced", seed=7)

            # Then: the subset spans multiple strata instead of taking the first three rows.
            selected_ids = {str(item.row["unique_id"]) for item in selected}
            selected_strata = {item.metadata.stratum_key for item in selected}
            self.assertNotEqual(selected_ids, {"easy-0", "easy-1", "hard-0"})
            self.assertGreaterEqual(len(selected_strata), 3)

    def test_sample_jsonl_writes_flat_derived_labels(self) -> None:
        # Given: a JSONL file and a subset output path.
        from future_utility.dataset_sampling import write_sampled_jsonl

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            source = root / "source.jsonl"
            output = root / "subset.jsonl"
            source.write_text(
                json.dumps({"unique_id": "a", "question": "short", "answer": "plain"}) + "\n"
                + json.dumps(
                    {
                        "unique_id": "b",
                        "question": " ".join(["long"] * 80),
                        "answer": "<<1+1=2>> <<2+2=4>> <<3+3=6>> <<4+4=8>> <<5+5=10>> <<6+6=12>>",
                    }
                )
                + "\n"
            )

            # When: a labelled subset JSONL is written.
            count = write_sampled_jsonl(
                source_path=source,
                output_path=output,
                limit=2,
                strategy="balanced",
                seed=42,
            )

            # Then: each row carries flat future-utility sampling labels.
            written = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(count, 2)
            self.assertEqual(len(written), 2)
            self.assertIn("_fu_stratum_key", written[0])
            self.assertIn("_fu_sampling_strategy", written[0])


if __name__ == "__main__":
    unittest.main()
