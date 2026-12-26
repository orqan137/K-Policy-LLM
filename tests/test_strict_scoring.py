import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.evaluation.evaluate_target_posttrain_tasks_strict import (
    load_generations,
    load_target_rows,
    score_completion,
)


class StrictScoringTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, name, *rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_zero_id_and_empty_completion_are_preserved(self):
        path = self.write(
            "output.jsonl",
            {"id": 0, "completion": ""},
            {"example_id": "one", "completion": "done"},
        )
        self.assertEqual(load_generations(path), {"0": "", "one": "done"})

    def test_reference_mode_scores_numeric_zero_without_model_dependencies(self):
        self.write("a.jsonl", {"example_id": 0, "reference_answer": 0, "answer_key": {"value": 0}})
        output = self.root / "scores"
        scorer = (
            Path(__file__).resolve().parents[1]
            / "scripts/evaluation/evaluate_target_posttrain_tasks_strict.py"
        )
        result = subprocess.run(
            [
                sys.executable,
                "-S",
                scorer,
                "--target-eval-dir",
                self.root,
                "--score-references",
                "--output-dir",
                output,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(result.stdout)["score_summary"]["count"], 1)
        self.assertEqual(load_generations(output / "reference_answers.jsonl"), {"0": "0"})
        scores = json.loads((output / "per_example_scores.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(scores["numeric_answer_score"], 1)

    def test_duplicate_generation_cannot_overwrite_first_answer(self):
        path = self.write(
            "output.jsonl",
            {"id": 1, "completion": "first"},
            {"example_id": "1", "completion": "second"},
        )
        with self.assertRaisesRegex(SystemExit, "duplicate"):
            load_generations(path)

    def test_duplicate_target_ids_across_files_are_rejected(self):
        self.write("a.jsonl", {"example_id": 1})
        self.write("b.jsonl", {"example_id": "1"})
        with self.assertRaisesRegex(SystemExit, "duplicate"):
            load_target_rows(self.root)

    def test_invalid_generation_does_not_disappear(self):
        for row in ({"id": "x", "completion": None}, {"id": " ", "completion": ""}):
            with self.subTest(row=row), self.assertRaises(SystemExit):
                load_generations(self.write("output.jsonl", row))

    def test_missing_numeric_target_is_not_a_zero_answer(self):
        row = {"answer_key": {"missing": True, "unit": "%"}, "required_terms": ["unknown"]}
        self.assertIsNone(score_completion(row, "0%")["numeric_answer_score"])
        self.assertEqual(score_completion(row, "0%")["overall"], 0)
        row["answer_key"] = {"value": 0, "unit": "%"}
        self.assertEqual(score_completion(row, "0%")["numeric_answer_score"], 1)

    def test_invalid_tolerances_are_not_used_for_grading(self):
        for tolerance in (float("inf"), float("nan"), -0.01):
            row = {"answer_key": {"value": 1, "tolerance": tolerance}}
            with self.subTest(tolerance=tolerance), self.assertRaisesRegex(SystemExit, "tolerance"):
                score_completion(row, "0")
