import json
import subprocess
import sys
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.evaluation.review_policy_numbers import (
    compare,
    load_passages,
    quantities,
    read_run,
)


class PolicyNumbersTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.docs = self.base / "passages.jsonl"
        self.run = self.base / "run.tsv"
        self.answers = self.base / "answers.jsonl"
        self.run.write_text("0 Q0 a 1 9 demo\n1 Q0 b 1 6 demo\n")
        self.docs.write_text(
            '{"docid":"a","text":"2025: KRW 100,000,000. 2026: 10%."}\n'
            '{"docid":"b","text":"2026: KRW 100,000,000."}\n',
            encoding="utf-8",
        )
        self.source = load_passages(self.docs, {"a", "b"})

    def test_normalized_amounts_and_years(self):
        self.assertEqual(
            quantities("2025년 1억 원"), quantities("2025: KRW 100,000,000")
        )
        self.assertEqual(quantities("1.5만원"), [("KRW", Decimal(15000))])
        self.assertEqual(quantities("₩0"), [("KRW", 0)])
        self.assertEqual(quantities("−0.05％"), [("%", Decimal("-0.05"))])
        self.assertNotEqual(quantities("10%p"), quantities("10%"))
        self.assertNotEqual(quantities("10명"), quantities("10건"))

    def test_amount_and_year_must_cooccur_in_the_retrieved_passage(self):
        for text in (
            "2026: KRW 100,000,000",
            "2026: 10%p",
            "2025: USD 100,000,000",
            "2026: -10%",
        ):
            with self.subTest(text=text):
                self.assertTrue(compare(text, ["a"], self.source)["review"])
        good = compare("2025년 1억 원. 2026: 10%.", ["a"], self.source)
        self.assertFalse(good["review"])
        self.assertEqual(good["checks"][1]["matches"], [{"docid": "a", "sentence": 2}])

    def test_incomplete_sources_and_ambiguous_dates_require_review(self):
        for text, docs in [
            ("2026: 10%", ["a", "missing"]),
            ("10%", []),
            ("", ["a"]),
            ("?", ["a"]),
        ]:
            self.assertTrue(compare(text, docs, self.source)["review"])
        source = {"x": [set(quantities("2025: 10%, 2026: 20%"))]}
        self.assertEqual(
            compare("2025: 20%", ["x"], source)["checks"][0]["status"], "ambiguous"
        )

    def test_partial_numbers_never_clear_on_a_matching_year_alone(self):
        for answer, passage in [
            ("2025: .5%", "2025: 17%"),
            ("2025: KRW 1,00", "2025: KRW 300,000"),
            ("2025: 10%,20%", "2025: 10%"),
            ("2025: ₩1억", "2025: ₩1"),
            ("2025: USD 1 million", "2025: USD 1"),
            ("2025: 10%포인트", "2025: 10%"),
            ("10% → 20%", "20% → 10%"),
            ("− 100%", "100%"),
            ("-₩100", "₩100"),
            ("-$100", "$100"),
        ]:
            with self.subTest(answer=answer):
                source = {"d": [set(quantities(passage))]}
                self.assertTrue(compare(answer, ["d"], source)["review"])
                reverse = {"d": [set(quantities(answer))]}
                self.assertTrue(compare(passage, ["d"], reverse)["review"])
        self.assertEqual(quantities("10% per annum"), quantities("10%"))
        self.assertEqual(quantities("10%p"), quantities("10%포인트"))
        self.assertEqual(quantities("-₩100"), quantities("₩-100"))

    def test_unsupported_units_cannot_clear_a_claim(self):
        source = {"a": [set(quantities("2025: 30 miles"))]}
        self.assertTrue(compare("2025: 30 km", ["a"], source)["review"])

    def test_duplicate_or_invalid_run_rows_and_documents_fail(self):
        for rows in (
            "0 Q0 a 1 nan run",
            "0 Q0 a 2 1 run",
            "0 Q0 a 1 2 x\n0 Q0 a 2 1 x",
            "0 Q0 a 1 2 x\n1 Q0 b 1 3 y",
            "0 Q0 a 1 1 x\n0 Q0 b 2 2 x",
        ):
            self.run.write_text(rows)
            with self.assertRaises(ValueError):
                read_run(self.run)
        self.docs.write_text(self.docs.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_passages(self.docs, {"a"})

    def test_cli_keeps_answer_ids_and_limits_evidence_to_the_topic(self):
        self.answers.write_text(
            '{"id":0,"completion":"2026: KRW 100,000,000"}\n'
            '{"id":1,"completion":"2026: KRW 100,000,000"}\n'
            '{"id":2,"completion":"10%"}\n'
        )
        script = (
            Path(__file__).resolve().parents[1]
            / "scripts/evaluation/review_policy_numbers.py"
        )
        completed = subprocess.run(
            [
                sys.executable,
                str(script),
                "--generations",
                str(self.answers),
                "--runfile",
                str(self.run),
                "--passages",
                str(self.docs),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rows = [json.loads(s) for s in completed.stdout.splitlines()]
        self.assertEqual(
            [(r["id"], r["review"]) for r in rows],
            [("0", True), ("1", False), ("2", True)],
        )
        self.assertEqual(rows[2]["checks"][0]["status"], "missing_source")


if __name__ == "__main__":
    unittest.main()
