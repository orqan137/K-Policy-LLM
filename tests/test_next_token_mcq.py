import unittest
from types import SimpleNamespace

import torch

from scripts.evaluation.evaluate_official_hf_next_token_mcq import evaluate_rows


class Tokenizer:
    def unk_id(self):
        return 0

    def encode(self, text, out_type):
        if text in (" A", " B"):
            return [1 if text == " A" else 2]
        # Only the answer header ends in token 4.
        return [3] * (7 if "long question" in text else 1) + [4]


def model(*, input_ids, attention_mask):
    # Reading any earlier prompt token or padding selects A instead of B.
    logits = torch.zeros(*input_ids.shape, 5)
    logits[..., 1] = 1
    logits[..., 2] = 2 * (input_ids == 4)
    return SimpleNamespace(logits=logits)


class NextTokenEvaluationTest(unittest.TestCase):
    def score(self, rows, batch_size=2, tokenizer=None, predict=model):
        predictions, _ = evaluate_rows(
            rows=rows,
            benchmark_id="test",
            model=predict,
            sp=tokenizer or Tokenizer(),
            device=torch.device("cpu"),
            dtype=torch.float32,
            batch_size=batch_size,
            max_length=6,
            pad_token_id=0,
        )
        return predictions

    def test_mixed_lengths_score_the_same_as_singletons(self):
        rows = [
            {
                "question": question,
                "choice_labels": ["A", "B"],
                "choices": ["one", "two"],
                "answer_label": "B",
            }
            for question in ["short", "long question"]
        ]

        singletons = self.score(rows, 1)
        self.assertEqual([row["prediction"] for row in singletons], ["B", "B"])
        self.assertEqual(self.score(rows), singletons)

    def test_rejects_unscorable_rows(self):
        valid = {"choice_labels": ["A", "B"], "choices": ["one", "two"], "answer_label": "A"}
        for rows in (
            [],
            [{}],
            [{**valid, "choice_labels": ["A", "A"]}],
            [{**valid, "choices": ["one"]}],
            [{**valid, "answer_label": "C"}],
            [{**valid, "answer_label": None}],
        ):
            with self.subTest(rows=rows), self.assertRaises(SystemExit):
                self.score(rows)

    def test_rejects_indistinguishable_label_tokens(self):
        class CollidingTokenizer(Tokenizer):
            def encode(self, text, out_type):
                return [1]

        row = {"choice_labels": ["A", "B"], "answer_label": "B", "question": "A. one B. two"}
        with self.assertRaisesRegex(SystemExit, "token"):
            self.score([row], tokenizer=CollidingTokenizer())

    def test_rejects_nonfinite_predictions_instead_of_picking_first_label(self):
        def invalid_model(**kwargs):
            output = model(**kwargs)
            output.logits.fill_(float("nan"))
            return output

        row = {"choice_labels": ["A", "B"], "answer_label": "A", "question": "A. one B. two"}
        with self.assertRaisesRegex(SystemExit, "finite"):
            self.score([row], predict=invalid_model)
