import unittest
from types import SimpleNamespace

import torch

from scripts.evaluation.evaluate_official_hf_next_token_mcq import evaluate_rows


class Tokenizer:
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

        def score(batch_size):
            predictions, _ = evaluate_rows(
                rows=rows,
                benchmark_id="test",
                model=model,
                sp=Tokenizer(),
                device=torch.device("cpu"),
                dtype=torch.float32,
                batch_size=batch_size,
                max_length=6,
                pad_token_id=0,
            )
            return predictions

        singletons = score(1)
        self.assertEqual([row["prediction"] for row in singletons], ["B", "B"])
        self.assertEqual(score(2), singletons)
