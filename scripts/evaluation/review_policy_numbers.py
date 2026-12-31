"""Queue generated quantities for review against passages in a local TREC run."""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

if __package__:
    from .evaluate_target_posttrain_tasks_strict import iter_jsonl, load_generations
else:
    from evaluate_target_posttrain_tasks_strict import iter_jsonl, load_generations

# Monetary scale words are only converted when the currency is explicit.
SCALE = {"": 0, "천": 3, "만": 4, "천만": 7, "억": 8, "조": 12}
QUANTITY = re.compile(
    r"(?<![\d.,])(?:(?P<sign>[+\-−])[ \t]*)?(?:(?P<prefix>KRW|₩|USD|\$)[ \t]*)?"
    r"(?P<number>[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\d|[.,]\d)"
    r"(?:[ \t]*(?P<unit>(?:(?:천만|[천만억조])[ \t]*)?원|%[ \t]*(?:P(?![a-z])|포인트)|%"
    r"|년|명|건|개월|일|USD|KRW))?",
    re.IGNORECASE,
)
UNSUPPORTED_SCALE = re.compile(
    r"[ \t]*(?:[천만억조]|(?:thousand|million|billion|trillion|k|m|bn)\b)",
    re.IGNORECASE,
)


def quantities(text: str) -> list[tuple[str, Decimal]]:
    results = []
    normalized = unicodedata.normalize("NFKC", text)
    end = 0
    for match in QUANTITY.finditer(normalized):
        # One unparsed value invalidates the comparison, even if a year matched.
        if any(c.isdecimal() for c in normalized[end : match.start()]):
            return []
        end = match.end()
        number = match["number"].replace(",", "").replace("−", "-")
        if match["sign"]:
            if number.startswith(("-", "+")):
                return []
            number = match["sign"].replace("−", "-") + number
        value = Decimal(number)
        unit = "".join((match["unit"] or "").upper().split())
        prefix = (match["prefix"] or "").upper()
        if not unit and UNSUPPORTED_SCALE.match(normalized, end):
            return []
        if unit == "%포인트":
            unit = "%P"
        if unit.endswith("원"):
            # Shifting the exponent preserves all digits even for large amounts.
            sign, digits, exponent = value.as_tuple()
            value = Decimal((sign, digits, exponent + SCALE[unit[:-1]]))
            unit = "KRW"
        if prefix:
            currency = {"₩": "KRW", "$": "USD"}.get(prefix, prefix)
            unit = currency if not unit or unit == currency else "mixed"
        if unit == "년" or (not unit and re.fullmatch(r"(?:19|20)\d{2}", number)):
            unit = "year"
        results.append((unit or "number", value))
    return [] if any(c.isdecimal() for c in normalized[end:]) else results


def ambiguous_values(values: set[tuple[str, Decimal]]) -> bool:
    # A set loses associations such as the direction of a change from 10% to 20%.
    return len({unit for unit, _ in values}) < len(values)


def read_run(path: Path) -> dict[str, list[str]]:
    docs = defaultdict(list)
    run_id = None
    prev_scores = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            topic, marker, doc, rank, raw, run = line.split()
            score = float(raw)
            if (
                marker != "Q0"
                or run_id not in (None, run)
                or int(rank) != len(docs[topic]) + 1
                or doc in docs[topic]
                or not math.isfinite(score)
                or score > prev_scores.get(topic, math.inf) + 1e-9
            ):
                raise ValueError
        except ValueError as error:
            raise ValueError(
                f"{path}:{line_no}: invalid TREC row or ordering"
            ) from error
        docs[topic].append(doc)
        prev_scores[topic] = score
        run_id = run
    if not docs:
        raise ValueError(f"{path}: empty run")
    return docs


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def load_passages(path: Path, wanted: set[str]) -> dict:
    passages = {}
    for line, row in iter_jsonl(path):
        doc, text = row.get("docid"), row.get("text")
        if (
            not isinstance(doc, str)
            or not doc
            or any(c.isspace() for c in doc)
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(f"{path}:{line}: expected docid and nonempty text")
        if doc not in wanted:
            continue
        if doc in passages:
            raise ValueError(f"{path}:{line}: duplicate docid {doc}")
        passages[doc] = [set(quantities(s)) for s in sentences(text)]
    return passages


def compare(completion: str, docs: list[str], passages: dict) -> dict:
    checks = []
    for index, sentence in enumerate(sentences(completion), 1):
        values = set(quantities(sentence))
        if not values:
            if any(c.isdecimal() for c in sentence):
                checks.append(
                    {
                        "sentence": index,
                        "status": "unparsed",
                        "quantities": [],
                        "matches": [],
                    }
                )
            continue
        # Never assemble a match from unrelated passages or different years.
        matches = []
        ambiguous = ambiguous_values(values)
        for doc in docs:
            for n, source in enumerate(passages.get(doc, []), 1):
                if values <= source:
                    if ambiguous_values(source):
                        ambiguous = True
                        continue
                    matches.append({"docid": doc, "sentence": n})
        # Bare values may be fragments of dates, ratios or unsupported units.
        if any(unit in {"mixed", "number"} for unit, _ in values) or ambiguous:
            status = "ambiguous"
        elif matches:
            status = "numeric_overlap"
        elif not any(doc in passages for doc in docs):
            status = "missing_source"
        else:
            status = "no_joint_match"
        checks.append(
            {
                "sentence": index,
                "quantities": [
                    {"unit": u, "value": format(v, "f")} for u, v in sorted(values)
                ],
                "status": status,
                "matches": matches,
            }
        )
    missing = [d for d in docs if d not in passages]
    return {
        "review": not docs
        or bool(missing)
        or not checks
        or any(c["status"] != "numeric_overlap" for c in checks),
        "missing_docs": missing,
        "retrieved": len(docs),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generations", required=True, type=Path)
    parser.add_argument("--runfile", required=True, type=Path)
    parser.add_argument("--passages", required=True, type=Path)
    args = parser.parse_args()
    try:
        answers = load_generations(args.generations)
        if not answers:
            raise ValueError("empty generations")
        docs = read_run(args.runfile)
        wanted = {doc for key in answers for doc in docs.get(key, [])}
        sources = load_passages(args.passages, wanted)
        for key, text in answers.items():
            result = compare(text, docs.get(key, []), sources)
            print(json.dumps({"id": key, **result}, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
