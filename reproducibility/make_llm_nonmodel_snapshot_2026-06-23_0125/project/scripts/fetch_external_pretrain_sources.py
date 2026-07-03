#!/usr/bin/env python3
"""Fetch small official external pretraining sources.

This script is intentionally conservative: it fetches keyless public RSS feeds
immediately, and only uses authenticated Open APIs when the required keys are
provided through environment variables or CLI arguments.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests


PROJECT = Path("/DATA/castle/projects/make_llm")
RAW_ROOT = PROJECT / "data/00_raw_external"
EXTRACTED_ROOT = PROJECT / "data/01_extracted/external"

USER_AGENT = "make_llm-official-data-fetcher/0.1 (+research; contact: local)"
DC_NS = "{http://purl.org/dc/elements/1.1/}"


KOREA_POLICY_FEEDS = {
    "policy": "https://www.korea.kr/rss/policy.xml",
    "pressrelease": "https://www.korea.kr/rss/pressrelease.xml",
    "fact": "https://www.korea.kr/rss/fact.xml",
    "ebriefing": "https://www.korea.kr/rss/ebriefing.xml",
    "cabinet": "https://www.korea.kr/rss/cabinet.xml",
    "speech": "https://www.korea.kr/rss/speech.xml",
    "expdoc": "https://www.korea.kr/rss/expdoc.xml",
    "dept_opm": "https://www.korea.kr/rss/dept_opm.xml",
    "dept_moef": "https://www.korea.kr/rss/dept_moef.xml",
    "dept_mois": "https://www.korea.kr/rss/dept_mois.xml",
    "dept_moj": "https://www.korea.kr/rss/dept_moj.xml",
    "dept_moleg": "https://www.korea.kr/rss/dept_moleg.xml",
    "dept_molit": "https://www.korea.kr/rss/dept_molit.xml",
    "dept_moel": "https://www.korea.kr/rss/dept_moel.xml",
    "dept_mw": "https://www.korea.kr/rss/dept_mw.xml",
    "dept_fsc": "https://www.korea.kr/rss/dept_fsc.xml",
}


LAW_SEED_NAMES = [
    "대한민국헌법",
    "국회법",
    "공직선거법",
    "정당법",
    "정치자금법",
    "지방자치법",
    "지방교육자치에 관한 법률",
    "행정기본법",
    "행정절차법",
    "정부조직법",
    "국가재정법",
    "국가공무원법",
    "공공기관의 정보공개에 관한 법률",
    "개인정보 보호법",
    "국민투표법",
    "국민기초생활 보장법",
    "사회보장기본법",
    "교육기본법",
    "노동조합 및 노동관계조정법",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT))
    except ValueError:
        return str(path)


def fetch(url: str, timeout: int = 60) -> requests.Response:
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    response.raise_for_status()
    return response


def strip_html(value: str) -> str:
    text = re.sub(r"(?is)<(script|style).*?>.*?</\1>", " ", value)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</p\s*>", "\n", text)
    text = re.sub(r"(?i)</div\s*>", "\n", text)
    text = re.sub(r"(?i)</figcaption\s*>", "\n", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\[자료제공\s*:.*?\]", " ", text)
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n\s+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def node_text(node: ET.Element | None) -> str:
    return "".join(node.itertext()).strip() if node is not None else ""


def parse_rss(feed_id: str, url: str, xml_text: str, fetched_at: str) -> list[dict[str, Any]]:
    root = ET.fromstring(xml_text)
    rows: list[dict[str, Any]] = []
    for item in root.findall("./channel/item"):
        title = node_text(item.find("title"))
        link = node_text(item.find("link"))
        description_html = node_text(item.find("description"))
        description_text = strip_html(description_html)
        text_parts = [part for part in [title, description_text] if part]
        rows.append(
            {
                "schema_version": "external_pretrain_source_v1",
                "source_dataset": "korea_policy_rss",
                "feed_id": feed_id,
                "source_url": url,
                "title": title,
                "link": link,
                "guid": node_text(item.find("guid")),
                "creator": node_text(item.find(f"{DC_NS}creator")),
                "pub_date": node_text(item.find("pubDate")),
                "dc_date": node_text(item.find(f"{DC_NS}date")),
                "raw_description_html": description_html,
                "text": "\n\n".join(text_parts),
                "fetched_at_utc": fetched_at,
            }
        )
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")


def fetch_korea_policy_rss(selected_feeds: list[str] | None, sleep_s: float) -> dict[str, Any]:
    fetched_at = utc_now()
    rid = run_id()
    raw_dir = RAW_ROOT / "korea_policy_rss" / rid
    extracted_dir = EXTRACTED_ROOT / "korea_policy_rss" / rid
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    feed_items = {
        key: url for key, url in KOREA_POLICY_FEEDS.items() if not selected_feeds or key in selected_feeds
    }
    all_rows: list[dict[str, Any]] = []
    feed_summaries: list[dict[str, Any]] = []
    seen_links: set[str] = set()
    for feed_id, url in feed_items.items():
        status = "ok"
        error = None
        rows: list[dict[str, Any]] = []
        try:
            response = fetch(url)
            raw_path = raw_dir / f"{feed_id}.xml"
            raw_path.write_bytes(response.content)
            xml_text = response.content.decode("utf-8", errors="replace")
            rows = parse_rss(feed_id, url, xml_text, fetched_at)
            unique_rows = []
            for row in rows:
                key = row["link"] or row["guid"] or f"{feed_id}:{row['title']}"
                if key in seen_links:
                    continue
                seen_links.add(key)
                unique_rows.append(row)
            all_rows.extend(unique_rows)
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
        feed_summaries.append(
            {
                "feed_id": feed_id,
                "url": url,
                "status": status,
                "items": len(rows),
                "error": error,
            }
        )
        if sleep_s > 0:
            time.sleep(sleep_s)

    output_path = extracted_dir / "records.jsonl"
    write_jsonl(output_path, all_rows)
    manifest = {
        "created_at_utc": utc_now(),
        "source_dataset": "korea_policy_rss",
        "run_id": rid,
        "raw_dir": rel(raw_dir),
        "output_path": rel(output_path),
        "feeds": feed_summaries,
        "records": len(all_rows),
        "usage_note": "Candidate pretraining source after dedup/split; not for benchmark evaluation.",
    }
    manifest_path = extracted_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def fetch_law_seed(oc_key: str | None, sleep_s: float) -> dict[str, Any]:
    fetched_at = utc_now()
    rid = run_id()
    raw_dir = RAW_ROOT / "law_open_api_seed" / rid
    extracted_dir = EXTRACTED_ROOT / "law_open_api_seed" / rid
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    if not oc_key:
        manifest = {
            "created_at_utc": fetched_at,
            "source_dataset": "law_open_api_seed",
            "status": "skipped_missing_oc_key",
            "required_env": ["LAW_OPEN_API_OC", "LAW_GO_KR_OC", "LAW_API_OC"],
            "raw_dir": rel(raw_dir),
            "output_path": None,
            "records": 0,
        }
        (extracted_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return manifest

    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for law_name in LAW_SEED_NAMES:
        status = "ok"
        error = None
        try:
            url = (
                "https://www.law.go.kr/DRF/lawService.do"
                f"?OC={quote(oc_key)}&target=law&type=XML&query={quote(law_name)}"
            )
            response = fetch(url)
            raw_path = raw_dir / f"{re.sub(r'[^0-9A-Za-z가-힣]+', '_', law_name)}.xml"
            raw_path.write_bytes(response.content)
            root = ET.fromstring(response.content)
            text = strip_html(" ".join(root.itertext()))
            if "사용자 정보 검증에 실패" in text:
                raise RuntimeError("law.go.kr rejected OC key")
            rows.append(
                {
                    "schema_version": "external_pretrain_source_v1",
                    "source_dataset": "law_open_api_seed",
                    "law_name_query": law_name,
                    "source_url": url.replace(quote(oc_key), "<redacted>"),
                    "text": text,
                    "fetched_at_utc": fetched_at,
                }
            )
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            error = f"{type(exc).__name__}: {exc}"
        summaries.append({"law_name": law_name, "status": status, "error": error})
        if sleep_s > 0:
            time.sleep(sleep_s)

    output_path = extracted_dir / "records.jsonl"
    write_jsonl(output_path, rows)
    manifest = {
        "created_at_utc": utc_now(),
        "source_dataset": "law_open_api_seed",
        "run_id": rid,
        "raw_dir": rel(raw_dir),
        "output_path": rel(output_path),
        "records": len(rows),
        "items": summaries,
        "usage_note": "Candidate legal-domain pretraining source after dedup/split.",
    }
    (extracted_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--korea-policy-rss", action="store_true")
    parser.add_argument("--law-seed", action="store_true")
    parser.add_argument("--feed", action="append", help="Limit Korea policy RSS to selected feed id; repeatable.")
    parser.add_argument("--law-oc", default=None, help="law.go.kr OC key. Prefer env vars instead.")
    parser.add_argument("--sleep-s", type=float, default=0.3)
    args = parser.parse_args()

    if not args.korea_policy_rss and not args.law_seed:
        parser.error("Select at least one source: --korea-policy-rss or --law-seed")

    results = []
    if args.korea_policy_rss:
        results.append(fetch_korea_policy_rss(args.feed, args.sleep_s))
    if args.law_seed:
        oc_key = args.law_oc or os.getenv("LAW_OPEN_API_OC") or os.getenv("LAW_GO_KR_OC") or os.getenv("LAW_API_OC")
        results.append(fetch_law_seed(oc_key, args.sleep_s))

    print(json.dumps({"results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
