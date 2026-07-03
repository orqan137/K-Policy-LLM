#!/usr/bin/env python3
"""Re-extract election/policy PDFs with opendataloader-pdf.

The script keeps all outputs under the make_llm project tree and records a
manifest so the run can be audited later. It intentionally runs PDFs one by one:
one noisy or slow PDF should not hide the outcome for the rest of the sources.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path("/DATA/castle/projects/make_llm")
RAW_PDF_DIR = PROJECT_ROOT / "data/00_raw_external/raw_pdf"
DEFAULT_JAVA_HOME = Path("/DATA/castle/common/cache/temurin_jdk21/extracted/jdk-21.0.10+7")
PYTHON = Path("/DATA/castle/envs/make_llm/.venv/bin/python")
CLI = Path("/DATA/castle/envs/make_llm/.venv/bin/opendataloader-pdf")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(Path("/DATA/castle")))
    except ValueError:
        return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=RAW_PDF_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / f"data/01_extracted/external/election_raw_pdf_opendataloader_{utc_stamp()}",
    )
    parser.add_argument("--java-home", type=Path, default=DEFAULT_JAVA_HOME)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--formats", default="markdown,json,text")
    parser.add_argument("--table-method", default="cluster")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.raw_dir.is_dir():
        raise SystemExit(f"raw pdf dir not found: {args.raw_dir}")
    if not CLI.exists():
        raise SystemExit(f"opendataloader-pdf cli not found: {CLI}")
    java_bin = args.java_home / "bin/java"
    if not java_bin.exists():
        raise SystemExit(f"project-local java not found: {java_bin}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    log_dir = args.output_dir / "logs"
    log_dir.mkdir()

    pdfs = sorted(args.raw_dir.glob("*.pdf"))
    if args.limit:
        pdfs = pdfs[: args.limit]

    env = os.environ.copy()
    env["PATH"] = f"{args.java_home / 'bin'}:{env.get('PATH', '')}"
    env["JAVA_HOME"] = str(args.java_home)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "tool": "opendataloader-pdf",
        "tool_version_probe": None,
        "java_home": str(args.java_home),
        "raw_dir": str(args.raw_dir),
        "output_dir": str(args.output_dir),
        "threads": args.threads,
        "timeout_seconds": args.timeout_seconds,
        "formats": args.formats,
        "table_method": args.table_method,
        "files": [],
    }

    for idx, pdf in enumerate(pdfs, 1):
        safe_stem = pdf.stem.replace("/", "_")
        log_path = log_dir / f"{idx:02d}_{safe_stem}.log"
        cmd = [
            str(CLI),
            "-q",
            "-f",
            args.formats,
            "--table-method",
            args.table_method,
            "--threads",
            str(args.threads),
            "-o",
            str(args.output_dir),
            str(pdf),
        ]
        started = time.time()
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(
                cmd,
                cwd=Path("/DATA/castle"),
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=args.timeout_seconds,
                check=False,
            )
            returncode = proc.returncode
        elapsed = round(time.time() - started, 3)
        produced = sorted(args.output_dir.glob(f"{glob.escape(pdf.stem)}.*"))
        manifest["files"].append(
            {
                "index": idx,
                "source": str(pdf),
                "source_rel": rel(pdf),
                "source_size_bytes": pdf.stat().st_size,
                "returncode": returncode,
                "elapsed_seconds": elapsed,
                "log": str(log_path),
                "outputs": [
                    {"path": str(path), "size_bytes": path.stat().st_size}
                    for path in produced
                    if path.is_file()
                ],
            }
        )
        print(
            json.dumps(
                {
                    "index": idx,
                    "file": pdf.name,
                    "returncode": returncode,
                    "elapsed_seconds": elapsed,
                    "outputs": len(produced),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(json.dumps({"manifest": str(manifest_path), "files": len(pdfs)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
