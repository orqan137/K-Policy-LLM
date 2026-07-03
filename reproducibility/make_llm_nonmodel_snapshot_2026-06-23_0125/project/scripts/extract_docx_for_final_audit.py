#!/usr/bin/env python3
"""Extract text, tables, and media references from a DOCX for final review."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

from PIL import Image


NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def text_of(node: ET.Element) -> str:
    parts: list[str] = []
    for t in node.findall(".//w:t", NS):
        parts.append(t.text or "")
    return "".join(parts).strip()


def cell_text(cell: ET.Element) -> str:
    vals: list[str] = []
    for p in cell.findall(".//w:p", NS):
        txt = text_of(p)
        if txt:
            vals.append(txt)
    return " / ".join(vals).strip()


def rels_map(z: ZipFile) -> dict[str, str]:
    root = ET.fromstring(z.read("word/_rels/document.xml.rels"))
    out: dict[str, str] = {}
    for rel in root.findall("rel:Relationship", NS):
        rid = rel.attrib.get("Id")
        target = rel.attrib.get("Target")
        if rid and target:
            out[rid] = target
    return out


def image_refs(p: ET.Element, rels: dict[str, str]) -> list[dict[str, str]]:
    refs: list[dict[str, str]] = []
    for blip in p.findall(".//a:blip", NS):
        rid = blip.attrib.get(f"{{{NS['r']}}}embed")
        if rid:
            refs.append({"rid": rid, "target": rels.get(rid, "")})
    return refs


def md_table(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    header = norm[0]
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("| " + " | ".join(["---"] * width) + " |")
    for row in norm[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: extract_docx_for_final_audit.py INPUT.docx OUTPUT_DIR")
    docx = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(docx) as z:
        rels = rels_map(z)
        document = ET.fromstring(z.read("word/document.xml"))

        for name in z.namelist():
            if name.startswith("word/media/"):
                dest = media_dir / Path(name).name
                dest.write_bytes(z.read(name))

    body = document.find("w:body", NS)
    if body is None:
        raise SystemExit("missing document body")

    blocks: list[dict[str, object]] = []
    tables: list[dict[str, object]] = []
    paragraphs: list[dict[str, object]] = []
    images: list[dict[str, object]] = []

    para_no = 0
    table_no = 0
    image_no = 0
    for child in list(body):
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            txt = text_of(child)
            refs = image_refs(child, rels)
            if txt:
                para_no += 1
                item = {"type": "paragraph", "index": para_no, "text": txt}
                paragraphs.append(item)
                blocks.append(item)
            for ref in refs:
                image_no += 1
                target = ref.get("target", "")
                name = Path(str(target)).name
                path = media_dir / name
                info: dict[str, object] = {
                    "type": "image",
                    "index": image_no,
                    "rid": ref.get("rid"),
                    "target": target,
                    "file": str(path),
                }
                if path.exists():
                    try:
                        with Image.open(path) as im:
                            info["width"] = im.width
                            info["height"] = im.height
                            info["mode"] = im.mode
                    except Exception as exc:  # pragma: no cover - diagnostic only
                        info["image_error"] = str(exc)
                images.append(info)
                blocks.append(info)
        elif tag == "tbl":
            table_no += 1
            rows: list[list[str]] = []
            for tr in child.findall("w:tr", NS):
                row = [cell_text(tc) for tc in tr.findall("w:tc", NS)]
                rows.append(row)
            item = {"type": "table", "index": table_no, "rows": rows}
            tables.append(item)
            blocks.append(item)

    (out_dir / "paragraphs.json").write_text(json.dumps(paragraphs, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "images.json").write_text(json.dumps(images, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "blocks.json").write_text(json.dumps(blocks, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_dir / "paragraphs.txt").open("w", encoding="utf-8") as f:
        for p in paragraphs:
            f.write(f"[P{p['index']:04d}] {p['text']}\n")

    with (out_dir / "tables.md").open("w", encoding="utf-8") as f:
        for t in tables:
            f.write(f"\n\n## Table {t['index']}\n\n")
            f.write(md_table(t["rows"]))  # type: ignore[arg-type]
            f.write("\n")

    with (out_dir / "document_blocks.md").open("w", encoding="utf-8") as f:
        for b in blocks:
            if b["type"] == "paragraph":
                f.write(f"\n[P{b['index']:04d}] {b['text']}\n")
            elif b["type"] == "image":
                f.write(f"\n[IMAGE {b['index']}] {b.get('file')} {b.get('width')}x{b.get('height')}\n")
            elif b["type"] == "table":
                f.write(f"\n[TABLE {b['index']}]\n")
                f.write(md_table(b["rows"]))  # type: ignore[arg-type]
                f.write("\n")

    # Keep a copy of the original docx in the audit directory for subagents.
    shutil.copy2(docx, out_dir / docx.name)
    summary = {
        "docx": str(docx),
        "out_dir": str(out_dir),
        "paragraphs": len(paragraphs),
        "tables": len(tables),
        "images": len(images),
        "media_dir": str(media_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
