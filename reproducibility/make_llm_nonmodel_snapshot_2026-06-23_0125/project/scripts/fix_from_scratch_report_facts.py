#!/usr/bin/env python3
"""Fact-fix the From-scratch report docx against local artifacts."""

from __future__ import annotations

import copy
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile
from xml.etree import ElementTree as ET


DOCX = Path("/DATA/castle/projects/make_llm/data/From scratch 과제_초안_1.docx")
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W}

ET.register_namespace("w", W)
ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")


def qn(tag: str) -> str:
    return f"{{{W}}}{tag}"


def paragraph_text(p: ET.Element) -> str:
    return "".join(t.text or "" for t in p.findall(".//w:t", NS)).strip()


def set_paragraph_text(p: ET.Element, text: str) -> None:
    ppr = p.find("w:pPr", NS)
    first_rpr = None
    first_run = p.find("w:r", NS)
    if first_run is not None:
        rpr = first_run.find("w:rPr", NS)
        if rpr is not None:
            first_rpr = copy.deepcopy(rpr)
    for child in list(p):
        if child is not ppr:
            p.remove(child)
    r = ET.SubElement(p, qn("r"))
    if first_rpr is not None:
        r.append(first_rpr)
    t = ET.SubElement(r, qn("t"))
    if text.startswith(" ") or text.endswith(" "):
        t.set(f"{{{XML}}}space", "preserve")
    t.text = text


def set_cell_text(tc: ET.Element, text: str) -> None:
    paragraphs = tc.findall("w:p", NS)
    if not paragraphs:
        paragraphs = [ET.SubElement(tc, qn("p"))]
    set_paragraph_text(paragraphs[0], text)
    for extra in paragraphs[1:]:
        set_paragraph_text(extra, "")


REPLACEMENTS = {
    "2026-06-14": "2026-06-15",
    "전체 계획 수립과 착수에는 약 40일이 소요되었으나, 데이터 수집·전처리, 사전학습, 사후학습 단계에서 누적된 문제로 인해 당초 목표한 모델을 완성하지는 못하였다.": "전체 계획 수립과 착수에는 약 한 달이 소요되었으나, 데이터 수집·전처리, 사전학습, 사후학습 단계에서 누적된 문제로 인해 당초 목표한 모델을 완성하지는 못하였다.",
    "본 과제의 목표는 한국 정치·법률·정책 자료를 이해하고 설명할 수 있는 한국어 도메인 특화 대형 언어 모델을 처음부터 구축하는 데 두었다. From scratch라는 이름에 걸맞게 공개된 사전학습 모델을 가져와 일부 데이터로 미세조정하는 방식을 쓰지않고 토크나이저, 모델 구조, 사전학습 데이터팩, 사후학습 데이터팩, 평가 체계를 직접 구성하는 방식으로 진행하였다.": "본 과제의 목표는 한국 정치·법률·정책 자료를 이해하고 설명할 수 있는 한국어 도메인 특화 대형 언어 모델을 처음부터 구축하는 데 두었다. From scratch라는 이름에 걸맞게 공개된 사전학습 모델을 가져와 일부 데이터로 미세조정하는 방식을 쓰지 않고 토크나이저, 모델 구조, 사전학습 데이터팩, 사후학습 데이터팩, 평가 체계를 직접 구성하는 방식으로 진행하였다.",
    "처음에는 한국 정치에 대한 이해가 높은 모델을 만드는 데 초점을 두었다. 당초 계획을 세울 무렵에 4년만에 치루는 제 9회 지방선거를 앞두고 있었고 가짜뉴스, 선거후보의 자질검증, 더구나 지방선거는 다루는 사안이 매우 다양한데다 큰 문제보다는 작은 문제에 가까워 내게 가장 잘 맞는 후보는 누구이며 공약은 무엇인지를 설명해주는 AI 서비스를 고안하던 중 LLM 과제로 실험해보는 것도 좋겠다는 판단하에 이 주제를 고르게 되었다.": "처음에는 한국 정치에 대한 이해가 높은 모델을 만드는 데 초점을 두었다. 당초 계획을 세울 무렵에 4년 만에 치르는 제9회 지방선거를 앞두고 있었고 가짜뉴스, 선거 후보의 자질 검증, 더구나 지방선거는 다루는 사안이 매우 다양한데다 큰 문제보다는 작은 문제에 가까워 내게 가장 잘 맞는 후보는 누구이며 공약은 무엇인지를 설명해주는 AI 서비스를 고안하던 중 LLM 과제로 실험해보는 것도 좋겠다는 판단하에 이 주제를 고르게 되었다.",
    "target_eval 파일은 단순 점수표가 아니라 평가 문항과 기준 답변의 구조를 보여 주는 자료이다. 전체 target_eval은 653개이며, 별도 v2_disjoint 진단셋은 72개로 구성하였다. 회의록 구조화 예시는 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 요구한다. 법률안 해설 예시는 목적/대상, 개정·검토 포인트, 쟁점, 근거, 한계를 구분하여 답하도록 설계되었다. 공약 비교 예시는 두 자료의 공통점과 차이점을 구분하고 근거 밖 결론을 피하도록 구성되었다. 수치 해석 예시는 어느 쪽이 높은지, 값과 차이, 단위와 계산식을 함께 확인하도록 한다.": "target_eval 파일은 단순 점수표가 아니라 평가 문항과 기준 답변의 구조를 보여 주는 자료이다. 전체 target_eval은 653개이며, 별도 v2_disjoint 진단셋은 72개로 구성하였다. 회의록 구조화 예시는 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 요구한다. 법률안 해설 예시는 목적/대상, 개정·검토 포인트, 쟁점, 근거, 한계를 구분하여 답하도록 설계되었다. 공약 비교 예시는 두 자료의 공통점과 차이점을 구분하고 근거 밖 결론을 피하도록 구성되었다. 근거 부족·짧은 문서 진단은 자료 밖 결론을 피하는지 확인한다. 수치 해석 예시는 어느 쪽이 높은지, 값과 차이, 단위와 계산식을 함께 확인하도록 한다.",
}


def main() -> None:
    if not DOCX.exists():
        raise SystemExit(f"missing docx: {DOCX}")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = DOCX.with_name(f"{DOCX.stem}_팩트수정전백업_{stamp}{DOCX.suffix}")
    shutil.copy2(DOCX, backup)

    with ZipFile(DOCX, "r") as zin:
        files = {info.filename: (info, zin.read(info.filename)) for info in zin.infolist()}
    root = ET.fromstring(files["word/document.xml"][1])

    hits: set[str] = set()
    for p in root.findall(".//w:p", NS):
        text = paragraph_text(p)
        if text in REPLACEMENTS:
            set_paragraph_text(p, REPLACEMENTS[text])
            hits.add(text)
    missing = sorted(set(REPLACEMENTS) - hits)
    if missing:
        raise RuntimeError("missing paragraph replacements:\n" + "\n".join(missing))

    # Table 7 row: account for short_doc_v2_disjoint 4 rows so domain-eval rows sum to 653.
    table7 = root.findall(".//w:tbl", NS)[6]
    rows = table7.findall("w:tr", NS)
    # Header is row 0. "근거 부족 답변" is row 4 in the table.
    target_row = rows[4]
    cells = target_row.findall("w:tc", NS)
    values = [
        "근거 부족·짧은 문서 진단",
        "확인 가능한 내용과 확인할 수 없는 내용을 분리하고, 짧은 자료에서 구조와 한계를 확인",
        "130개",
        "",
        "",
        "grounded_refusal 120개, control_v2_disjoint 6개, short_doc_v2_disjoint 4개",
    ]
    for cell, value in zip(cells, values):
        set_cell_text(cell, value)

    xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    with NamedTemporaryFile("wb", delete=False, suffix=".docx", dir=str(DOCX.parent)) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with ZipFile(tmp_path, "w", ZIP_DEFLATED) as zout:
            for name, (info, data) in files.items():
                if name == "word/document.xml":
                    data = xml
                zout.writestr(info, data)
        shutil.move(str(tmp_path), DOCX)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print(f"updated={DOCX}")
    print(f"backup={backup}")


if __name__ == "__main__":
    main()
