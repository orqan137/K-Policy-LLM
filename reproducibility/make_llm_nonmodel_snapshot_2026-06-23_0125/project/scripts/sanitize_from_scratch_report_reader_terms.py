#!/usr/bin/env python3
"""Make the report wording reader-facing instead of run-management-facing."""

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


EXACT_REPLACEMENTS = {
    "train": "학습",
    "val": "검증",
    "eval": "평가",
    "total": "전체",
    "SFT v2": "SFT 구조화 답변",
    "아래 예시는 최종 학습 데이터가 어떤 원문에서 왔고 어떤 언어 능력을 보강하기 위해 포함되었는지를 보여 준다. 내부 파일명이나 줄 번호보다 자료의 성격, 활용 목적, 실제 원문 형태를 중심으로 정리하였다.": "아래 예시는 최종 학습 데이터가 어떤 원문에서 왔고 어떤 언어 능력을 보강하기 위해 포함되었는지를 보여 준다. 보고서에서는 자료의 성격, 활용 목적, 실제 원문 형태를 중심으로 정리하였다.",
    "데이터는 다양한 출처에서 다양한 포맷으로 수집되었으며, 그 결과 비표준 규격과 불필요한 노이즈가 다수 포함되어 있었다. 깨진 OCR, 반복 문구, 개인정보, 표 조각, 무관한 웹 문장이 그대로 유입되면 모델이 해당 형식까지 학습할 수 있으므로, 개인정보 제거, OCR 노이즈 제거, 중복 제거, 언어 품질 확보, 데이터 용도 분리, 평가 누수(eval leakage) 관리를 전처리 기준으로 설정하였다.": "데이터는 다양한 출처에서 다양한 포맷으로 수집되었으며, 그 결과 비표준 규격과 불필요한 노이즈가 다수 포함되어 있었다. 깨진 OCR, 반복 문구, 개인정보, 표 조각, 무관한 웹 문장이 그대로 유입되면 모델이 해당 형식까지 학습할 수 있으므로, 개인정보 제거, OCR 노이즈 제거, 중복 제거, 언어 품질 확보, 데이터 용도 분리, 평가 누수 관리를 전처리 기준으로 설정하였다.",
    "v2 사후학습 데이터는 파일 구조 자체보다 각 단계가 해결하려는 문제를 중심으로 설계하였다. CPT는 법령과 정책 문서의 원문 문체를 다시 노출하기 위한 자료이고, SFT는 회의록·법률안·정책자료를 사용자가 읽기 쉬운 구조로 바꾸는 답변 예시이다. DPO는 좋은 답변과 나쁜 답변을 나란히 두어 근거 없는 단정과 반복 출력을 줄이기 위한 선호 학습 자료이다. GRPO 수치 보상학습은 투표율처럼 정답과 단위가 분명한 문제를 대상으로 계산값, 단위, 높은 쪽을 함께 맞히도록 하는 자료이다. 별도 평가 문항은 학습 예시와 직접 겹치지 않는 질문으로 구성하여 형식 모방과 실제 근거 준수를 구분하도록 하였다.": "개선된 사후학습 데이터는 저장 형식보다 각 단계가 해결하려는 문제를 중심으로 설계하였다. CPT는 법령과 정책 문서의 원문 문체를 다시 노출하기 위한 자료이고, SFT는 회의록·법률안·정책자료를 사용자가 읽기 쉬운 구조로 바꾸는 답변 예시이다. DPO는 좋은 답변과 나쁜 답변을 나란히 두어 근거 없는 단정과 반복 출력을 줄이기 위한 선호 학습 자료이다. GRPO 수치 보상학습은 투표율처럼 정답과 단위가 분명한 문제를 대상으로 계산값, 단위, 높은 쪽을 함께 맞히도록 하는 자료이다. 별도 평가 문항은 학습 예시와 직접 겹치지 않는 질문으로 구성하여 형식 모방과 실제 근거 준수를 구분하도록 하였다.",
    "위 표는 각 묶음의 역할을 요약한 것이고, 아래 실제 예시는 입력과 목표 출력이 어떻게 구성되는지를 보여 준다. CPT 원문은 길기 때문에 앞부분만 제시하였다. v2 감사에서는 중복 예시, 동일한 선호쌍, 학습 문항과 평가 문항의 직접 중복, 수치 정답 오류가 발견되지 않았고, 80K 토크나이저에서 4,096 토큰 길이의 간단한 입력 검증도 통과하였다. 다만 SFT 중간 체크포인트 평가에서는 반복 출력, 최신 사실 질문 실패, 수치 정답 실패가 남아 있어 이 결과를 최종 성능 주장으로 사용하지 않았다.": "위 표는 각 묶음의 역할을 요약한 것이고, 아래 실제 예시는 입력과 목표 출력이 어떻게 구성되는지를 보여 준다. CPT 원문은 길기 때문에 앞부분만 제시하였다. 데이터 재점검에서는 중복 예시, 동일한 선호쌍, 학습 문항과 평가 문항의 직접 중복, 수치 정답 오류가 발견되지 않았고, 80K 토크나이저에서 4,096 토큰 길이의 간단한 입력 검증도 통과하였다. 다만 SFT 중간 체크포인트 평가에서는 반복 출력, 최신 사실 질문 실패, 수치 정답 실패가 남아 있어 이 결과를 최종 성능 주장으로 사용하지 않았다.",
    "아래 예시는 사후학습의 각 단계가 어떤 실패를 줄이기 위해 설계되었는지 보여 준다. 내부 파일명 대신 학습 단계, 자료 성격, 해결하려는 문제, 입력 예시, 목표 행동을 중심으로 정리하였다.": "아래 예시는 사후학습의 각 단계가 어떤 실패를 줄이기 위해 설계되었는지 보여 준다. 학습 단계, 자료 성격, 해결하려는 문제, 입력 예시, 목표 행동을 중심으로 정리하였다.",
    "초기 버전들은 기대한 품질에 도달하는 데 한계를 보였다. 공개 평가 점수와 실제 생성 품질은 일치하지 않았고, 표 수치 처리는 입력 문맥에 값이 존재하더라도 실패하였다. SFT는 답변 종료와 반복 억제에는 효과가 있었으나 기반 모델이 취약할 경우 정답성 회복 폭은 제한적이었으며, DPO 역시 loss 감소가 실제 답변 품질 개선으로 직결된다고 보기 어려웠다. v0.0.9 SFT 중간 체크포인트에서도 반복 출력, 근거 없는 단정, 수치 정답 실패가 남아 있음을 확인하였다. 토크나이저를 별도 설계 대상으로 늦게 인식한 점, 체크포인트 계보 분리가 지연된 점, 선거자료를 사전학습에 반복적으로 투입하려 한 점 또한 시행착오였다.": "초기 버전들은 기대한 품질에 도달하는 데 한계를 보였다. 공개 평가 점수와 실제 생성 품질은 일치하지 않았고, 표 수치 처리는 입력 문맥에 값이 존재하더라도 실패하였다. SFT는 답변 종료와 반복 억제에는 효과가 있었으나 기반 모델이 취약할 경우 정답성 회복 폭은 제한적이었으며, DPO 역시 학습 손실 감소가 실제 답변 품질 개선으로 직결된다고 보기 어려웠다. v0.0.9 SFT 중간 체크포인트에서도 반복 출력, 근거 없는 단정, 수치 정답 실패가 남아 있음을 확인하였다. 토크나이저를 별도 설계 대상으로 늦게 인식한 점, 체크포인트 계보 분리가 지연된 점, 선거자료를 사전학습에 반복적으로 투입하려 한 점 또한 시행착오였다.",
    "본 과제의 성과는 완성된 단일 모델보다 from-scratch 대형 언어 모델 구축의 점검 요소를 확인한 과정에 있다. 정치·법률 도메인 모델을 구축하기 위해서는 단순히 도메인 데이터를 다량 투입하는 것만으로는 충분하지 않았다. 토크나이저, 학습 토큰 규모, 데이터 용도 분리, 사후학습 순서, 근거 기반 평가, 최신성 처리, 체크포인트 운영이 정합적으로 맞물려야 한다. 본 프로젝트는 이 과정을 직접 수행하며 v0.0.9 사전학습 기준 베이스, v2 사후학습 데이터팩, source-disjoint 평가 체계를 정리하였다는 점에서 의의가 있다.": "본 과제의 성과는 완성된 단일 모델보다 from-scratch 대형 언어 모델 구축의 점검 요소를 확인한 과정에 있다. 정치·법률 도메인 모델을 구축하기 위해서는 단순히 도메인 데이터를 다량 투입하는 것만으로는 충분하지 않았다. 토크나이저, 학습 토큰 규모, 데이터 용도 분리, 사후학습 순서, 근거 기반 평가, 최신성 처리, 체크포인트 운영이 정합적으로 맞물려야 한다. 본 프로젝트는 이 과정을 직접 수행하며 v0.0.9 사전학습 기준 베이스, 개선된 사후학습 데이터 구성, 원천이 겹치지 않는 평가 체계를 정리하였다는 점에서 의의가 있다.",
}


def main() -> None:
    if not DOCX.exists():
        raise SystemExit(f"missing docx: {DOCX}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = DOCX.with_name(f"{DOCX.stem}_독자용어정리전백업_{stamp}{DOCX.suffix}")
    shutil.copy2(DOCX, backup)

    with ZipFile(DOCX, "r") as zin:
        files = {info.filename: (info, zin.read(info.filename)) for info in zin.infolist()}

    root = ET.fromstring(files["word/document.xml"][1])
    hits = 0
    for p in root.findall(".//w:p", NS):
        text = paragraph_text(p)
        replacement = EXACT_REPLACEMENTS.get(text)
        if replacement is not None:
            set_paragraph_text(p, replacement)
            hits += 1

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
    print(f"replacements_applied={hits}")


if __name__ == "__main__":
    main()
