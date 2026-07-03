#!/usr/bin/env python3
"""Replace final internal dataset/eval names in the report."""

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


REPLACEMENTS = {
    "(2) 도메인 데이터 파이프라인. 71.15M record 입력에서 안전 필터와 중복 제거를 거쳐 31.21B 토큰 규모의 한국어 중심(영어 6.33%) 사전학습팩을 구축하고, 정치·법률 도메인 행동은 CPT/SFT/DPO/GRPO numeric으로 분리하여 보강하였다.": "(2) 도메인 데이터 파이프라인. 7,115만 건의 원문 후보에서 안전 필터와 중복 제거를 거쳐 31.21B 토큰 규모의 한국어 중심(영어 6.33%) 사전학습 데이터를 구축하고, 정치·법률 도메인 행동은 CPT, SFT, DPO, GRPO 수치 보상학습으로 분리하여 보강하였다.",
    "(3) 근거 기반 답변 설계. 근거 부족 시 거절, 표 수치 보존, 법령 근거 준수를 SFT·DPO 및 GRPO numeric 데이터로 설계하여 환각과 수치 오류를 억제하는 방향으로 구성하였다.": "(3) 근거 기반 답변 설계. 근거 부족 시 거절, 표 수치 보존, 법령 근거 준수를 SFT, DPO, GRPO 수치 보상학습 데이터로 설계하여 환각과 수치 오류를 억제하는 방향으로 구성하였다.",
    "grounded_refusal 120개, control_v2_disjoint 6개, short_doc_v2_disjoint 4개": "근거 부족 답변 120개, 빈 자료 통제 질문 6개, 짧은 문서 구조화 4개",
    "대통령, 국회 절차, 법률안 처리 단계 등 기준일 명시형 probe": "대통령, 국회 절차, 법률안 처리 단계 등 기준일 명시형 진단 질문",
    "basic concept 1개와 current_fact_guardrail 2개": "기본 개념 1개와 최신 사실 확인 2개",
    "평가 수치가 입력되면 공개 평가와 자체 정치·법률 평가를 분리하여 해석한다. 공개 평가가 일정 수준에 도달하더라도 회의록 구조화, 법률안 해설, 근거 부족 답변, 표 수치 해석에서 실패가 잔존하면 정치·법률 문서 보조 모델로 판단하기 어렵다. 반대로 공개 평가 점수가 높지 않더라도 자체 평가에서 문서의 근거와 한계를 안정적으로 구분한다면, 본 과제의 목표에 부합하는 개선으로 평가할 수 있다. 현재 SFT step 2,600 중간 체크포인트의 v2_disjoint 평가는 72개 문항에서 overall 0.5813을 기록하였으나, numeric exact는 0/60이었고 반복 출력과 근거 없는 단정이 관찰되었다. 따라서 이 수치는 성능 결과가 아니라 남은 실패 유형을 확인하기 위한 중간 진단으로 해석하였다.": "평가 수치가 입력되면 공개 평가와 자체 정치·법률 평가를 분리하여 해석한다. 공개 평가가 일정 수준에 도달하더라도 회의록 구조화, 법률안 해설, 근거 부족 답변, 표 수치 해석에서 실패가 잔존하면 정치·법률 문서 보조 모델로 판단하기 어렵다. 반대로 공개 평가 점수가 높지 않더라도 자체 평가에서 문서의 근거와 한계를 안정적으로 구분한다면, 본 과제의 목표에 부합하는 개선으로 평가할 수 있다. 현재 SFT 2,600단계 중간 체크포인트의 독립 진단 평가는 72개 문항에서 종합 점수 0.5813을 기록하였으나, 수치 정답 문항은 60개 중 0개였고 반복 출력과 근거 없는 단정이 관찰되었다. 따라서 이 수치는 성능 결과가 아니라 남은 실패 유형을 확인하기 위한 중간 진단으로 해석하였다.",
    "최종 보고서에는 빈 칸에 실제 점수와 문항 수를 기입한 뒤 평가별 실패 유형을 함께 기술한다. 예를 들어 회의록 구조화 평가에서는 안건, 주요 발언, 쟁점, 결정 여부, 근거, 한계를 모두 구분하였는지 확인하고, 표 수치 평가에서는 값, 차이, 단위, 계산식을 함께 맞추었는지 확인한다. 또한 반복률, 근거 없는 최신 사실 생성, 자료 밖 결론 단정, 숫자와 단위 불일치를 별도 실패 유형으로 기록하여 DPO와 GRPO numeric 이후의 변화를 비교한다.": "최종 보고서에는 빈 칸에 실제 점수와 문항 수를 기입한 뒤 평가별 실패 유형을 함께 기술한다. 예를 들어 회의록 구조화 평가에서는 안건, 주요 발언, 쟁점, 결정 여부, 근거, 한계를 모두 구분하였는지 확인하고, 표 수치 평가에서는 값, 차이, 단위, 계산식을 함께 맞추었는지 확인한다. 또한 반복률, 근거 없는 최신 사실 생성, 자료 밖 결론 단정, 숫자와 단위 불일치를 별도 실패 유형으로 기록하여 DPO와 GRPO 수치 보상학습 이후의 변화를 비교한다.",
    "사용자 probe에서는 현직 대통령, 수도, 간단한 산술, 근거 부족 답변, 정책 쟁점, 법률안 검토, 가상 회의록 요약에서 실패가 관찰되었다. 이러한 실패는 단순한 도메인 지식 부족만으로 설명하기 어렵다. 기본 단답, 산술, 반복 억제, 문맥 유지, 근거 부족 답변이 모두 불안정하였기 때문이다. 이에 따라 v0.0.9에서는 학습 토큰 규모, 토크나이저, SFT 보강 데이터, DPO 거절 예시, 생성 안정성 평가를 함께 설계하였다.": "사용자 진단 질문에서는 현직 대통령, 수도, 간단한 산술, 근거 부족 답변, 정책 쟁점, 법률안 검토, 가상 회의록 요약에서 실패가 관찰되었다. 이러한 실패는 단순한 도메인 지식 부족만으로 설명하기 어렵다. 기본 단답, 산술, 반복 억제, 문맥 유지, 근거 부족 답변이 모두 불안정하였기 때문이다. 이에 따라 v0.0.9에서는 학습 토큰 규모, 토크나이저, SFT 보강 데이터, DPO 거절 예시, 생성 안정성 평가를 함께 설계하였다.",
    "현재 보고서에서 확정한 부분은 v0.0.9 사전학습 기준 베이스, v2 사후학습 데이터 구성, 그리고 평가 절차이다. 충분히 학습된 최종 체크포인트의 공개 평가와 자체 정치·법률 평가는 아직 완료되지 않았다. 이에 따라 후속 작업은 세 갈래로 정리하였다. 첫째, CPT 완료 또는 CPT 전 베이스 여부에 따라 계보를 명확히 기록한다. 둘째, SFT, DPO, GRPO numeric을 순차 적용하며 답변 형식, 근거 기반 답변, 수치 해석의 변화를 확인한다. 셋째, 공개 평가와 자체 정치·법률 평가를 분리하여 실사용성에 가까운 판단을 남긴다.": "현재 보고서에서 확정한 부분은 v0.0.9 사전학습 기준 베이스, 개선된 사후학습 데이터 구성, 그리고 평가 절차이다. 충분히 학습된 최종 체크포인트의 공개 평가와 자체 정치·법률 평가는 아직 완료되지 않았다. 이에 따라 후속 작업은 세 갈래로 정리하였다. 첫째, CPT 적용 여부에 따라 모델 계보를 명확히 기록한다. 둘째, SFT, DPO, GRPO 수치 보상학습을 순차 적용하며 답변 형식, 근거 기반 답변, 수치 해석의 변화를 확인한다. 셋째, 공개 평가와 자체 정치·법률 평가를 분리하여 실사용성에 가까운 판단을 남긴다.",
    "공식 도메인 비율은 낮은 수준이다. 사전학습팩에서 공식 도메인 비율은 0.586%이며, FineWeb2 policy-core가 11.86%를 차지하지만 이는 정책 키워드가 포함된 웹 문서이지 공식 정책자료로 보기는 어렵다. 본 보고서는 이 문제를 법전, 정책·공약 clean prose, 국회·법률안 자료를 CPT 및 SFT/DPO에서 보강하는 방식으로 다룬다. 다만 CPT와 SFT/DPO가 공식 원천 비율 문제를 완전히 해결한다고 보지는 않으며, 실제 새 문서 이해 능력은 held-out generation 평가를 통과한 뒤에만 주장할 수 있다.": "공식 도메인 비율은 낮은 수준이다. 사전학습팩에서 공식 도메인 비율은 0.586%이며, FineWeb2 policy-core가 11.86%를 차지하지만 이는 정책 키워드가 포함된 웹 문서이지 공식 정책자료로 보기는 어렵다. 본 보고서는 이 문제를 법전, 정제된 정책·공약 산문, 국회·법률안 자료를 CPT 및 SFT/DPO에서 보강하는 방식으로 다룬다. 다만 CPT와 SFT/DPO가 공식 원천 비율 문제를 완전히 해결한다고 보지는 않으며, 실제 새 문서 이해 능력은 학습에 사용하지 않은 생성 평가를 통과한 뒤에만 주장할 수 있다.",
    "합성 데이터는 사실 원천 범주에서 제외하였다. 합성 데이터는 답변 형식, 거절 원칙, 쟁점 구조화 보강에 한정하여 사용하였다. 예시 데이터에서도 synthetic row는 factuality_policy를 별도로 두어 실제 사실 원천이 아님을 명시하였다. 특정 사건의 결론이나 정당 입장을 합성하여 사실처럼 주입하면 모델의 근거 기반 답변 목표와 충돌한다고 판단하였다. GRPO numeric은 표 수치와 산술 정답처럼 검증 가능한 영역을 다루기 위한 보조 단계이며, 정치·법률 문서 이해 전체를 강화한 핵심 성능으로 일반화하지 않는다.": "합성 데이터는 사실 원천 범주에서 제외하였다. 합성 데이터는 답변 형식, 거절 원칙, 쟁점 구조화 보강에 한정하여 사용하였다. 예시 데이터에서도 합성 예시는 실제 사실 원천이 아니라는 점을 별도로 명시하였다. 특정 사건의 결론이나 정당 입장을 합성하여 사실처럼 주입하면 모델의 근거 기반 답변 목표와 충돌한다고 판단하였다. GRPO 수치 보상학습은 표 수치와 산술 정답처럼 검증 가능한 영역을 다루기 위한 보조 단계이며, 정치·법률 문서 이해 전체를 강화한 핵심 성능으로 일반화하지 않는다.",
    "이러한 실패는 후속 설계의 근거가 되었다. v0.0.9에서는 데이터 구성을 반영하여 80K 토크나이저를 새로 학습하였고, 31.21B 토큰 규모의 사전학습팩을 구성하였다. 모델은 약 1.221B 파라미터 규모의 dense 디코더 전용 구조로 정리하였다. v0.0.9를 사전학습 기준 베이스로 두고, 이후 사후학습은 CPT, SFT, DPO, GRPO numeric으로 구분하였다. 평가 또한 공개 평가에만 의존하는 방식에서 벗어나, 새로운 의정기록 이해, 법률안 해설, 정책자료 분석, 근거 부족 답변, 표 자료 처리, 최신 사실 한계 고지를 함께 확인하는 방향으로 설계하였다.": "이러한 실패는 후속 설계의 근거가 되었다. v0.0.9에서는 데이터 구성을 반영하여 80K 토크나이저를 새로 학습하였고, 31.21B 토큰 규모의 사전학습팩을 구성하였다. 모델은 약 1.221B 파라미터 규모의 dense 디코더 전용 구조로 정리하였다. v0.0.9를 사전학습 기준 베이스로 두고, 이후 사후학습은 CPT, SFT, DPO, GRPO 수치 보상학습으로 구분하였다. 평가 또한 공개 평가에만 의존하는 방식에서 벗어나, 새로운 의정기록 이해, 법률안 해설, 정책자료 분석, 근거 부족 답변, 표 자료 처리, 최신 사실 한계 고지를 함께 확인하는 방향으로 설계하였다.",
}


def main() -> None:
    if not DOCX.exists():
        raise SystemExit(f"missing docx: {DOCX}")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = DOCX.with_name(f"{DOCX.stem}_내부명최종정리전백업_{stamp}{DOCX.suffix}")
    shutil.copy2(DOCX, backup)
    with ZipFile(DOCX, "r") as zin:
        files = {info.filename: (info, zin.read(info.filename)) for info in zin.infolist()}
    root = ET.fromstring(files["word/document.xml"][1])
    hits = 0
    for p in root.findall(".//w:p", NS):
        text = paragraph_text(p)
        if text in REPLACEMENTS:
            set_paragraph_text(p, REPLACEMENTS[text])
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
