#!/usr/bin/env python3
"""Clean remaining operational terms from the From-scratch report."""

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
    "v0.0.9 사전학습팩은 원천별 staging 결과를 단순 병합하지 않고, 최종 build 단계에서 공통 안전 필터와 중복 제거를 재적용하였다. 입력 record는 71,152,059건이었으며, tokenization을 거친 record는 65,064,788건, 필터 적용 이후 record는 60,686,345건으로 감소하였다. 세부적으로 email 패턴 skip 5,378,136건, mojibake skip 714,539건, RRN 패턴 skip 45,992건이 집계되었으며, 제거된 완전 중복은 76,248건이었다.": "v0.0.9 사전학습 데이터는 원천별 정제 결과를 단순 병합하지 않고, 최종 구성 단계에서 공통 안전 필터와 중복 제거를 다시 적용하였다. 처음 모은 문서는 71,152,059건이었고, 토크나이저 처리가 가능한 문서는 65,064,788건이었다. 안전 필터와 품질 필터를 적용한 뒤에는 60,686,345건이 남았다. 세부적으로 이메일 패턴 5,378,136건, 깨진 인코딩 의심 문서 714,539건, 주민등록번호 의심 패턴 45,992건을 제외하였고, 완전 중복 76,248건을 제거하였다.",
    "선거공약·정당정책 PDF raw bucket은 OCR 및 인코딩 노이즈가 높아 재추출을 우선 수행하였다. OpenDataLoader PDF를 사용하여 18개 PDF를 재추출하고, 정상 한글 산문 chunk 2,169건을 복구하였다. 목차, 이미지 placeholder, 표 수치 중심 페이지, 반복어, 깨진 문자 패턴, 개인정보 의심 패턴은 제외하였다. 투표율 XLSX는 문장 corpus보다 수치 해석 평가에 가깝다고 판단하여 수치 질의응답 후보로 분리하였다.": "선거공약·정당정책 PDF 원천 자료는 OCR 및 인코딩 노이즈가 높아 재추출을 우선 수행하였다. OpenDataLoader PDF를 사용하여 18개 PDF를 다시 읽고, 정상 한글 산문 2,169건을 복구하였다. 목차, 이미지 자리표시자, 표 수치 중심 페이지, 반복어, 깨진 문자 패턴, 개인정보 의심 패턴은 제외하였다. 투표율 XLSX는 문장 말뭉치보다 수치 해석 평가에 가깝다고 판단하여 수치 질의응답 후보로 분리하였다.",
    "사전학습 코드는 모델을 scratch로 초기화한 뒤 causal language modeling objective로 학습하도록 구성하였다. 입력 데이터는 매 step마다 JSONL을 읽어 토크나이저에 입력하는 방식 대신, 사전에 4,096-token block으로 packing한 tensor pack을 읽는 방식을 사용하였다. 체크포인트에는 모델 가중치와 함께 옵티마이저 상태, 학습률 스케줄러 상태, 난수 상태, 데이터 반복자(iterator)의 위치 정보까지 저장하였다. 이는 장애 발생 시 가중치만 복원하는 수준을 넘어, 학습률과 데이터 순서까지 가능한 한 이어받아 학습을 재개하기 위한 조치였다.": "사전학습 코드는 모델을 처음부터 초기화한 뒤 다음 토큰을 예측하는 방식으로 학습하도록 구성하였다. 입력 데이터는 학습 중 매번 원문 파일을 다시 읽는 방식이 아니라, 사전에 4,096토큰 길이의 학습 입력으로 변환해 둔 자료를 읽는 방식으로 구성하였다. 체크포인트에는 모델 가중치와 함께 옵티마이저 상태, 학습률 스케줄러 상태, 난수 상태, 데이터 읽기 위치 정보까지 저장하였다. 이는 장애 발생 시 가중치만 복원하는 수준을 넘어, 학습률과 데이터 순서까지 가능한 한 이어받아 학습을 재개하기 위한 조치였다.",
    "사후학습은 기반 모델을 지시응답 모델로 전환하는 단계이다. v0.0.7과 v0.0.8 실험 결과, 사후학습만으로는 취약한 기반 모델의 정답성과 문맥 이해를 충분히 회복하기 어려웠다. SFT는 답변 종료와 반복 억제에 효과를 보였으나 정답성 개선은 제한적이었으며, DPO 또한 loss 감소와 실제 생성 품질 개선 사이에 간극을 보였다. 이러한 결과에 근거하여, v0.0.9에서는 기반 사전학습의 토큰 규모와 토크나이저 계보를 먼저 정리한 뒤 사후학습을 적용하는 방향을 채택하였다. 다만 사후학습 데이터는 한 차례 더 감사하여 조사 오류, 중복, train/eval exact overlap, 근거 없는 최신 사실 유도 문제를 점검하고 v2 pack으로 대체하였다.": "사후학습은 기반 모델을 지시응답 모델로 전환하는 단계이다. v0.0.7과 v0.0.8 실험 결과, 사후학습만으로는 취약한 기반 모델의 정답성과 문맥 이해를 충분히 회복하기 어려웠다. SFT는 답변 종료와 반복 억제에 효과를 보였으나 정답성 개선은 제한적이었으며, DPO 또한 손실 감소와 실제 생성 품질 개선 사이에 간극을 보였다. 이러한 결과에 근거하여, v0.0.9에서는 기반 사전학습의 토큰 규모와 토크나이저 계보를 먼저 정리한 뒤 사후학습을 적용하는 방향을 채택하였다. 다만 사후학습 데이터는 한 차례 더 감사하여 조사 오류, 중복, 학습·평가 문항의 직접 중복, 근거 없는 최신 사실 유도 문제를 점검하고 개선판으로 대체하였다.",
    "family": "데이터 묶음",
    "CPT lawbook": "CPT 법령 원문",
    "CPT policy synthetic": "CPT 정책 분석 문체",
    "CPT policy raw clean": "CPT 공약 원문 복구",
    "정상 한글 서술 row 복구": "정상 한글 서술 문단 복구",
    "CPT policy ODL clean": "CPT 공약 PDF 재추출",
    "재추출한 선거·공약·정책 PDF clean chunk": "재추출한 선거·공약·정책 PDF 산문",
    "DPO v2": "DPO 선호 학습",
    "chosen/rejected 선호쌍으로 환각, 반복, 질문 복사 억제": "선호 답변과 비선호 답변의 대비로 환각, 반복, 질문 복사 억제",
    "GRPO numeric": "GRPO 수치 보상학습",
    "표 수치와 산술 정답 검증용 GRPO 단계": "표 수치와 산술 정답을 검증하는 보상학습 단계",
    "target_eval": "자체 목표작업 평가",
    "CPT policy ODL clean": "CPT 공약 PDF 재추출",
    "선거공약 PDF를 OpenDataLoader PDF로 재추출한 뒤 hangul_ratio, replacement_count, safety_issue 등을 확인한 산문 chunk이다.": "선거공약 PDF를 다시 추출한 뒤 한글 문장 비율, 깨진 문자 여부, 개인정보 의심 여부를 확인한 산문 자료이다.",
    "CPT policy raw clean": "CPT 공약 원문 복구",
    "기존 noisy raw bucket에서 정상 한글 서술만 rescue_filter로 복구한 예시이다.": "노이즈가 많던 공약 원천 자료에서 정상 한글 서술만 선별해 복구한 예시이다.",
    "과거 raw bucket을 그대로 쓰지 않고, 중복·held-out 충돌을 피한 clean row만 살린 과정으로 설명하였다.": "과거 원천 자료를 그대로 쓰지 않고, 중복과 평가 문항 충돌을 피한 정상 문단만 살린 과정으로 설명하였다.",
    "DPO v2": "DPO 선호 학습",
    "근거 부족 답변, 질문 복사, 반복 답변, 자료 밖 결론 단정에 대해 chosen/rejected 선호쌍을 제공한다.": "근거 부족 답변, 질문 복사, 반복 답변, 자료 밖 결론 단정에 대해 선호 답변과 비선호 답변의 대비를 제공한다.",
    "GRPO numeric": "GRPO 수치 보상학습",
    "투표율 표에서 값과 차이를 계산하며 required_unit=%p, value_tolerance=0.05, repeat_ngram·missing_eos 등의 penalty를 둔다.": "투표율 표에서 값과 차이를 계산하게 하고, 단위 누락, 반복 출력, 문장 미완성, 근거 없는 추가 주장에는 감점을 둔다.",
    "aihub_023_assembly_qa_val 기반 target_eval": "국회 회의록 검증 문항",
    "aihub_022_bill_review_sublabel 기반 target_eval": "법률안 검토보고서 검증 문항",
    "held-out election policy source 기반 target_eval": "분리 보관한 공약·정책 검증 문항",
    "turnout XLSX 기반 target_eval과 numeric_v2_disjoint": "투표율 표 기반 수치 검증 문항",
    "본 프로젝트는 A6000과 H200 계열 환경을 대상으로 진행하였다. v0.0.8은 A6000에서 장기 학습 운영을 검증한 계열이며, v0.0.9는 80K 토크나이저와 31.21B token pack을 기준으로 한 사전학습 기준 베이스이다. 학습 정밀도는 bf16을 기준으로 하였고, attention backend는 FlashAttention-2를 후보로 검토하였다. 저장 위치는 /DATA/castle 하위로 통합하여 dataset, cache, checkpoint, log가 분산되는 문제를 완화하였다.": "본 프로젝트는 A6000과 H200 계열 환경을 대상으로 진행하였다. v0.0.8은 A6000에서 장기 학습 운영을 검증한 계열이며, v0.0.9는 80K 토크나이저와 31.21B 토큰 규모의 사전학습 데이터를 기준으로 한 기준 베이스이다. 학습 정밀도는 bf16을 기준으로 하였고, attention backend는 FlashAttention-2를 후보로 검토하였다. 저장 위치는 /DATA/castle 하위로 통합하여 데이터, 캐시, 체크포인트, 로그가 분산되는 문제를 완화하였다.",
}


def main() -> None:
    if not DOCX.exists():
        raise SystemExit(f"missing docx: {DOCX}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = DOCX.with_name(f"{DOCX.stem}_잔여용어정리전백업_{stamp}{DOCX.suffix}")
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
