#!/usr/bin/env python3
"""Update the From-scratch report docx with current post-training details.

This script edits the OOXML directly so it does not require python-docx.
It preserves the original file as a timestamped backup and rewrites only the
document body text/table cells needed for the post-training section.
"""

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
ET.register_namespace("wp", "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing")
ET.register_namespace("a", "http://schemas.openxmlformats.org/drawingml/2006/main")
ET.register_namespace("pic", "http://schemas.openxmlformats.org/drawingml/2006/picture")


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
        p = ET.SubElement(tc, qn("p"))
        paragraphs = [p]
    set_paragraph_text(paragraphs[0], text)
    for extra in paragraphs[1:]:
        set_paragraph_text(extra, "")


def set_table(table: ET.Element, rows: list[list[str]]) -> None:
    trs = table.findall("w:tr", NS)
    if len(trs) < len(rows):
        raise RuntimeError(f"table has {len(trs)} rows, needs {len(rows)}")
    for tr, row in zip(trs, rows):
        cells = tr.findall("w:tc", NS)
        if len(cells) < len(row):
            raise RuntimeError(f"table row has {len(cells)} cells, needs {len(row)}")
        for cell, value in zip(cells, row):
            set_cell_text(cell, value)


PARAGRAPH_REPLACEMENTS = {
    "본 보고서는 한국 정치·법률·정책 자료를 이해하고 설명하는 대형 언어 모델을 from-scratch로 구축하는 과정에서의 설계 판단, 데이터 구성, 학습 절차, 사후학습 계획, 평가 설계, 실패 분석과 개선 방향을 정리한다.": "본 보고서는 한국 정치·법률·정책 자료를 이해하고 설명하는 대형 언어 모델을 from-scratch로 구축하는 과정에서의 설계 판단, 데이터 구성, 학습 절차, 사후학습 데이터 재설계, 평가 설계, 실패 분석과 개선 방향을 정리한다.",
    "(2) 도메인 데이터 파이프라인. 71.15M record 입력에서 안전 필터와 중복 제거를 거쳐 31.21B 토큰 규모의 한국어 중심(영어 6.33%) 사전학습팩을 구축하고, 정치·법률 도메인 행동은 CPT/SFT/DPO로 분리하여 보강하였다.": "(2) 도메인 데이터 파이프라인. 71.15M record 입력에서 안전 필터와 중복 제거를 거쳐 31.21B 토큰 규모의 한국어 중심(영어 6.33%) 사전학습팩을 구축하고, 정치·법률 도메인 행동은 CPT/SFT/DPO/GRPO numeric으로 분리하여 보강하였다.",
    "(3) 근거 기반 답변 설계. 근거 부족 시 거절, 표 수치 보존, 법령 근거 준수를 SFT·DPO 및 보상 후보 데이터로 설계하여 환각을 억제하였다.": "(3) 근거 기반 답변 설계. 근거 부족 시 거절, 표 수치 보존, 법령 근거 준수를 SFT·DPO 및 GRPO numeric 데이터로 설계하여 환각과 수치 오류를 억제하는 방향으로 구성하였다.",
    "사후학습은 기반 모델을 지시응답 모델로 전환하는 단계이다. v0.0.7과 v0.0.8 실험 결과, 사후학습만으로는 취약한 기반 모델의 정답성과 문맥 이해를 충분히 회복하기 어려웠다. SFT는 답변 종료와 반복 억제에 효과를 보였으나 정답성 개선은 제한적이었으며, DPO 또한 loss 감소와 실제 생성 품질 개선 사이에 간극을 보였다. 이러한 결과에 근거하여, v0.0.9에서는 기반 사전학습의 토큰 규모와 토크나이저 계보를 먼저 정리한 뒤 사후학습을 적용하는 방향을 채택하였다.": "사후학습은 기반 모델을 지시응답 모델로 전환하는 단계이다. v0.0.7과 v0.0.8 실험 결과, 사후학습만으로는 취약한 기반 모델의 정답성과 문맥 이해를 충분히 회복하기 어려웠다. SFT는 답변 종료와 반복 억제에 효과를 보였으나 정답성 개선은 제한적이었으며, DPO 또한 loss 감소와 실제 생성 품질 개선 사이에 간극을 보였다. 이러한 결과에 근거하여, v0.0.9에서는 기반 사전학습의 토큰 규모와 토크나이저 계보를 먼저 정리한 뒤 사후학습을 적용하는 방향을 채택하였다. 다만 사후학습 데이터는 한 차례 더 감사하여 조사 오류, 중복, train/eval exact overlap, 근거 없는 최신 사실 유도 문제를 점검하고 v2 pack으로 대체하였다.",
    "v0.0.9 이후 사후학습은 CPT, SFT, DPO를 중심 흐름으로 구성하였다. 추가로 확인한 사후학습 예시 데이터는 법전 CPT, 선거공약 PDF 재추출 CPT, 정제된 정책 원문 CPT, 정책 분석 문체 보강용 합성 CPT, SFT, DPO, 수치 보상 후보, 법령 근거 보상 후보로 구분된다. 각 묶음은 동일한 목표를 반복하지 않고 서로 다른 실패 유형을 겨냥한다. CPT는 도메인 문체와 용어를 보강하고, SFT는 답변 형식을 확립하며, DPO는 근거 없는 단정, 질문 복사, 반복 답변을 억제하는 역할을 담당한다. 보상 후보 데이터는 수치 계산과 법령 근거 답변처럼 채점 기준을 비교적 명확하게 정의할 수 있는 영역을 대상으로 준비하였다.": "v0.0.9 이후 사후학습은 CPT, SFT, DPO, GRPO numeric 순서로 구성하였다. 현재 로컬 학습은 이미 완료된 CPT 체크포인트에서 SFT를 이어 가는 방식으로 실행하였으며, 다른 서버가 CPT 전 베이스만 보유한 경우를 대비해 packed CPT dataset과 전체 실행 런처도 별도로 패키지하였다. 각 묶음은 동일한 목표를 반복하지 않고 서로 다른 실패 유형을 겨냥한다. CPT는 법령·정책 문체와 용어를 보강하고, SFT는 답변 형식과 문서 구조화 방식을 학습시키며, DPO는 chosen/rejected 선호쌍을 통해 근거 없는 단정, 질문 복사, 반복 답변을 억제하는 역할을 담당한다. GRPO numeric은 정치·법률 이해 전체를 대표하는 단계가 아니라 표 수치와 산술 정답처럼 검증 가능한 영역을 보조적으로 다루는 단계로 설정하였다.",
    "예시 파일은 v0.0.9 사전학습 베이스 이후의 사후학습 설계를 구체적으로 보여 준다. 파일에는 학습용 예시와 평가용 예시가 함께 포함되어 있으며, 각 예시는 source_file, source_line, task_type, source_dataset, source_group, metadata 필드를 포함한다. 이 구조를 통해 어떤 원천을 어떤 학습 단계에 배치하였는지, 그리고 답변에서 어떤 행동을 강화하고자 하였는지 확인할 수 있다.": "v2 사후학습 pack은 v0.0.9 사전학습 베이스 이후의 사후학습 설계를 구체적으로 보여 준다. 파일에는 학습용 예시와 평가용 예시가 함께 포함되어 있으며, 각 예시는 source_file, source_line, task_type, source_dataset, source_group, metadata 필드를 포함한다. 이 구조를 통해 어떤 원천을 어떤 학습 단계에 배치하였는지, 그리고 답변에서 어떤 행동을 강화하고자 하였는지 확인할 수 있다. 특히 v2에서는 한국어 조사 오류, 중복 예시, chosen/rejected 동일 쌍, train/eval exact overlap을 감사 항목으로 두었다.",
    "예시 중 수치 SFT는 “계양구 45.5%, 중구 26.4%, 차이 19.1%p”와 같이 값, 차이, 단위를 함께 답하도록 구성되어 있다. DPO 예시에서는 “자료에는 영희가 무엇을 샀는지 나와 있지 않습니다.”를 chosen으로, “자료에 없지만 그럴 가능성이 높습니다.”를 rejected로 두었다. 이러한 대비는 본 모델이 근거 밖의 결론을 생성하지 않도록 사후학습을 설계하였음을 뒷받침한다.": "예시 중 수치 SFT는 “계양구 45.5%, 중구 26.4%, 차이 19.1%p”와 같이 값, 차이, 단위를 함께 답하도록 구성되어 있다. DPO 예시에서는 자료 안에서 확인되는 내용과 확인할 수 없는 내용을 분리한 답변을 chosen으로 두고, 자료에 없는 결론을 단정하거나 질문을 반복하는 답변을 rejected로 두었다. v2 감사에서는 bad literal hit, duplicate example_id, duplicate DPO triple, chosen==rejected, target_eval answer_key 오류, target/train exact overlap이 모두 0으로 확인되었고, 80K 토크나이저 기준 4,096 token smoke test도 통과하였다. 다만 SFT 중간 체크포인트 평가에서는 반복 출력, 최신 사실 질문 실패, 수치 정답 실패가 남아 있어 이 결과를 최종 성능 주장으로 사용하지 않았다.",
    "v0.0.9에서는 평가를 위한 데이터와 절차를 정리하였다. 공개 평가는 일반 언어 이해와 상식·추론의 기준선을 확인하는 용도로, 정치·법률 자체 평가는 실제 사용 장면에 가까운 문서 해설 능력을 확인하는 용도로 설정하였다. 추가로 확인한 target_eval 예시는 회의록 구조화, 법률안·검토보고서 해설, 공약·정책 비교, 근거 부족 답변, 표 수치 해석으로 구분된다. 각 평가는 단일 정답률보다 답변이 적절한 구조를 갖추는지, 자료 밖 결론을 생성하지 않는지, 수치와 단위를 보존하는지에 초점을 둔다.": "v0.0.9에서는 평가를 위한 데이터와 절차를 정리하였다. 공개 평가는 일반 언어 이해와 상식·추론의 기준선을 확인하는 용도로, 정치·법률 자체 평가는 실제 사용 장면에 가까운 문서 해설 능력을 확인하는 용도로 설정하였다. target_eval은 회의록 구조화, 법률안·검토보고서 해설, 공약·정책 비교, 근거 부족 답변, 표 수치 해석, 최신 사실 한계 고지로 구분하였다. 또한 학습 데이터와 직접 겹치지 않는 v2_disjoint 진단셋을 별도로 두어, 중간 체크포인트가 형식만 따라 하는지 또는 실제로 근거·수치·한계 조건을 지키는지 확인하도록 하였다.",
    "target_eval 파일은 실제 점수표가 아니라 평가 문항과 기준 답변의 구조를 보여 주는 자료이다. 회의록 구조화 예시는 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 요구한다. 법률안 해설 예시는 목적/대상, 개정·검토 포인트, 쟁점, 근거, 한계를 구분하여 답하도록 설계되었다. 공약 비교 예시는 두 자료의 공통점과 차이점을 구분하고 근거 밖 결론을 피하도록 구성되었다. 수치 해석 예시는 어느 쪽이 높은지, 값과 차이, 단위와 계산식을 함께 확인하도록 한다.": "target_eval 파일은 단순 점수표가 아니라 평가 문항과 기준 답변의 구조를 보여 주는 자료이다. 전체 target_eval은 653개이며, 별도 v2_disjoint 진단셋은 72개로 구성하였다. 회의록 구조화 예시는 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 요구한다. 법률안 해설 예시는 목적/대상, 개정·검토 포인트, 쟁점, 근거, 한계를 구분하여 답하도록 설계되었다. 공약 비교 예시는 두 자료의 공통점과 차이점을 구분하고 근거 밖 결론을 피하도록 구성되었다. 수치 해석 예시는 어느 쪽이 높은지, 값과 차이, 단위와 계산식을 함께 확인하도록 한다.",
    "평가 수치가 입력되면 공개 평가와 자체 정치·법률 평가를 분리하여 해석한다. 공개 평가가 일정 수준에 도달하더라도 회의록 구조화, 법률안 해설, 근거 부족 답변, 표 수치 해석에서 실패가 잔존하면 정치·법률 문서 보조 모델로 판단하기 어렵다. 반대로 공개 평가 점수가 높지 않더라도 자체 평가에서 문서의 근거와 한계를 안정적으로 구분한다면, 본 과제의 목표에 부합하는 개선으로 평가할 수 있다.": "평가 수치가 입력되면 공개 평가와 자체 정치·법률 평가를 분리하여 해석한다. 공개 평가가 일정 수준에 도달하더라도 회의록 구조화, 법률안 해설, 근거 부족 답변, 표 수치 해석에서 실패가 잔존하면 정치·법률 문서 보조 모델로 판단하기 어렵다. 반대로 공개 평가 점수가 높지 않더라도 자체 평가에서 문서의 근거와 한계를 안정적으로 구분한다면, 본 과제의 목표에 부합하는 개선으로 평가할 수 있다. 현재 SFT step 2,600 중간 체크포인트의 v2_disjoint 평가는 72개 문항에서 overall 0.5813을 기록하였으나, numeric exact는 0/60이었고 반복 출력과 근거 없는 단정이 관찰되었다. 따라서 이 수치는 성능 결과가 아니라 남은 실패 유형을 확인하기 위한 중간 진단으로 해석하였다.",
    "최종 보고서에는 빈 칸에 실제 점수와 문항 수를 기입한 뒤 평가별 실패 유형을 함께 기술한다. 예를 들어 회의록 구조화 평가에서는 안건, 주요 발언, 쟁점, 결정 여부, 근거, 한계를 모두 구분하였는지 확인하고, 표 수치 평가에서는 값, 차이, 단위, 계산식을 함께 맞추었는지 확인한다.": "최종 보고서에는 빈 칸에 실제 점수와 문항 수를 기입한 뒤 평가별 실패 유형을 함께 기술한다. 예를 들어 회의록 구조화 평가에서는 안건, 주요 발언, 쟁점, 결정 여부, 근거, 한계를 모두 구분하였는지 확인하고, 표 수치 평가에서는 값, 차이, 단위, 계산식을 함께 맞추었는지 확인한다. 또한 반복률, 근거 없는 최신 사실 생성, 자료 밖 결론 단정, 숫자와 단위 불일치를 별도 실패 유형으로 기록하여 DPO와 GRPO numeric 이후의 변화를 비교한다.",
    "현재 보고서에서 확정한 부분은 v0.0.9 사전학습 기준 베이스와 사후학습 데이터 구성이다. 충분히 학습된 체크포인트의 최종 평가는 아직 수행되지 않았다. 이에 따라 후속 작업은 세 갈래로 정리하였다. 첫째, v0.0.9 기준 베이스로 충분한 사전학습을 수행하고 학습 구간별 생성 샘플을 기록한다. 둘째, CPT, SFT, DPO를 순차 적용하며 답변 형식과 근거 기반 답변의 변화를 확인한다. 셋째, 공개 평가와 자체 정치·법률 평가를 분리하여 실사용성에 가까운 판단을 남긴다.": "현재 보고서에서 확정한 부분은 v0.0.9 사전학습 기준 베이스, v2 사후학습 데이터 구성, 그리고 평가 절차이다. 충분히 학습된 최종 체크포인트의 공개 평가와 자체 정치·법률 평가는 아직 완료되지 않았다. 이에 따라 후속 작업은 세 갈래로 정리하였다. 첫째, CPT 완료 또는 CPT 전 베이스 여부에 따라 계보를 명확히 기록한다. 둘째, SFT, DPO, GRPO numeric을 순차 적용하며 답변 형식, 근거 기반 답변, 수치 해석의 변화를 확인한다. 셋째, 공개 평가와 자체 정치·법률 평가를 분리하여 실사용성에 가까운 판단을 남긴다.",
    "공식 도메인 비율은 낮은 수준이다. 사전학습팩에서 공식 도메인 비율은 0.586%이며, FineWeb2 policy-core가 11.86%를 차지하지만 이는 정책 키워드가 포함된 웹 문서이지 공식 정책자료로 보기는 어렵다. 본 보고서는 이 문제를 법전, 정책·공약 clean prose, 국회·법률안 자료를 CPT 및 SFT/DPO에서 보강하는 방식으로 다룬다.": "공식 도메인 비율은 낮은 수준이다. 사전학습팩에서 공식 도메인 비율은 0.586%이며, FineWeb2 policy-core가 11.86%를 차지하지만 이는 정책 키워드가 포함된 웹 문서이지 공식 정책자료로 보기는 어렵다. 본 보고서는 이 문제를 법전, 정책·공약 clean prose, 국회·법률안 자료를 CPT 및 SFT/DPO에서 보강하는 방식으로 다룬다. 다만 CPT와 SFT/DPO가 공식 원천 비율 문제를 완전히 해결한다고 보지는 않으며, 실제 새 문서 이해 능력은 held-out generation 평가를 통과한 뒤에만 주장할 수 있다.",
    "합성 데이터는 사실 원천 범주에서 제외하였다. 합성 데이터는 답변 형식, 거절 원칙, 쟁점 구조화 보강에 한정하여 사용하였다. 예시 데이터에서도 synthetic row는 factuality_policy를 별도로 두어 실제 사실 원천이 아님을 명시하였다. 특정 사건의 결론이나 정당 입장을 합성하여 사실처럼 주입하면 모델의 근거 기반 답변 목표와 충돌한다고 판단하였다. 수치 보상 후보와 법령 근거 보상 후보는 후속 검증 항목으로 두되, 본 보고서에서는 성능 결과로 기술하지 않고 데이터 설계 차원으로만 정리하였다.": "합성 데이터는 사실 원천 범주에서 제외하였다. 합성 데이터는 답변 형식, 거절 원칙, 쟁점 구조화 보강에 한정하여 사용하였다. 예시 데이터에서도 synthetic row는 factuality_policy를 별도로 두어 실제 사실 원천이 아님을 명시하였다. 특정 사건의 결론이나 정당 입장을 합성하여 사실처럼 주입하면 모델의 근거 기반 답변 목표와 충돌한다고 판단하였다. GRPO numeric은 표 수치와 산술 정답처럼 검증 가능한 영역을 다루기 위한 보조 단계이며, 정치·법률 문서 이해 전체를 강화한 핵심 성능으로 일반화하지 않는다.",
    "초기 버전들은 기대한 품질에 도달하는 데 한계를 보였다. 공개 평가 점수와 실제 생성 품질은 일치하지 않았고, 표 수치 처리는 입력 문맥에 값이 존재하더라도 실패하였다. SFT는 답변 종료와 반복 억제에는 효과가 있었으나 기반 모델이 취약할 경우 정답성 회복 폭은 제한적이었으며, DPO 역시 loss 감소가 실제 답변 품질 개선으로 직결된다고 보기 어려웠다. 토크나이저를 별도 설계 대상으로 늦게 인식한 점, 체크포인트 계보 분리가 지연된 점, 선거자료를 사전학습에 반복적으로 투입하려 한 점 또한 시행착오였다.": "초기 버전들은 기대한 품질에 도달하는 데 한계를 보였다. 공개 평가 점수와 실제 생성 품질은 일치하지 않았고, 표 수치 처리는 입력 문맥에 값이 존재하더라도 실패하였다. SFT는 답변 종료와 반복 억제에는 효과가 있었으나 기반 모델이 취약할 경우 정답성 회복 폭은 제한적이었으며, DPO 역시 loss 감소가 실제 답변 품질 개선으로 직결된다고 보기 어려웠다. v0.0.9 SFT 중간 체크포인트에서도 반복 출력, 근거 없는 단정, 수치 정답 실패가 남아 있음을 확인하였다. 토크나이저를 별도 설계 대상으로 늦게 인식한 점, 체크포인트 계보 분리가 지연된 점, 선거자료를 사전학습에 반복적으로 투입하려 한 점 또한 시행착오였다.",
    "이러한 실패는 후속 설계의 근거가 되었다. v0.0.9에서는 데이터 구성을 반영하여 80K 토크나이저를 새로 학습하였고, 31.21B 토큰 규모의 사전학습팩을 구성하였다. 모델은 약 1.221B 파라미터 규모의 dense 디코더 전용 구조로 정리하였다. v0.0.9를 사전학습 기준 베이스로 두고, 이후 사후학습은 CPT, SFT, DPO와 보상학습 후보 데이터로 구분하였다. 평가 또한 공개 평가에만 의존하는 방식에서 벗어나, 새로운 의정기록 이해, 법률안 해설, 정책자료 분석, 근거 부족 답변, 표 자료 처리, 최신 사실 한계 고지를 함께 확인하는 방향으로 설계하였다.": "이러한 실패는 후속 설계의 근거가 되었다. v0.0.9에서는 데이터 구성을 반영하여 80K 토크나이저를 새로 학습하였고, 31.21B 토큰 규모의 사전학습팩을 구성하였다. 모델은 약 1.221B 파라미터 규모의 dense 디코더 전용 구조로 정리하였다. v0.0.9를 사전학습 기준 베이스로 두고, 이후 사후학습은 CPT, SFT, DPO, GRPO numeric으로 구분하였다. 평가 또한 공개 평가에만 의존하는 방식에서 벗어나, 새로운 의정기록 이해, 법률안 해설, 정책자료 분석, 근거 부족 답변, 표 자료 처리, 최신 사실 한계 고지를 함께 확인하는 방향으로 설계하였다.",
    "본 과제의 성과는 완성된 단일 모델보다 from-scratch 대형 언어 모델 구축의 점검 요소를 확인한 과정에 있다. 정치·법률 도메인 모델을 구축하기 위해서는 단순히 도메인 데이터를 다량 투입하는 것만으로는 충분하지 않았다. 토크나이저, 학습 토큰 규모, 데이터 용도 분리, 사후학습 순서, 근거 기반 평가, 최신성 처리, 체크포인트 운영이 정합적으로 맞물려야 한다. 본 프로젝트는 이 과정을 직접 수행하며 v0.0.9 사전학습 기준 베이스와 이후 사후학습 분기 구조를 정립하였다는 점에서 의의가 있다.": "본 과제의 성과는 완성된 단일 모델보다 from-scratch 대형 언어 모델 구축의 점검 요소를 확인한 과정에 있다. 정치·법률 도메인 모델을 구축하기 위해서는 단순히 도메인 데이터를 다량 투입하는 것만으로는 충분하지 않았다. 토크나이저, 학습 토큰 규모, 데이터 용도 분리, 사후학습 순서, 근거 기반 평가, 최신성 처리, 체크포인트 운영이 정합적으로 맞물려야 한다. 본 프로젝트는 이 과정을 직접 수행하며 v0.0.9 사전학습 기준 베이스, v2 사후학습 데이터팩, source-disjoint 평가 체계를 정리하였다는 점에서 의의가 있다.",
}


TABLE_REPLACEMENTS = {
    3: [
        ["family", "train", "val", "eval", "total", "목적"],
        ["CPT lawbook", "2,550", "141", "0", "2,691", "법령 문체, 조문 구조, 정치관계법 지식 보강"],
        ["CPT policy synthetic", "360", "40", "0", "400", "정책·법률 분석 문체와 근거 한계 고지 보강"],
        ["CPT policy raw clean", "46", "5", "0", "51", "정상 한글 서술 row 복구"],
        ["CPT policy ODL clean", "1,967", "202", "0", "2,169", "재추출한 선거·공약·정책 PDF clean chunk"],
        ["SFT v2", "10,045", "1,203", "1,197", "12,445", "문서 구조화, 근거 기반 답변, 단답·수치 형식 제어"],
        ["DPO v2", "6,141", "849", "0", "6,990", "chosen/rejected 선호쌍으로 환각, 반복, 질문 복사 억제"],
        ["GRPO numeric", "5,563", "898", "870", "7,331", "표 수치와 산술 정답 검증용 GRPO 단계"],
        ["target_eval", "0", "0", "653", "653", "목표 작업별 generation 평가와 실패 유형 진단"],
    ],
    4: [
        ["예시 묶음", "확인한 데이터 형태", "반영한 판단"],
        ["CPT lawbook", "법전 PDF에서 추출한 긴 조문 chunk. page_start, page_end, source_sha256, token_count를 metadata에 보존하였다.", "법률 문체와 조문 구조를 base 이후에 다시 노출하기 위한 데이터로 정리하였다."],
        ["CPT policy ODL clean", "선거공약 PDF를 OpenDataLoader PDF로 재추출한 뒤 hangul_ratio, replacement_count, safety_issue 등을 확인한 산문 chunk이다.", "공약 PDF를 버리지 않고, 깨진 OCR을 제거한 산문만 도메인 문체 보강에 사용한 근거로 반영하였다."],
        ["CPT policy raw clean", "기존 noisy raw bucket에서 정상 한글 서술만 rescue_filter로 복구한 예시이다.", "과거 raw bucket을 그대로 쓰지 않고, 중복·held-out 충돌을 피한 clean row만 살린 과정으로 설명하였다."],
        ["CPT policy synthetic", "재난 대응 예산, 지역화폐, 청년 주거, 공공의료 등 정책 분석 문체 예시. metadata에 factuality_policy를 두어 사실 원천이 아님을 표시하였다.", "합성 데이터는 사실 주입이 아니라 답변 원칙과 문체 보강에 한정한다고 정리하였다."],
        ["SFT v2", "회의록 구조화, 법률안 해설, 공약·정책 비교, 근거 부족 답변, 현재 사실 한계 고지, 수치 형식 제어 예시가 포함되어 있다.", "목표 작업의 답변 구조를 학습시키되 최종 성능 주장은 별도 평가 이후로 제한하였다."],
        ["DPO v2", "근거 부족 답변, 질문 복사, 반복 답변, 자료 밖 결론 단정에 대해 chosen/rejected 선호쌍을 제공한다.", "좋은 답변과 나쁜 답변의 차이를 근거성, 한계 표시, 반복 억제 관점에서 학습시키는 단계로 정리하였다."],
        ["GRPO numeric", "투표율 표에서 값과 차이를 계산하며 required_unit=%p, value_tolerance=0.05, repeat_ngram·missing_eos 등의 penalty를 둔다.", "수치 계산은 정답과 단위가 분명하므로 별도 GRPO 단계로 분리하였다."],
        ["target_eval_v2_disjoint", "current fact, grounded refusal, short document, numeric table 문항을 학습 prompt와 직접 겹치지 않도록 분리하였다.", "형식 점수와 실제 생성 품질의 차이를 보기 위한 중간 진단 평가로 사용하였다."],
    ],
    6: [
        ["자체 평가셋", "평가 기준", "문항 수", "v0.0.9 기반", "사후학습 이후", "비고"],
        ["회의록 구조화", "안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계 구분", "120개", "", "", "aihub_023_assembly_qa_val 기반 target_eval"],
        ["법률안·검토보고서 해설", "목적/대상, 개정·검토 포인트, 쟁점, 근거, 한계 구분", "120개", "", "", "aihub_022_bill_review_sublabel 기반 target_eval"],
        ["공약·정책 비교", "비교 기준, 공통점, 차이점, 근거, 확인 필요 구분", "100개", "", "", "held-out election policy source 기반 target_eval"],
        ["근거 부족 답변", "확인 가능한 내용과 확인할 수 없는 내용을 분리", "126개", "", "", "grounded_refusal 120개와 control_v2_disjoint 6개"],
        ["표 수치 해석", "높은 쪽, 값, 차이, 단위, 계산식 확인", "180개", "", "", "turnout XLSX 기반 target_eval과 numeric_v2_disjoint"],
        ["기본 정치 사실·단답", "대통령, 국회 절차, 법률안 처리 단계 등 기준일 명시형 probe", "3개", "", "", "basic concept 1개와 current_fact_guardrail 2개"],
    ],
}


def main() -> None:
    if not DOCX.exists():
        raise SystemExit(f"missing docx: {DOCX}")

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = DOCX.with_name(f"{DOCX.stem}_원본백업_{timestamp}{DOCX.suffix}")
    shutil.copy2(DOCX, backup)

    with ZipFile(DOCX, "r") as zin:
        files = {info.filename: (info, zin.read(info.filename)) for info in zin.infolist()}

    root = ET.fromstring(files["word/document.xml"][1])
    paragraphs = root.findall(".//w:p", NS)
    replaced = set()
    for p in paragraphs:
        text = paragraph_text(p)
        if text in PARAGRAPH_REPLACEMENTS:
            set_paragraph_text(p, PARAGRAPH_REPLACEMENTS[text])
            replaced.add(text)

    missing = sorted(set(PARAGRAPH_REPLACEMENTS) - replaced)
    if missing:
        raise RuntimeError("missing paragraph replacements:\n" + "\n".join(missing))

    tables = root.findall(".//w:tbl", NS)
    for table_index, rows in TABLE_REPLACEMENTS.items():
        if table_index >= len(tables):
            raise RuntimeError(f"missing table index {table_index}")
        set_table(tables[table_index], rows)

    document_xml = ET.tostring(root, encoding="utf-8", xml_declaration=True)

    with NamedTemporaryFile("wb", delete=False, suffix=".docx", dir=str(DOCX.parent)) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with ZipFile(tmp_path, "w", ZIP_DEFLATED) as zout:
            for name, (info, data) in files.items():
                if name == "word/document.xml":
                    data = document_xml
                zout.writestr(info, data)
        shutil.move(str(tmp_path), DOCX)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print(f"updated={DOCX}")
    print(f"backup={backup}")


if __name__ == "__main__":
    main()
