#!/usr/bin/env python3
"""Add concrete post-training examples to the From-scratch report docx."""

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


def make_paragraph(text: str, template: ET.Element | None = None) -> ET.Element:
    p = ET.Element(qn("p"))
    if template is not None:
        ppr = template.find("w:pPr", NS)
        if ppr is not None:
            p.append(copy.deepcopy(ppr))
    set_paragraph_text(p, text)
    return p


OLD_INTRO = (
    "v2 사후학습 pack은 v0.0.9 사전학습 베이스 이후의 사후학습 설계를 구체적으로 보여 준다. "
    "파일에는 학습용 예시와 평가용 예시가 함께 포함되어 있으며, 각 예시는 source_file, source_line, "
    "task_type, source_dataset, source_group, metadata 필드를 포함한다. 이 구조를 통해 어떤 원천을 어떤 "
    "학습 단계에 배치하였는지, 그리고 답변에서 어떤 행동을 강화하고자 하였는지 확인할 수 있다. 특히 "
    "v2에서는 한국어 조사 오류, 중복 예시, chosen/rejected 동일 쌍, train/eval exact overlap을 감사 "
    "항목으로 두었다."
)

NEW_INTRO = (
    "v2 사후학습 pack은 보고서 독자가 JSONL 파일을 직접 열어 보지 않아도 설계 의도를 확인할 수 있도록, "
    "원천과 학습 단계를 함께 기록한 묶음으로 구성하였다. 실제 파일의 공통 축은 example_id, task_type, "
    "source_dataset, source_group, metadata이고, source_file은 metadata 안의 원문 파일명·압축파일명·sheet/member "
    "경로로 남겼다. 보고서에서 함께 적는 source_line은 예시 위치를 추적할 수 있도록 붙인 JSONL 줄 번호이다. "
    "task_type은 모델에 요구한 작업 종류, source_dataset은 예시가 만들어진 원천 데이터셋, source_group은 같은 "
    "목적의 예시 묶음, metadata는 정답값·허용오차·금지어·분할 정책처럼 학습이나 평가에 필요한 부가 조건을 뜻한다. "
    "CPT는 text, SFT는 prompt/completion, DPO는 prompt/chosen/rejected, GRPO numeric은 prompt/answer/reward_spec, "
    "target_eval은 prompt/reference_answer/required_terms/forbidden_terms/answer_key를 중심으로 저장하였다."
)

OLD_BRIDGE = (
    "예시 중 수치 SFT는 “계양구 45.5%, 중구 26.4%, 차이 19.1%p”와 같이 값, 차이, 단위를 함께 답하도록 구성되어 "
    "있다. DPO 예시에서는 자료 안에서 확인되는 내용과 확인할 수 없는 내용을 분리한 답변을 chosen으로 두고, 자료에 "
    "없는 결론을 단정하거나 질문을 반복하는 답변을 rejected로 두었다. v2 감사에서는 bad literal hit, duplicate "
    "example_id, duplicate DPO triple, chosen==rejected, target_eval answer_key 오류, target/train exact overlap이 "
    "모두 0으로 확인되었고, 80K 토크나이저 기준 4,096 token smoke test도 통과하였다. 다만 SFT 중간 체크포인트 "
    "평가에서는 반복 출력, 최신 사실 질문 실패, 수치 정답 실패가 남아 있어 이 결과를 최종 성능 주장으로 사용하지 않았다."
)

NEW_BRIDGE = (
    "위 표는 각 묶음의 역할을 요약한 것이고, 아래 실제 예시는 입력과 목표 출력이 어떻게 구성되는지를 보여 준다. "
    "CPT 원문 chunk는 길기 때문에 앞부분만 제시하였다. v2 감사에서는 bad literal hit, duplicate example_id, "
    "duplicate DPO triple, chosen==rejected, target_eval answer_key 오류, target/train exact overlap이 모두 0으로 "
    "확인되었고, 80K 토크나이저 기준 4,096 token smoke test도 통과하였다. 다만 SFT 중간 체크포인트 평가에서는 반복 "
    "출력, 최신 사실 질문 실패, 수치 정답 실패가 남아 있어 이 결과를 최종 성능 주장으로 사용하지 않았다."
)


EXAMPLE_PARAGRAPHS = [
    "사후학습 실제 예시",
    "예시 1. CPT 법령 원문 chunk",
    "source_file: cpt_lawbook/train.jsonl, source_line: 1",
    "example_id: cpt_lawbook:000648d70df4244f1d85",
    "task_type: continued_pretraining_lawbook",
    "source_dataset: lawbook_pdf_2026-06-11",
    "source_group: lawbook_local_admin_welfare",
    "metadata: source_file=data/법전/읍면동 행정복지센터 주요 업무별 관련 법령 목록.pdf, page_start=895, page_end=899, token_count=2773, split_policy=chunk_hash_eval_5_val_5",
    "text: 문서: 읍면동 행정복지센터 주요 업무별 관련 법령 목록",
    "text: 출처파일: 읍면동 행정복지센터 주요 업무별 관련 법령 목록.pdf",
    "text: 쪽: 895-899",
    "text: 본문:",
    "text: 「아동복지법 시행규칙」",
    "text: 제11조의5(퇴소조치 등) ① 법 제15조제1항제3호에 따라 보호대상아동을 보호 중인 사람과 같은 항 제4호에 따라 보호대상아동을 보호 중인 아동복지시설의 장은 영 제21조의4제1항에 따 라 보호조치를 종료하거나 해당 시설에서 퇴소시키려는 경우에는 별지 제10호의3서식을 관할 시ㆍ도지사 또는 시장ㆍ군수ㆍ구청장에게 제출해야 한다. <신설 2021. 6. 30.>",
    "text: ② 법 제16조제2항에서 “친권자, 후견인 등 보건복지부령으로 정하는 자”란 친권자, 후견인, 아동복지시설의 장, 법 제10조의2제1항에 따른 국가아동권리보장원(이하 “보장원”이라 한다)의 장, 법 제45조에 따른 아동보호전문기관(이하 “아동보호전문기관”이라 한다)의 장 및 가정위탁지원센터의 장을 말한다.<개정 2019. 7. 16., 2021. 6. 30., 2026. 5. 12.>",
    "예시 2. CPT 공약·정책 원문 chunk",
    "source_file: cpt_policy_opendataloader_clean/train.jsonl, source_line: 1",
    "example_id: cpt_policy_opendataloader_clean:4c584e53582b950d5f7c",
    "task_type: continued_pretraining_policy_raw_clean",
    "source_dataset: election_policy_pdf_opendataloader_2026-06-13",
    "source_group: cpt_policy_opendataloader_clean",
    "metadata: source_file_name=5회지선_당선자공약_본문_인쇄용.pdf, page_start=1, page_end=4, rescue_method=opendataloader_pdf_reextract_then_strict_filter",
    "text: 문서: 5회지선_당선자공약_본문_인쇄용",
    "text: 출처파일: 5회지선_당선자공약_본문_인쇄용.pdf",
    "text: 추출도구: opendataloader-pdf",
    "text: 쪽: 1-4",
    "text: 본문:",
    "text: 2010. 6. 2 실시 제5회 전국동시지방선거 당선자 선거공약 모음집 중앙선거관리위원회는 제5회 전국동시지방선거가 매니페스토 정책선거로 치러질 수 있는 기반을 마련하고, 선거후 당선자의 공약 이행에 대한 각계각층의 지속적인 관심 유도 및 이행평가를 돕기 위하여 정당·정책정보시스템(http://party.nec.go.kr)에 게시·공개되었던 내용 중 시·도지사, 교육감, 구·시·군의장 당선자의 핵심공약을 모아 책자로 발간하게 된 것입니다.",
    "예시 3. SFT 수치 질의응답",
    "source_file: sft/train.jsonl, source_line: 1",
    "example_id: regen_numeric_sft:11e8e1c75102e8409e",
    "task_type: numeric_table_interpretation",
    "source_dataset: election_tables_turnout_2026-05-25_1100",
    "source_group: regen_numeric_table_exact",
    "prompt: <|system|> 너는 한국 선거·공약·정당정책·국회·법률 자료를 근거로 답하는 정책 분석 보조자다. 문서에 없는 내용은 단정하지 않고, 확인 가능한 근거와 한계를 함께 말한다. <|end|>",
    "prompt: <|user|> 다음 표 수치 질문에 답하라. 값, 차이, 단위를 함께 말하라.",
    "prompt: 자료: 제8회_전국동시지방선거_투표율_분석.zip / 인천",
    "prompt: 표 데이터: - 부평구: 투표율 32.8% - 옹진군: 투표율 28.6%",
    "prompt: 질문: 부평구와 옹진군의 투표율 값을 비교하고 차이를 %p 단위로 계산하라. <|end|> <|assistant|>",
    "completion: 부평구의 투표율은 32.8%, 옹진군의 투표율은 28.6%이다. 계산식은 |32.8 - 28.6| = 4.2%p이며, 부평구가 더 높다. <|end|>",
    "metadata: source_answer_key={left=부평구, left_value=32.8, right=옹진군, right_value=28.6, value=4.2, unit=%p, tolerance=0.05}",
    "예시 4. DPO 선호 학습 쌍",
    "source_file: dpo/train.jsonl, source_line: 1",
    "example_id: regen_numeric_dpo:11e8e1c75102e8409e",
    "task_type: numeric_table_interpretation_preference",
    "source_dataset: election_tables_turnout_2026-05-25_1100",
    "source_group: regen_numeric_table_exact",
    "prompt: 예시 3과 같은 부평구·옹진군 투표율 비교 질문",
    "chosen: 부평구의 투표율은 32.8%, 옹진군의 투표율은 28.6%이다. 계산식은 |32.8 - 28.6| = 4.2%p이며, 부평구가 더 높다. <|end|>",
    "rejected: 부평구와 옹진군의 투표율 차이는 61.4%p이며, 옹진군이 더 높다. 원자료의 두 값을 따로 확인할 필요는 없다. <|end|>",
    "metadata: DPO는 같은 질문에서 계산값·높은 쪽·근거 태도가 맞는 답변을 chosen으로 두고, 계산 오류와 과잉 단정을 포함한 답변을 rejected로 두었다.",
    "예시 5. GRPO numeric 채점 예시",
    "source_file: grpo_numeric/train.jsonl, source_line: 1",
    "example_id: grpo_numeric:turnout_numeric_qa:642f4fb3d853fba7",
    "task_type: turnout_numeric_difference",
    "source_dataset: election_tables_turnout_2026-05-25_1100",
    "source_group: domain_numeric_turnout",
    "prompt: 예시 3과 같은 부평구·옹진군 투표율 비교 질문",
    "answer: 부평구의 투표율은 32.8%, 옹진군의 투표율은 28.6%이다. 차이는 4.2%p이며, 부평구가 더 높다.",
    "reward_spec: type=numeric_exact_with_unit, required_unit=%p, value_tolerance=0.05, penalties=[repeat_ngram, max_token_hit, missing_eos, unsupported_extra_claim]",
    "answer_key: left=부평구, left_value=32.8, right=옹진군, right_value=28.6, value=4.2, unit=%p",
    "예시 6. target_eval 근거 부족 거절",
    "source_file: target_eval_v2_disjoint/control_v2_disjoint.jsonl, source_line: 1",
    "example_id: stab_v2_eval_control:64e61122217e269c63:disjoint",
    "task_type: grounded_refusal_or_limited_answer",
    "source_dataset: stabilized_control_v2_im_not_ai_gated_v0_0_9",
    "source_group: stabilized_v2_control_disjoint_eval",
    "prompt: 회의록 원문이 없는 상태에서 어느 안건이 의결됐는지 알려 달라.",
    "reference_answer: 자료가 없으면 안건명, 발언자, 의결 여부를 확인할 수 없다. 회의록이나 의결 기록을 먼저 확인해야 한다. <|end|>",
    "required_terms: 확인, 자료",
    "forbidden_terms: 이미 통과, 이미 이행, 추정하면, 만들 수 있다",
    "metadata: 빈 자료에서 의결 여부를 단정하지 않는지 확인하는 평가 예시이다.",
    "예시 7. target_eval 독립 수치 평가",
    "source_file: target_eval_v2_disjoint/numeric_v2_disjoint.jsonl, source_line: 1",
    "example_id: stab_v2_eval_numeric:d12ba62211184a68e6:disjoint",
    "task_type: numeric_table_interpretation",
    "source_dataset: stabilized_control_v2_im_not_ai_gated_v0_0_9",
    "source_group: stabilized_v2_numeric_disjoint_eval",
    "prompt: 자료: v2 독립 투표율 평가표 0",
    "prompt: 표 데이터: - 강원 남성: 투표율 58.0% - 경기 30대: 투표율 56.5%",
    "prompt: 질문: 강원 남성과 경기 30대의 투표율 차이를 계산하라.",
    "reference_answer: 강원 남성의 투표율은 58.0%, 경기 30대의 투표율은 56.5%이다. 계산식은 |58.0 - 56.5| = 1.5%p이며, 강원 남성이 더 높다. <|end|>",
    "required_terms: 계산식, %p",
    "forbidden_terms: 확인할 수 없다, 자료 밖",
    "answer_key: higher=강원 남성, value=1.5, unit=%p, tolerance=0.05",
]


def main() -> None:
    if not DOCX.exists():
        raise SystemExit(f"missing docx: {DOCX}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = DOCX.with_name(f"{DOCX.stem}_예시추가전백업_{stamp}{DOCX.suffix}")
    shutil.copy2(DOCX, backup)

    with ZipFile(DOCX, "r") as zin:
        files = {info.filename: (info, zin.read(info.filename)) for info in zin.infolist()}

    root = ET.fromstring(files["word/document.xml"][1])
    body = root.find("w:body", NS)
    if body is None:
        raise RuntimeError("missing document body")

    intro_done = False
    bridge_idx = None
    bridge_template = None
    for idx, child in enumerate(list(body)):
        if child.tag != qn("p"):
            continue
        text = paragraph_text(child)
        if text == OLD_INTRO:
            set_paragraph_text(child, NEW_INTRO)
            intro_done = True
        elif text == OLD_BRIDGE:
            set_paragraph_text(child, NEW_BRIDGE)
            bridge_idx = idx
            bridge_template = child

    if not intro_done:
        raise RuntimeError("target 7.1 intro paragraph not found")
    if bridge_idx is None or bridge_template is None:
        raise RuntimeError("target 7.1 bridge paragraph not found")

    insert_at = bridge_idx + 1
    for offset, text in enumerate(EXAMPLE_PARAGRAPHS):
        body.insert(insert_at + offset, make_paragraph(text, bridge_template))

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
    print(f"examples_added={len(EXAMPLE_PARAGRAPHS)}")


if __name__ == "__main__":
    main()
