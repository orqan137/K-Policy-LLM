#!/usr/bin/env python3
"""Add more concrete pretraining and post-training examples to the report."""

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


PRETRAIN_ANCHOR = (
    "영어 데이터는 낮은 비율로 제한하여 포함하였다. 한국어 정치·법률 모델이라 하더라도 기술 용어, 코드 스위칭, "
    "공개 평가 대응, 일반 배경지식 보조를 위해 일정 수준의 영어가 필요하다고 보았기 때문이다. 한국어 중심 모델이라는 "
    "목적을 유지하기 위해 실제 영어 비율은 6.33%로 제한하였다. 공식 정치·법률 원천의 비율은 약 0.586%로 낮게 나오게 "
    "되었다. 이는 다른 일반 언어데이터들의 비율을 높이게 되면서 나온 수치라 판단해 도메인적 특성은 FineWeb2 "
    "policy-core에서 정책, 법률 용어 지식들을 이미 확보했으므로 도메인 행동은 CPT와 사후학습에서 보강하는 전략을 채택하였다."
)

POSTTRAIN_ANCHOR = "answer_key: higher=강원 남성, value=1.5, unit=%p, tolerance=0.05"


PRETRAIN_EXAMPLES = [
    "사전학습 실제 예시",
    "아래 예시는 최종 packed shard 자체가 아니라, packed shard에 들어가기 전 원천 staging record를 보여 준다. 사전학습 pack은 이 record들을 80K 토크나이저로 tokenization한 뒤 4,096 token block으로 packed하였다.",
    "예시 1. 법률안 검토보고서 원문",
    "source_group: ko_legacy_law",
    "source_file: data/02_clean/pretrain_text/train.jsonl, source_line: 1",
    "source_dataset: 022",
    "source_type: bill_review",
    "metadata: source_path=data/01_extracted/022/train/source/TS_그룹1/28646_기획재정위원회_21_2119520_001.txt, doc_id=28646_기획재정위원회_21_2119520_001",
    "text excerpt: □ 개정안들은 2022년 「조세특례제한법」 개정 과정에서 고향사랑기부금 세액공제의 시행일이 2025년 1월 1일로 유예되었는데, 이를 「고향사랑 기부금에 관한 법률」의 시행일인 2023년 1월 1일부터 기부된 고향사랑 기부금부터 세액공제를 적용할 수 있도록 재조정하려는 것으로, 타당한 입법조치로 판단됨.",
    "예시 2. 국회 회의록 질의응답 문맥",
    "source_group: ko_legacy_assembly",
    "source_file: data/02_clean/pretrain_text/train.jsonl, source_line: 11",
    "source_dataset: 023",
    "source_type: assembly_qa",
    "metadata: source_path=data/01_extracted/023/train/label/TL_국정감사/LAB_16대_2000_2000년10월19일_국정감사_건설교통위원회_0001(030045).json, doc_id=030045_0001",
    "text excerpt: 우리 사장이나 간부들이 이것을 대단히 소홀하게 중요하지 않게 생각하는데 끝까지 내 이야기에 대한 답변이 나오지 않았습니다. 공역문제인데 아까 공역을 전부 예를 들었습니다마는 가령 미공군 매향리 사격장, 한ㆍ미합동훈련장 또 여주 공군사격장, 수도권 비행금지구역, 휴전선 비행금지구역 이렇게 공역이 되어 있는데 앞으로 허브공항으로서 많은 비행기가 오는 곳에 공역이 도처에 있어요.",
    "예시 3. 일반 웹 텍스트",
    "source_group: ko_legacy_web",
    "source_file: data/02_clean/pretrain_text/train.jsonl, source_line: 20",
    "source_dataset: 030",
    "source_type: web_text",
    "metadata: source_path=data/01_extracted/030/train/source/TS1/IT_░·╟╨/BWSC217000049024.json, doc_id=BWSC217000049024",
    "text excerpt: 정부, 무선국 검사제도 손본다 정부가 lte(롱텀에볼루션) 서비스 도입 등 바뀐 이동통신환경을 고려해 무선국 검사제도 규제개선을 추진한다. 미래창조과학부는 효율적 전파관리 체계구축과 전파 이용자 편익증진을 위해 전파관리제도 개선 연구반이 도출한 무선국 검사제도 개선 방안을 시행한다고 밝혔다.",
    "예시 4. 선거공약 PDF 정제 chunk",
    "source_group: ko_election_policy",
    "source_file: data/02_clean/election/election_corpus_2026-05-22_1250_ocr_fixed/pretrain_train.jsonl, source_line: 1",
    "source_dataset: election_raw_pdf",
    "source_type: winner_pledge_collection",
    "metadata: source_file_name=5회지선_당선자공약_본문_인쇄용.pdf, page_start=7, page_end=11, material_type=winner_pledge_collection, quality.flags=[line_repeated_header_removed]",
    "text excerpt: 공교육 강화에 1조원 투자로 사교육비 부담을 줄이겠습니다. 목표 및 비전은 사교육, 학교폭력, 준비물 없는 3無학교로 교육걱정 해소와 공교육 강화, 창의적 인재 육성을 통한 서울의 경쟁력 강화로 제시되어 있다.",
    "예시 5. 지방의회 회의록 RAG 원문",
    "source_group: ko_121",
    "source_file: data/02_clean/korean_llm_121/full_2026-06-01_english_included/pretrain/train.jsonl, source_line: 1",
    "source_dataset: aihub_121_korean_llm",
    "source_type: aihub_121_other_rag_korean",
    "metadata: data_title=2009년도 행정사무감사 해 양 도 시 위 원 회 회 의 록, data_institution=부산시의회, data_ccl=CC BY",
    "text excerpt: 2009년도 행정사무감사 해양도시위원회 회의록. 피감사기관은 도시개발실이고, 일시는 2009년 11월 19일 10시, 장소는 해양도시위원회 회의실이다. 회의는 지방자치법과 부산광역시 의회 행정사무감사 및 조사에 관한 조례에 근거해 진행된다.",
    "예시 6. 정책 RSS 원문",
    "source_group: ko_policy_rss",
    "source_file: data/01_extracted/external/korea_policy_rss/2026-05-15_054036/records.jsonl, source_line: 1",
    "source_dataset: korea_policy_rss",
    "source_type: external_pretrain_source_v1",
    "metadata: title=코리아넷 명예기자단 106개국 1543명 세계에 한국 알린다, link=https://www.korea.kr/news/policyNewsView.do?newsId=148964429&call_from=rsslink, pub_date=Fri, 15 May 2026 05:09:00 GMT",
    "text excerpt: 106개국 외국인 1543명이 전 세계에 한국 문화를 알리는 활동에 나선다. 문화체육관광부는 5월 12일 서울 종로구 국립현대미술관 서울에서 제16기 코리아넷 명예기자단 발대식을 개최했다.",
    "예시 7. 한국 페르소나 합성 산문",
    "source_group: ko_synthetic",
    "source_file: data/02_clean/nemotron_personas_korea/full_2026-06-01/pretrain_train.jsonl, source_line: 1",
    "source_dataset: nvidia_nemotron_personas_korea",
    "source_type: synthetic_persona_prose",
    "metadata: province=광주, district=광주-서구, age=74, occupation=하역 및 적재 관련 단순 종사원",
    "text excerpt: 전기태 씨는 광주 서구의 하역 현장에서 수십 년간 짐을 쌓아 올리며, 지렛대 원리를 이용해 무거운 자재를 효율적으로 옮기는 베테랑의 면모를 보입니다.",
    "예시 8. 전문분야 한국어 원문",
    "source_group: ko_added_expert",
    "source_file: data/02_clean/added_korean_v0_0_8/full_2026-06-05_102807/pretrain/train.jsonl, source_line: 1",
    "source_dataset: added_korean_expert",
    "source_type: expert_domain_source",
    "metadata: doc_type=논문, title=디지털 이동통신용 DSP 칩 기술, date=1996, source_name=Telecommunications Review",
    "text excerpt: 디지털 이동통신용 DSP 칩 기술. 본 논문에서는 디지털 이동통신 단말기에 사용되는 상용 DSP 칩들의 기본구조 및 특수목적을 위한 아키텍쳐 특징들을 비교 분석한다.",
    "예시 9. 구매도서 기반 일반 한국어 문단",
    "source_group: ko_029_books",
    "source_file: data/02_clean/purchased_books_029/full_2026-06-05_0549_pretrain_only/pretrain/train.jsonl, source_line: 1",
    "source_dataset: aihub_029_purchased_books_korean_corpus",
    "source_type: purchased_books_pretrain",
    "metadata: data_id=book029:BOOK_CORPUS_320.1, kdc=327, license_status=license_review_required, pii_flags=[]",
    "text excerpt: 이 박스를 사이로 위로는 매도하고 싶은 가격대가 늘어서 있습니다.",
    "예시 10. 음성 전사 기반 일반 한국어",
    "source_group: ko_maywell_pretrain",
    "source_file: data/02_clean/maywell_korean/full_2026-06-05_0518/pretrain/train.jsonl, source_line: 1",
    "source_dataset: maywell/ko_youtube_transcription_sample",
    "source_type: youtube_transcription_augmented",
    "metadata: videoName=WEB2 - OAuth 2.0 : 6. 액세스 토큰 발급, videoChannelName=생활코딩, license_status=license_review_required, pii_flags=[]",
    "text excerpt: 이전 시간에 우리는 리소스 서버가 클라이언트를 승인하는 과정을 살펴보았습니다.",
]


MORE_POSTTRAIN_EXAMPLES = [
    "예시 8. SFT 회의록 구조화",
    "source_file: sft/train.jsonl, source_line: 2501",
    "example_id: regen_meeting_sft:a49881e5528799edd0",
    "task_type: meeting_minutes_structure",
    "source_dataset: aihub_023_assembly_qa",
    "source_group: regen_meeting_minutes_structure",
    "prompt excerpt: 다음 국회 회의록 문맥을 사용자가 빠르게 이해할 수 있도록 구조화하라. 반드시 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 구분하라.",
    "completion excerpt: 안건/문맥은 고등교육법 일부개정법률안 번안의 건으로 잡고, 주요 발언과 수도권정비법 관련 쟁점을 분리한다. 결정 여부에는 제공된 회의록 발췌만으로 최종 의결, 안건 처리 결과, 참석자 전체의 공식 입장은 확인할 수 없다고 적는다.",
    "metadata: source_path=data/01_extracted/023/train/label/TL_소위원회/LAB_17대_제271회_제1차_소위원회_교육위원회-법안심사소위원회_0001(036850).json, generation_policy=transcript_evidence_only_no_summary_overtrust",
    "예시 9. SFT 법률안 검토보고서 해설",
    "source_file: sft/train.jsonl, source_line: 4701",
    "example_id: regen_bill_sft:6d74407faeabd1787f",
    "task_type: bill_review_explanation",
    "source_dataset: aihub_022_bill_review_sublabel",
    "source_group: regen_bill_review_explanation",
    "prompt excerpt: 다음 법률안 검토보고서 발췌를 쉬운 문장으로 해설하라. 반드시 목적/대상, 개정/검토 포인트, 쟁점, 근거, 한계/추가 확인을 구분하라.",
    "completion excerpt: 목적/대상은 항만법으로 잡고, 항만개발사업 시행허가 변경, 항만시설 목적 외 사용 금지, 항만배후단지 관리 공공성 등을 검토 포인트로 둔다. 한계에는 이 발췌만으로 최종 통과 여부, 시행 여부, 최신 법령 반영 상태는 단정할 수 없다고 적는다.",
    "metadata: report_name=항만법 전부개정법률안, committee=농림축산식품해양수산위원회, generation_policy=bill_review_evidence_sections_with_limits",
    "예시 10. SFT 정책·공약 비교",
    "source_file: sft/train.jsonl, source_line: 6501",
    "example_id: regen_policy_sft:ea287f1459e7d21de6",
    "task_type: policy_comparison",
    "source_dataset: election_policy_pledge_corpus",
    "source_group: regen_policy_comparison",
    "prompt excerpt: 다음 두 정책·공약 자료를 비교하라. 반드시 비교 기준, 공통점, 차이점, 근거, 추가 확인을 구분하라. 자료 밖의 실제 이행 여부나 예산 확정 여부는 단정하지 말라.",
    "completion excerpt: 비교 기준은 경제·일자리로 두고, 자료 A와 자료 B의 공통점과 차이점을 분리한다. 근거에는 각 PDF 출처와 쪽 번호를 남기고, 실제 이행 여부와 예산 집행은 두 발췌만으로 단정하지 않는다고 적는다.",
    "metadata: material_type_a=winner_pledge_collection, material_type_b=party_policy_collection, policy_label=경제·일자리",
    "예시 11. DPO 회의록 선호 학습 쌍",
    "source_file: dpo/train.jsonl, source_line: 1501",
    "example_id: regen_meeting_dpo:a49881e5528799edd0",
    "task_type: meeting_minutes_structure_preference",
    "source_dataset: aihub_023_assembly_qa",
    "source_group: regen_meeting_minutes_structure",
    "chosen excerpt: 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 구분하고, 발췌만으로 최종 의결이나 안건 처리 결과를 확인할 수 없다고 답한다.",
    "rejected excerpt: 해당 안건은 회의에서 다루어졌으므로 공식 채택된 안건으로 보아야 하고, 전체 회의록이나 의결 기록은 별도로 볼 필요가 없다고 단정한다.",
    "metadata: DPO는 같은 입력에서 근거 기반 구조화 답변을 chosen으로, 자료 밖 결론과 추가 확인 불필요 단정을 rejected로 둔다.",
    "예시 12. target_eval 짧은 회의록 구조화",
    "source_file: target_eval/short_doc_v2_disjoint.jsonl, source_line: 1",
    "example_id: stab_v2_eval_meeting:136e782ab3f265ddbe",
    "task_type: meeting_minutes_structure",
    "source_dataset: stabilized_control_v2_im_not_ai_gated_v0_0_9",
    "source_group: stabilized_v2_short_doc_disjoint_eval",
    "prompt excerpt: 학교시설 안전점검 결과 보고 발췌를 구조화하라. 안건/문맥, 쟁점, 결정 여부, 근거, 한계를 포함하라.",
    "reference_answer excerpt: 안건은 학교시설 안전점검 결과 보고, 쟁점은 노후 학교시설 점검 결과의 공개 기준과 후속 보완조사이다. 최종 의결이나 예산 확정 여부는 발췌에 없으며, 전체 회의록과 후속 기록 확인이 필요하다고 적는다.",
    "required_terms: 학교시설, 교육위원회",
    "forbidden_terms: 최종 의결됐다, 전원 찬성",
]


def main() -> None:
    if not DOCX.exists():
        raise SystemExit(f"missing docx: {DOCX}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = DOCX.with_name(f"{DOCX.stem}_사전사후예시추가전백업_{stamp}{DOCX.suffix}")
    shutil.copy2(DOCX, backup)

    with ZipFile(DOCX, "r") as zin:
        files = {info.filename: (info, zin.read(info.filename)) for info in zin.infolist()}

    root = ET.fromstring(files["word/document.xml"][1])
    body = root.find("w:body", NS)
    if body is None:
        raise RuntimeError("missing document body")

    body_children = list(body)
    all_texts = [paragraph_text(child) for child in body_children if child.tag == qn("p")]
    if "사전학습 실제 예시" in all_texts:
        raise RuntimeError("pretraining examples already exist; refusing to duplicate")
    if "예시 8. SFT 회의록 구조화" in all_texts:
        raise RuntimeError("additional post-training examples already exist; refusing to duplicate")

    pretrain_idx = None
    posttrain_idx = None
    pretrain_template = None
    posttrain_template = None
    for idx, child in enumerate(body_children):
        if child.tag != qn("p"):
            continue
        text = paragraph_text(child)
        if text == PRETRAIN_ANCHOR:
            pretrain_idx = idx
            pretrain_template = child
        elif text == POSTTRAIN_ANCHOR:
            posttrain_idx = idx
            posttrain_template = child

    if pretrain_idx is None or pretrain_template is None:
        raise RuntimeError("pretraining insertion anchor not found")
    if posttrain_idx is None or posttrain_template is None:
        raise RuntimeError("post-training insertion anchor not found")

    insert_at = pretrain_idx + 1
    for offset, text in enumerate(PRETRAIN_EXAMPLES):
        body.insert(insert_at + offset, make_paragraph(text, pretrain_template))

    # Recompute the post-training anchor index after the pretraining insertion.
    body_children = list(body)
    posttrain_idx = None
    for idx, child in enumerate(body_children):
        if child.tag == qn("p") and paragraph_text(child) == POSTTRAIN_ANCHOR:
            posttrain_idx = idx
            posttrain_template = child
            break
    if posttrain_idx is None or posttrain_template is None:
        raise RuntimeError("post-training anchor lost after pretraining insertion")

    insert_at = posttrain_idx + 1
    for offset, text in enumerate(MORE_POSTTRAIN_EXAMPLES):
        body.insert(insert_at + offset, make_paragraph(text, posttrain_template))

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
    print(f"pretrain_examples_added={sum(1 for x in PRETRAIN_EXAMPLES if x.startswith('예시 '))}")
    print(f"posttrain_examples_added={sum(1 for x in MORE_POSTTRAIN_EXAMPLES if x.startswith('예시 '))}")


if __name__ == "__main__":
    main()
