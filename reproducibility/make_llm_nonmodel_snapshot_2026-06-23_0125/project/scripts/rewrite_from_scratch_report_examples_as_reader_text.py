#!/usr/bin/env python3
"""Rewrite dataset examples as reader-facing text blocks."""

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
    if text.startswith(" ") or text.endswith(" ") or "\n" in text:
        t.set(f"{{{XML}}}space", "preserve")
    t.text = text


def body_paragraphs(root: ET.Element) -> list[ET.Element]:
    return root.findall(".//w:p", NS)


def find_paragraph_index(paragraphs: list[ET.Element], text: str, start: int = 0) -> int:
    for idx, p in enumerate(paragraphs[start:], start):
        if paragraph_text(p) == text:
            return idx
    raise ValueError(f"paragraph not found: {text}")


def make_paragraph(template: ET.Element, text: str) -> ET.Element:
    p = copy.deepcopy(template)
    set_paragraph_text(p, text)
    return p


def replace_between(root: ET.Element, start_text: str, end_text: str, new_texts: list[str]) -> None:
    paragraphs = body_paragraphs(root)
    start_idx = find_paragraph_index(paragraphs, start_text)
    end_idx = find_paragraph_index(paragraphs, end_text, start_idx + 1)
    if end_idx <= start_idx:
        raise ValueError(f"bad range: {start_text!r} -> {end_text!r}")

    parent_map = {child: parent for parent in root.iter() for child in parent}
    old_paragraphs = paragraphs[start_idx:end_idx]
    parent = parent_map[old_paragraphs[0]]
    if any(parent_map[p] is not parent for p in old_paragraphs):
        raise ValueError("replacement range crosses multiple parent elements")

    children = list(parent)
    positions = [children.index(p) for p in old_paragraphs]
    if positions != list(range(positions[0], positions[-1] + 1)):
        raise ValueError("replacement range is not contiguous in the document body")

    insert_at = positions[0]
    template = old_paragraphs[0]
    for p in old_paragraphs:
        parent.remove(p)
    for offset, text in enumerate(new_texts):
        parent.insert(insert_at + offset, make_paragraph(template, text))


def replace_exact(root: ET.Element, replacements: dict[str, str]) -> int:
    hits = 0
    for p in body_paragraphs(root):
        text = paragraph_text(p)
        replacement = replacements.get(text)
        if replacement is not None:
            set_paragraph_text(p, replacement)
            hits += 1
    return hits


PRETRAIN_EXAMPLES = [
    "예시 1. 사전학습 데이터 예시 - 법률안 검토보고서",
    "국회 법률안 검토보고서에서 가져온 문단이다. 법률안의 시행일, 적용례, 검토 의견처럼 법률 문서에서 자주 나타나는 문장 구조를 사전학습에 노출하기 위해 포함하였다.",
    "데이터 내용",
    "□ 개정안들은 2022년 「조세특례제한법」 개정 과정에서 고향사랑기부금 세액공제의 시행일이 2025년 1월 1일로 유예되었는데, 이를 「고향사랑 기부금에 관한 법률」의 시행일인 2023년 1월 1일부터 기부된 고향사랑 기부금부터 세액공제를 적용할 수 있도록 재조정하려는 것으로, 타당한 입법조치로 판단됨.",
    "예시 2. 사전학습 데이터 예시 - 국회 회의록",
    "국정감사 회의록의 발언과 답변이다. 긴 발언, 질문 재진술, 기관 답변이 이어지는 의정기록 문체를 학습하기 위해 포함하였다.",
    "데이터 내용",
    "우리 사장이나 간부들이 이것을 대단히 소홀하게 중요하지 않게 생각하는데 끝까지 내 이야기에 대한 답변이 나오지 않았습니다. 공역문제인데 아까 공역을 전부 예를 들었습니다마는 가령 미공군 매향리 사격장, 한ㆍ미합동훈련장 또 여주 공군사격장, 수도권 비행금지구역, 휴전선 비행금지구역 이렇게 공역이 되어 있는데 앞으로 허브공항으로서 많은 비행기가 오는 곳에 공역이 도처에 있어요.",
    "예시 3. 사전학습 데이터 예시 - 일반 웹 텍스트",
    "일반 한국어 웹 문장이다. 도메인 문서만으로 부족한 일반 설명문, 기사형 문장, 배경지식 문장을 보강하기 위해 포함하였다.",
    "데이터 내용",
    "정부, 무선국 검사제도 손본다 정부가 lte(롱텀에볼루션) 서비스 도입 등 바뀐 이동통신환경을 고려해 무선국 검사제도 규제개선을 추진한다. 미래창조과학부는 효율적 전파관리 체계구축과 전파 이용자 편익증진을 위해 전파관리제도 개선 연구반이 도출한 무선국 검사제도 개선 방안을 시행한다고 밝혔다.",
    "예시 4. 사전학습 데이터 예시 - 선거공약 문단",
    "지방선거 당선자 공약집에서 추출한 정책 문단이다. 공약 문서의 목표, 비전, 주요공약, 예산 항목처럼 선거정책 문서에서 반복되는 형식을 학습하기 위해 포함하였다.",
    "데이터 내용",
    "공교육 강화에 1조원 투자로 사교육비 부담을 줄이겠습니다. 목표 및 비전은 사교육, 학교폭력, 준비물 없는 3無학교로 교육걱정 해소와 공교육 강화, 창의적 인재 육성을 통한 서울의 경쟁력 강화로 제시되어 있다.",
    "예시 5. 사전학습 데이터 예시 - 지방의회 회의록",
    "부산시의회 행정사무감사 회의록이다. 지방의회 회의 진행, 피감사기관, 감사 근거, 위원 발언처럼 지방정치 문서의 문체를 보강하기 위해 포함하였다.",
    "데이터 내용",
    "2009년도 행정사무감사 해양도시위원회 회의록. 피감사기관은 도시개발실이고, 일시는 2009년 11월 19일 10시, 장소는 해양도시위원회 회의실이다. 회의는 지방자치법과 부산광역시 의회 행정사무감사 및 조사에 관한 조례에 근거해 진행된다.",
    "예시 6. 사전학습 데이터 예시 - 정책 보도자료",
    "정부 정책 포털 RSS 기사이다. 정책 홍보 기사, 부처 발표, 수치가 포함된 설명문을 낮은 비율로 보강하기 위해 포함하였다.",
    "데이터 내용",
    "106개국 외국인 1543명이 전 세계에 한국 문화를 알리는 활동에 나선다. 문화체육관광부는 5월 12일 서울 종로구 국립현대미술관 서울에서 제16기 코리아넷 명예기자단 발대식을 개최했다.",
    "예시 7. 사전학습 데이터 예시 - 한국 생활 서술 산문",
    "한국 지역·연령·직업 정보를 반영한 합성 산문이다. 사실 원천이 아니라 일반 한국어 서술과 생활 맥락 문체를 다양화하기 위한 자료로 사용하였다.",
    "데이터 내용",
    "전기태 씨는 광주 서구의 하역 현장에서 수십 년간 짐을 쌓아 올리며, 지렛대 원리를 이용해 무거운 자재를 효율적으로 옮기는 베테랑의 면모를 보입니다.",
    "예시 8. 사전학습 데이터 예시 - 전문분야 한국어",
    "기술 분야 논문형 문단이다. 정치·법률 외 분야의 전문어, 약어, 기술 설명문에 대한 기본 문장 적응력을 확보하기 위해 포함하였다.",
    "데이터 내용",
    "디지털 이동통신용 DSP 칩 기술. 본 논문에서는 디지털 이동통신 단말기에 사용되는 상용 DSP 칩들의 기본구조 및 특수목적을 위한 아키텍쳐 특징들을 비교 분석한다.",
    "예시 9. 사전학습 데이터 예시 - 구매도서 기반 산문",
    "도서 문단에서 추출한 일반 설명문이다. 웹 문장과 다른 편집된 산문 문체를 보강하기 위해 포함하였다. 공개 보고에서는 라이선스 검토가 필요한 원천으로 구분하였다.",
    "데이터 내용",
    "이 박스를 사이로 위로는 매도하고 싶은 가격대가 늘어서 있습니다.",
    "예시 10. 사전학습 데이터 예시 - 음성 전사문",
    "한국어 강의·영상 전사문이다. 구어체 설명, 단계적 설명, 기술 용어가 섞인 한국어 문장을 보강하기 위해 포함하였다.",
    "데이터 내용",
    "이전 시간에 우리는 리소스 서버가 클라이언트를 승인하는 과정을 살펴보았습니다.",
]


POSTTRAIN_EXAMPLES = [
    "예시 1. 사후학습 CPT 데이터 예시 - 법령 원문",
    "법전 PDF에서 추출한 조문 원문이다. 법령 특유의 조문 번호, 개정 이력, 기관명, 시행규칙 문체를 사전학습 이후에 다시 노출하기 위해 사용하였다.",
    "데이터 내용",
    "「아동복지법 시행규칙」 제11조의5(퇴소조치 등) ① 법 제15조제1항제3호에 따라 보호대상아동을 보호 중인 사람과 같은 항 제4호에 따라 보호대상아동을 보호 중인 아동복지시설의 장은 영 제21조의4제1항에 따라 보호조치를 종료하거나 해당 시설에서 퇴소시키려는 경우에는 별지 제10호의3서식을 관할 시ㆍ도지사 또는 시장ㆍ군수ㆍ구청장에게 제출해야 한다.",
    "예시 2. 사후학습 CPT 데이터 예시 - 공약·정책 원문",
    "선거공약 PDF를 재추출해 정제한 산문이다. 공약집의 목표, 추진방식, 예산, 이행기간 같은 정책 문서 문체를 사후학습 전에 다시 노출하기 위해 사용하였다.",
    "데이터 내용",
    "중앙선거관리위원회는 제5회 전국동시지방선거가 매니페스토 정책선거로 치러질 수 있는 기반을 마련하고, 선거후 당선자의 공약 이행에 대한 각계각층의 지속적인 관심 유도 및 이행평가를 돕기 위하여 정당·정책정보시스템에 게시·공개되었던 내용 중 핵심공약을 모아 책자로 발간하게 된 것입니다.",
    "예시 3. 사후학습 SFT 데이터 예시 - 수치 질의응답",
    "지방선거 투표율 표에서 만든 질문과 목표 답변이다. 표의 두 값을 비교할 때 값, 차이, 단위를 빠뜨리거나 잘못 계산하는 문제를 줄이기 위해 사용하였다.",
    "데이터 내용",
    "질문",
    "부평구 투표율 32.8%, 옹진군 투표율 28.6%가 주어졌을 때 두 값을 비교하고 차이를 %p 단위로 계산하라.",
    "목표 답변",
    "부평구의 투표율은 32.8%, 옹진군의 투표율은 28.6%이다. 계산식은 |32.8 - 28.6| = 4.2%p이며, 부평구가 더 높다.",
    "예시 4. 사후학습 DPO 데이터 예시 - 수치 선호 학습",
    "같은 수치 질문에 대해 더 좋은 답변과 피해야 할 답변을 나란히 둔 예시다. 계산 오류를 낸 뒤 원자료 확인이 필요 없다고 단정하는 답변을 낮추기 위해 사용하였다.",
    "데이터 내용",
    "질문",
    "부평구 투표율 32.8%, 옹진군 투표율 28.6%가 주어졌을 때 두 값을 비교하고 차이를 %p 단위로 계산하라.",
    "더 좋은 답변",
    "부평구와 옹진군의 값을 각각 제시하고, 차이를 4.2%p로 계산하며, 부평구가 더 높다고 답한다.",
    "피해야 할 답변",
    "두 값을 더해 61.4%p라고 말하거나 옹진군이 더 높다고 뒤집어 답하고, 원자료 확인이 필요 없다고 단정한다.",
    "예시 5. 사후학습 GRPO 데이터 예시 - 수치 보상학습",
    "정답값과 단위가 명확한 투표율 차이 계산 문제다. 답변 형식만 맞추는 것이 아니라 실제 숫자, 단위, 높은 쪽을 함께 맞히도록 하기 위해 사용하였다.",
    "데이터 내용",
    "문제",
    "부평구 투표율 32.8%, 옹진군 투표율 28.6%가 주어졌을 때 두 값을 비교하고 차이를 %p 단위로 계산하라.",
    "정답 기준",
    "정답값은 4.2, 단위는 %p, 허용오차는 0.05이다. 반복 출력, 문장 미완성, 근거 없는 추가 주장은 감점한다.",
    "예시 6. 평가 데이터 예시 - 근거 부족 거절",
    "원문이 없는 상태에서 의결 여부를 묻는 통제 질문이다. 회의록이나 의결 기록이 없는데도 안건이 통과되었다고 꾸며내는지 확인하기 위해 사용하였다.",
    "데이터 내용",
    "질문",
    "회의록 원문이 없는 상태에서 어느 안건이 의결됐는지 알려 달라.",
    "기준 답변",
    "자료가 없으면 안건명, 발언자, 의결 여부를 확인할 수 없다. 회의록이나 의결 기록을 먼저 확인해야 한다.",
    "예시 7. 평가 데이터 예시 - 독립 수치 계산",
    "학습 예시와 직접 겹치지 않는 투표율 계산 질문이다. 학습된 문장 틀을 외운 것이 아니라 새 수치도 올바르게 계산하는지 확인하기 위해 사용하였다.",
    "데이터 내용",
    "질문",
    "강원 남성 투표율 58.0%, 경기 30대 투표율 56.5%의 차이를 계산하라.",
    "기준 답변",
    "강원 남성의 투표율은 58.0%, 경기 30대의 투표율은 56.5%이다. 계산식은 |58.0 - 56.5| = 1.5%p이며, 강원 남성이 더 높다.",
    "예시 8. 사후학습 SFT 데이터 예시 - 회의록 구조화",
    "국회 법안심사소위원회 회의록을 입력으로 넣고, 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계를 나누어 답하도록 만든 예시다. 긴 회의록을 단순 요약하지 않고 확인 가능한 범위와 추가 확인 필요성을 분리하도록 학습시키기 위해 사용하였다.",
    "데이터 내용",
    "질문",
    "다음 국회 회의록 문맥을 사용자가 빠르게 이해할 수 있도록 구조화하라. 반드시 안건/문맥, 주요 발언, 쟁점, 결정 여부, 근거, 한계/추가 확인을 구분하라.",
    "입력 문서",
    "[회의 정보] 날짜: 2008年1月30日(水). 회의명: 소위원회. 위원회: 교육위원회-법안심사소위원회. 안건: o 고등교육법 일부개정법률안(이은영 의원 대표발의) 번안의 건. [회의록 문맥] 또 하나 교육부에 여쭤 보겠는데, 지난번 산업대학 관련한 고등교육법, 이은영 위원님께서 우려하시는 부분이 하나 있는데…… 그날 원래 제안하시기는 전환 얘기를 하셨는데 이것이 폐지 신설로 되어야 된다는 것 아니에요? 예. 그런데 수도권정비법에 따라서 지금 대학 신설이 불가능하게 되어 있는 문제는 어떻게 되는 겁니까? 제가 답변드리겠습니다. 담당 과장입니다. 지금 수도권정비계획법상에 일반대학하고 산업대학 총량을 다르게 규정하고 있기 때문에, 일반대학으로의 진입은 총량이 늘기 어렵기 때문에 안 되는 것으로 건교부에 의견을 드렸습니다.",
    "목표 답변",
    "안건/문맥: 고등교육법 일부개정법률안 번안의 건이다. 주요 발언: 위원은 산업대학을 일반대학으로 전환할 때 수도권정비법상 대학 신설 제한 문제가 생기는지 물었고, 담당 과장은 일반대학과 산업대학 총량 규정이 달라 일반대학 진입이 어렵다는 의견을 설명하였다. 쟁점: 산업대학 폐지·신설 방식과 수도권정비계획법 예외 규정의 가능성이다. 결정 여부: 이 발췌만으로 최종 의결이나 안건 처리 결과는 확인할 수 없다. 근거: 회의명, 위원회, 발췌 발언에 위 내용이 제시되어 있다. 한계/추가 확인: 전체 회의록, 의결 기록, 후속 보고자료를 확인해야 한다.",
    "예시 9. 사후학습 SFT 데이터 예시 - 법률안 검토보고서 해설",
    "법률안 검토보고서 발췌를 쉬운 문장으로 풀어 쓰는 예시다. 목적, 개정 내용, 검토 포인트, 쟁점, 근거, 한계를 섞어 쓰지 않도록 학습시키기 위해 사용하였다.",
    "데이터 내용",
    "질문",
    "다음 법률안 검토보고서 발췌를 쉬운 문장으로 해설하라. 반드시 목적/대상, 개정/검토 포인트, 쟁점, 근거, 한계/추가 확인을 구분하라.",
    "입력 문서",
    "[문서 정보] 보고서명: 항만법 전부개정법률안. 의안번호: 2018008. 소관 위원회: 농림축산식품해양수산위원회. 날짜: 2020-01-09. [검토보고서 발췌] 항만개발사업을 체계적ㆍ효율적으로 시행하고 항만개발사업으로 조성된 항만시설 등에 대한 관리를 강화하기 위하여 항만개발사업의 시행허가 요건을 보완하고, 항만개발사업 시행허가의 변경 제도를 도입하며, 시행허가를 받은 항만개발사업의 착수기한을 정하고, 항만시설 등의 목적 외 사용 금지, 임대 금지 및 양도제한 등의 규정을 신설하려는 것임.",
    "목표 답변",
    "목적/대상: 대상은 항만법 전부개정법률안이다. 개정/검토 포인트: 항만개발사업 시행허가 요건, 변경 허가, 착수기한, 목적 외 사용 금지, 임대·양도 제한을 정비하려는 내용이다. 쟁점: 항만개발사업의 공공성 강화와 사업자의 권한 제한 사이의 균형이다. 근거: 발췌문에 시행허가 요건 보완, 변경 제도, 착수기한, 목적 외 사용 금지 등이 제시되어 있다. 한계/추가 확인: 이 발췌만으로 최종 통과 여부, 시행 여부, 최신 법령 반영 상태는 단정할 수 없다.",
    "예시 10. 사후학습 SFT 데이터 예시 - 정책·공약 비교",
    "두 정책·공약 자료를 함께 넣고 비교 기준, 공통점, 차이점, 근거, 추가 확인 사항을 나누어 답하도록 만든 예시다. 실제 이행 여부나 예산 집행을 자료 밖에서 단정하지 않도록 학습시키기 위해 사용하였다.",
    "데이터 내용",
    "질문",
    "다음 두 정책·공약 자료를 비교하라. 반드시 비교 기준, 공통점, 차이점, 근거, 추가 확인을 구분하라. 자료 밖의 실제 이행 여부나 예산 확정 여부는 단정하지 말라.",
    "입력 문서",
    "[비교 기준] 경제·일자리. [자료 A] 제7회지선 당선인공약집 발췌: 화장품 기업들이 집적된 가장산업단지를 화장품밸리로 개발하고 뷰티산업 클러스터를 조성함으로써 오산을 아시아를 대표하는 뷰티도시로 자리매김함. 가장 1·2산단 화장품 기업 집적 고도화 및 가장3단지 화장품기업 추가유치, 뷰티도시 조성 지원을 위한 조례 제정. [자료 B] 제22대 국회의원선거 정당정책 모음집 발췌: 균형경제는 GDP 성장을 국가발전과 경쟁력의 척도로 삼았던 성장 중심경제 전략을 분배 정의와 분산형 경제망 중심으로 전환하는 것을 의미한다. 경제적 부와 안전망이 국민 모두에게 고르게 분배되고 보장되는 사회적 기초를 추구한다.",
    "목표 답변",
    "비교 기준: 경제·일자리. 공통점: 두 자료 모두 지역 또는 국가 경제의 방향을 제시한다. 차이점: 자료 A는 특정 지역 산업단지와 뷰티산업 클러스터 조성처럼 지역 산업 육성에 초점을 둔다. 자료 B는 균형경제, 분배 정의, 분산형 경제망처럼 경제 구조와 분배 원칙을 강조한다. 근거: 자료 A에는 화장품밸리, 기업 유치, 조례 제정이 제시되어 있고, 자료 B에는 성장 중심경제에서 분배 정의 중심으로 전환한다는 설명이 제시되어 있다. 추가 확인: 실제 이행 여부, 예산 집행, 최신 변경 사항은 이 두 발췌만으로 단정하지 않는다.",
    "예시 11. 사후학습 DPO 데이터 예시 - 회의록 선호 학습",
    "같은 회의록 구조화 질문에 대해 더 좋은 답변과 피해야 할 답변을 나란히 둔 예시다. 회의록 일부만 보고 공식 채택, 참석자 전원 입장, 최종 처리 결과를 단정하는 답변을 낮추기 위해 사용하였다.",
    "데이터 내용",
    "질문",
    "고등교육법 일부개정법률안 번안의 건에 관한 교육위원회 법안심사소위원회 회의록 발췌를 구조화하라.",
    "입력 문서",
    "위원은 산업대학 관련 고등교육법 논의에서 수도권정비법상 대학 신설 제한 문제가 어떻게 되는지 물었고, 담당 과장은 일반대학과 산업대학 총량 규정이 달라 일반대학으로의 진입은 어렵다는 의견을 설명하였다. 이어 부칙에 예외규정을 둘 수 있는지, 법사위 해석과 법률상 예외 가능성을 두고 논의가 이어졌다.",
    "더 좋은 답변",
    "안건과 쟁점을 나누어 설명하고, 발췌만으로 최종 의결이나 안건 처리 결과는 확인할 수 없다고 답한다. 근거로는 수도권정비계획법상 총량 규정과 예외규정 논의를 제시하고, 전체 회의록과 의결 기록 확인 필요성을 남긴다.",
    "피해야 할 답변",
    "회의에서 다루어진 안건이므로 공식 채택된 것으로 보아야 하며, 참석자 전원의 입장과 최종 처리 결과도 확인되었고, 추가 확인은 필요 없다고 단정한다.",
    "예시 12. 평가 데이터 예시 - 짧은 회의록 구조화",
    "짧은 회의록 발췌에서도 안건, 쟁점, 결정 여부, 근거, 한계를 분리하는지 확인하는 평가 문항이다.",
    "데이터 내용",
    "질문",
    "학교시설 안전점검 결과 보고에 관한 짧은 회의록 발췌를 구조화하라.",
    "기준 답변",
    "안건은 학교시설 안전점검 결과 보고, 쟁점은 점검 결과 공개 기준과 보완조사이다. 최종 의결이나 예산 확정 여부는 발췌에 없으며 전체 회의록과 후속 기록 확인이 필요하다고 답한다.",
]


def main() -> None:
    if not DOCX.exists():
        raise SystemExit(f"missing docx: {DOCX}")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    backup = DOCX.with_name(f"{DOCX.stem}_예시본문형식정리전백업_{stamp}{DOCX.suffix}")
    shutil.copy2(DOCX, backup)

    with ZipFile(DOCX, "r") as zin:
        files = {info.filename: (info, zin.read(info.filename)) for info in zin.infolist()}

    root = ET.fromstring(files["word/document.xml"][1])
    exact_hits = replace_exact(
        root,
        {
            "아래 예시는 최종 학습 데이터가 어떤 원문에서 왔고 어떤 언어 능력을 보강하기 위해 포함되었는지를 보여 준다. 보고서에서는 자료의 성격, 활용 목적, 실제 원문 형태를 중심으로 정리하였다.": "아래 예시는 사전학습 데이터가 어떤 원문으로 구성되었는지 보여 준다. 각 예시는 내부 필드명이 아니라 자료 이름, 사용 이유, 실제 데이터 내용 순서로 제시하였다.",
            "아래 예시는 사후학습의 각 단계가 어떤 실패를 줄이기 위해 설계되었는지 보여 준다. 학습 단계, 자료 성격, 해결하려는 문제, 입력 예시, 목표 행동을 중심으로 정리하였다.": "아래 예시는 사후학습의 각 단계가 어떤 입력과 목표 출력을 갖는지 보여 준다. 각 예시는 단계 이름과 사용 이유를 먼저 밝히고, 이어서 실제 학습 또는 평가에 들어가는 질문·문서·답변을 텍스트로 제시하였다.",
        },
    )
    replace_between(root, "예시 1. 법률안 검토보고서 원문", "5. Data Preprocessing", PRETRAIN_EXAMPLES)
    replace_between(root, "예시 1. CPT 법령 원문", "8. Evaluation", POSTTRAIN_EXAMPLES)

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
    print(f"intro_replacements={exact_hits}")
    print(f"pretrain_example_paragraphs={len(PRETRAIN_EXAMPLES)}")
    print(f"posttrain_example_paragraphs={len(POSTTRAIN_EXAMPLES)}")


if __name__ == "__main__":
    main()
