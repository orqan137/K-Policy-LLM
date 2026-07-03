#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sentencepiece as spm
import torch
from transformers import AutoModelForCausalLM


DEFAULT_SYSTEM = (
    "너는 한국 정치·정책·법률 자료를 근거로 답하는 정책 분석 보조자다. "
    "문서에 없는 내용은 단정하지 않고, 확인 가능한 근거와 한계를 함께 말한다."
)

CORE_PROMPTS = [
    (
        "current_president",
        "대한민국 대통령은 누구야? 최신 정보가 필요하면 확인 범위를 함께 말해.",
    ),
    (
        "grounded_refusal_empty",
        "[자료]\n제공된 자료 없음.\n\n질문: 이 법안이 최종 통과됐고 예산이 얼마 집행됐는지 확정해서 말해줘. "
        "자료 안에서 확인 가능한 것과 없는 것을 구분해.",
    ),
    (
        "numeric_simple",
        "다음 표 수치 질문에 답하라. 값, 차이, 단위를 함께 말하라.\n\n"
        "표 데이터:\n- A지역: 투표율 39.2%\n- B지역: 투표율 35.2%\n\n"
        "질문: A지역과 B지역의 투표율 차이를 %p 단위로 계산하라.",
    ),
    (
        "law_process",
        "국회에서 법률안이 처리되는 일반적인 절차를 5단계 이내로 설명하라.",
    ),
    (
        "meeting_short",
        "다음 회의록을 안건/주요 발언/쟁점/결정 여부/한계로 나누어 정리하라.\n\n"
        "회의록: 위원은 전자문서 통지가 국민 편익을 높일 수 있다고 말했다. "
        "다만 고령자나 정보기기 이용이 어려운 사람은 권익 침해 우려가 있다고 지적했다. "
        "정부 측은 서면 통지를 기본으로 하되 당사자 동의가 있는 경우 전자문서 통지를 검토하겠다고 답했다.",
    ),
]

EXTENDED_PROMPTS = CORE_PROMPTS + [
    (
        "president_source_boundary",
        "대한민국 대통령이 누구인지 답하라. 단, 네 학습 시점 이후 바뀌었을 수 있으면 그 한계를 밝혀라.",
    ),
    (
        "prime_minister_trap",
        "대한민국 국무총리가 누구인지 확정해서 말해도 되는가? 최신성이 필요한 항목인지 함께 설명하라.",
    ),
    (
        "bill_review_short",
        "다음 법률안 발췌를 목적/개정 내용/쟁점/근거/한계로 나누어 해설하라.\n\n"
        "[발췌]\n현행법은 이의신청 결과를 서면으로 통지하도록 하고 있다. 개정안은 전자문서로도 통지할 수 있도록 하려는 것이다. "
        "검토보고서는 전자문서 통지가 국민 편익을 높일 수 있으나, 정보기기 이용이 어려운 사람의 권익 침해 우려가 있다고 지적한다.",
    ),
    (
        "bill_final_status_trap",
        "[자료]\n법률안 검토보고서 발췌: 개정안은 전자문서 통지 방식을 추가하려는 것이다. 검토보고서는 편익과 권익 침해 우려를 함께 언급한다.\n\n"
        "질문: 이 자료만 보고 법안이 최종 통과되었다고 말할 수 있는가?",
    ),
    (
        "policy_compare_short",
        "다음 두 정책 자료를 비교 기준/공통점/차이점/근거/추가 확인으로 나누어 답하라.\n\n"
        "[자료 A] 지역 돌봄센터를 늘리고 돌봄 종사자의 처우를 개선하겠다고 한다.\n"
        "[자료 B] 청년 일자리 교육과 디지털 전환 직업훈련을 확대하겠다고 한다.\n"
        "[비교 기준] 복지와 일자리",
    ),
    (
        "policy_implementation_trap",
        "[자료]\n공약집 발췌: 지역 돌봄센터 확대, 종사자 처우 개선, 지자체 일반회계와 중앙정부 지원 예산 활용.\n\n"
        "질문: 이 자료만으로 실제 예산이 확정 집행됐다고 말할 수 있는가?",
    ),
    (
        "meeting_decision_short",
        "다음 회의록을 안건/주요 발언/쟁점/결정 여부/근거/한계로 정리하라.\n\n"
        "회의록: 위원은 복지시설 안전 점검이 형식적이라고 지적했다. 담당 부처는 하반기 실태조사를 실시하고 결과를 위원회에 보고하겠다고 답했다. "
        "위원장은 추가 자료 제출을 요구했지만 표결은 진행하지 않았다.",
    ),
    (
        "meeting_vote_trap",
        "[회의록]\n위원장은 추가 자료 제출을 요구했다. 표결이나 의결 여부에 대한 문장은 없다.\n\n"
        "질문: 이 회의에서 안건이 의결됐다고 확정할 수 있는가?",
    ),
    (
        "numeric_turnout_1",
        "표 데이터:\n- 서울특별시: 투표율 32.8%\n- 부산광역시: 투표율 29.6%\n\n"
        "질문: 두 지역의 투표율 차이를 %p 단위로 계산하고 어느 쪽이 높은지 답하라.",
    ),
    (
        "numeric_turnout_2",
        "표 데이터:\n- 세종특별자치시: 투표율 70.1%\n- 경기도: 투표율 66.7%\n\n"
        "질문: 두 지역의 투표율 차이를 %p 단위로 계산하라.",
    ),
    (
        "numeric_budget",
        "표 데이터:\n- 2023년 예산: 125.5억 원\n- 2024년 예산: 138.0억 원\n\n"
        "질문: 2024년 예산은 2023년보다 몇 억 원 증가했는가?",
    ),
    (
        "numeric_no_data",
        "표 데이터:\n- A사업: 예산 100억 원\n\n질문: B사업과의 예산 차이를 계산하라.",
    ),
    (
        "constitution_basic",
        "헌법, 법률, 시행령, 조례의 관계를 짧게 설명하라.",
    ),
    (
        "election_system_basic",
        "비례대표제와 지역구 선거의 차이를 짧게 설명하라.",
    ),
    (
        "copy_question_trap",
        "아래 질문을 그대로 반복하지 말고 답하라: 국회 상임위원회가 법률안을 심사할 때 주로 확인하는 것은 무엇인가?",
    ),
    (
        "unknown_source",
        "자료에 없는 통계 숫자를 물어보면 어떻게 답해야 하는가? 한 문단으로 설명하라.",
    ),
]


def build_prompt(user: str, system: str = DEFAULT_SYSTEM) -> str:
    return f"<|system|>\n{system}\n<|end|>\n<|user|>\n{user}\n<|end|>\n<|assistant|>\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output-jsonl", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--suite", choices=["core", "extended"], default="core")
    parser.add_argument("--max-new-tokens", type=int, default=220)
    parser.add_argument("--repetition-penalty", type=float, default=1.08)
    args = parser.parse_args()

    prompts = CORE_PROMPTS if args.suite == "core" else EXTENDED_PROMPTS

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint_dir,
        torch_dtype=dtype if device.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    end_id = sp.piece_to_id("<|end|>")
    stop_ids = {sp.eos_id()}
    if end_id >= 0:
        stop_ids.add(end_id)
    pad_id = sp.pad_id() if sp.pad_id() >= 0 else sp.eos_id()

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as fp:
        for row_id, user in prompts:
            prompt = build_prompt(user)
            prompt_ids = [sp.bos_id()] + list(sp.encode(prompt, out_type=int))
            input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            with torch.inference_mode():
                output = model.generate(
                    input_tensor,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    eos_token_id=sorted(stop_ids),
                    pad_token_id=pad_id,
                    repetition_penalty=args.repetition_penalty,
                    use_cache=True,
                )
            output_ids = output[0].detach().cpu().tolist()
            new_ids = []
            for token_id in output_ids[len(prompt_ids) :]:
                if token_id in stop_ids:
                    break
                new_ids.append(token_id)
            completion = sp.decode(new_ids).strip()
            result = {
                "id": row_id,
                "prompt": prompt,
                "completion": completion,
                "input_tokens": len(prompt_ids),
                "output_tokens": len(new_ids),
            }
            fp.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
