#!/usr/bin/env python3
"""Package v0.0.9 post-training v2 data/runtime for rsync transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


PROJECT = Path("/DATA/castle/projects/make_llm")
DEFAULT_PACK = PROJECT / "data/05_datasets/posttrain/v009_stabilized_posttrain_v2_2026-06-15_094110"
DEFAULT_BUNDLE = Path("/DATA/castle/data/kpll_v009_pt_v2")
DEFAULT_CPT_DATASET = PROJECT / "data/05_datasets/cpt/v0_0_9_targeted_clean_cpt_80k_2026-06-15_0134/combined_2048_shuffle"

RUNTIME_SCRIPTS = [
    "build_v0_0_9_stabilized_control_pack_v2.py",
    "validate_v0_0_9_posttrain_tokenizer_smoke.py",
    "run_v0_0_9_targeted_posttrain_cpt_sft_dpo_grpo.sh",
    "run_v009_audited_posttrain_from_sft.sh",
    "watch_v009_audited_target_eval_async.sh",
    "train_tiny_pretrain.py",
    "train_tiny_reasoning_sft.py",
    "train_reasoning_dpo.py",
    "train_grpo_numeric_trl.py",
    "evaluate_target_posttrain_tasks.py",
    "run_manual_generation_probe.py",
    "build_v0_0_9_failure_diagnostic_eval.py",
    "score_v0_0_9_failure_diagnostic_eval.py",
    "prepare_public_benchmarks.py",
    "prepare_common_llm_benchmarks.py",
    "evaluate_public_benchmarks.py",
    "evaluate_public_benchmarks_and_update_best.py",
    "evaluate_generation_benchmarks.py",
    "generate_public_eval_samples.py",
    "normalize_public_benchmarks.py",
    "run_v0_0_9_posttrain_with_public_evals.sh",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def write_text(path: Path, text: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(0o755)


def build_checksums(bundle: Path) -> None:
    rows: list[str] = []
    for path in sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != "checksums.sha256"):
        rel = path.relative_to(bundle)
        rows.append(f"{sha256_file(path)}  {rel}\n")
    (bundle / "checksums.sha256").write_text("".join(rows), encoding="utf-8")


def make_readme(bundle: Path, pack: Path, cpt_dataset: Path, manifest: dict) -> str:
    return f"""# K-Policy LLM v0.0.9 Post-Training v2 Bundle

Created: {manifest["created_at_utc"]}

This bundle is for transferring the audited post-training pack and the minimum
runtime files needed by another agent/server. It intentionally does not include
model checkpoints or tokenizer files.

## Contents

- `posttrain_pack/`: audited v0.0.9 post-training data pack.
- `cpt_dataset/combined_2048_shuffle/`: packed v0.0.9 CPT data for running CPT from a pre-CPT base checkpoint.
- `runtime/scripts/`: SFT, DPO, GRPO, eval, validator, and launcher scripts.
- `runtime/configs/`: model and CPT train configs needed by launchers.
- `runtime/code/`: local `make_llm` Python package directory.
- `runtime/workspace_scripts/memory_guard.sh`: RAM guard wrapper.
- `manifest.json`: source paths, counts, and validation status.
- `checksums.sha256`: transfer integrity checksums.

## Source

- source pack: `{pack}`
- source CPT dataset: `{cpt_dataset}`
- transfer bundle: `{bundle}`
- pack audit: `posttrain_pack/v2_quality_audit.json`
- tokenizer smoke report: `posttrain_pack/tokenizer_smoke_report.json`

## Integrity Check On Remote

Run from the bundle root:

```bash
cd /DATA/castle/data/kpll_v009_pt_v2 && sha256sum -c checksums.sha256
```

## Install Runtime Into Project On Remote

If `/DATA/castle/projects/make_llm` already exists, run:

```bash
bash /DATA/castle/data/kpll_v009_pt_v2/runtime/install_runtime_into_project.sh
```

The script copies only runtime scripts/config/code from the bundle into the
project tree. It does not touch checkpoints or tokenizer files.

## Run From An Already-CPT Checkpoint On Remote

Use this path when the remote checkpoint already completed the v0.0.9 CPT stage.

Replace only the checkpoint and tokenizer paths with the newer files that
already exist on that server:

```bash
cd /DATA/castle/projects/make_llm && RUN_STAMP=v009_remote_v2_$(date -u +%Y-%m-%d_%H%M) POSTTRAIN_PACK=/DATA/castle/data/kpll_v009_pt_v2/posttrain_pack CPT_CHECKPOINT=/DATA/castle/data/YOUR_NEWER_CHECKPOINT_DIR TOKENIZER=/DATA/castle/data/YOUR_TOKENIZER.model MODEL_CONFIG=/DATA/castle/data/kpll_v009_pt_v2/runtime/configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml TARGET_EVAL_DIR=/DATA/castle/data/kpll_v009_pt_v2/posttrain_pack/target_eval_v2_disjoint CUDA_VISIBLE_DEVICES=0 RUN_TARGET_EVAL=0 SFT_PREFIX=v0_0_9_remote_v2_cpt_sft DPO_PREFIX=v0_0_9_remote_v2_cpt_sft_dpo GRPO_PREFIX=v0_0_9_remote_v2_cpt_sft_dpo_grpo_numeric ./scripts/run_v009_audited_posttrain_from_sft.sh
```

## Run CPT -> SFT -> DPO -> GRPO On Remote

Use this path when the remote checkpoint is a v0.0.9 pre-CPT base checkpoint.

```bash
cd /DATA/castle/projects/make_llm && RUN_STAMP=v009_remote_v2_full_$(date -u +%Y-%m-%d_%H%M) BASE_CHECKPOINT=/DATA/castle/data/YOUR_PRE_CPT_BASE_CHECKPOINT_DIR TOKENIZER=/DATA/castle/data/YOUR_TOKENIZER.model MODEL_CONFIG=/DATA/castle/data/kpll_v009_pt_v2/runtime/configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml CPT_CONFIG=/DATA/castle/data/kpll_v009_pt_v2/runtime/configs/03_train/pretrain_1p2b_v0_0_9_targeted_clean_cpt.yaml CPT_DATASET=/DATA/castle/data/kpll_v009_pt_v2/cpt_dataset/combined_2048_shuffle POSTTRAIN_PACK=/DATA/castle/data/kpll_v009_pt_v2/posttrain_pack TARGET_EVAL_DIR=/DATA/castle/data/kpll_v009_pt_v2/posttrain_pack/target_eval_v2_disjoint CUDA_VISIBLE_DEVICES=0 RUN_TARGET_EVAL=0 CPT_PREFIX=pretrain_1p2b_v0_0_9_remote_v2_targeted_clean_cpt SFT_PREFIX=v0_0_9_remote_v2_cpt_sft DPO_PREFIX=v0_0_9_remote_v2_cpt_sft_dpo GRPO_PREFIX=v0_0_9_remote_v2_cpt_sft_dpo_grpo_numeric ./scripts/run_v0_0_9_targeted_posttrain_cpt_sft_dpo_grpo.sh
```

## Validate Pack With Remote Tokenizer

```bash
cd /DATA/castle/projects/make_llm && /DATA/castle/envs/make_llm/.venv/bin/python scripts/validate_v0_0_9_posttrain_tokenizer_smoke.py --pack-dir /DATA/castle/data/kpll_v009_pt_v2/posttrain_pack --tokenizer /DATA/castle/data/YOUR_TOKENIZER.model --seq-len 4096 --write-report
```
"""


def make_install_script() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail

BUNDLE="/DATA/castle/data/kpll_v009_pt_v2"
PROJECT="/DATA/castle/projects/make_llm"

mkdir -p "${PROJECT}/scripts" "${PROJECT}/configs" "${PROJECT}/code" "${PROJECT}/results/run_logs" "${PROJECT}/results/run_manifests" "${PROJECT}/results/02_training_runs" "${PROJECT}/results/03_evals"
rsync -a "${BUNDLE}/runtime/scripts/" "${PROJECT}/scripts/"
rsync -a "${BUNDLE}/runtime/configs/" "${PROJECT}/configs/"
rsync -a "${BUNDLE}/runtime/code/" "${PROJECT}/code/"
mkdir -p /DATA/castle/projects/workspace/scripts
rsync -a "${BUNDLE}/runtime/workspace_scripts/memory_guard.sh" /DATA/castle/projects/workspace/scripts/memory_guard.sh
chmod +x "${PROJECT}"/scripts/*.sh "${PROJECT}"/scripts/*.py /DATA/castle/projects/workspace/scripts/memory_guard.sh
echo "installed runtime into ${PROJECT}"
"""


def make_verify_script() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail

cd /DATA/castle/data/kpll_v009_pt_v2
sha256sum -c checksums.sha256
python3 - <<'PY'
import json
from pathlib import Path
audit = json.loads(Path("posttrain_pack/v2_quality_audit.json").read_text(encoding="utf-8"))
if not audit.get("pass"):
    raise SystemExit(f"v2 audit failed: {audit.get('failure_reasons')}")
manifest = json.loads(Path("manifest.json").read_text(encoding="utf-8"))
print(json.dumps({
    "bundle_id": manifest["bundle_id"],
    "pack_id": manifest["pack_id"],
    "audit_pass": audit["pass"],
    "posttrain_pack": "/DATA/castle/data/kpll_v009_pt_v2/posttrain_pack",
}, ensure_ascii=False, indent=2))
PY
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--cpt-dataset", type=Path, default=DEFAULT_CPT_DATASET)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pack = args.pack.resolve()
    cpt_dataset = args.cpt_dataset.resolve()
    bundle = args.bundle.resolve()
    if not pack.exists():
        raise SystemExit(f"pack not found: {pack}")
    for required in (cpt_dataset / "input_ids.pt", cpt_dataset / "manifest.json"):
        if not required.exists():
            raise SystemExit(f"missing CPT dataset file: {required}")
    if bundle.exists():
        if not args.force:
            raise SystemExit(f"bundle exists: {bundle}; pass --force to replace")
        shutil.rmtree(bundle)

    bundle.mkdir(parents=True)
    shutil.copytree(pack, bundle / "posttrain_pack")
    shutil.copytree(cpt_dataset, bundle / "cpt_dataset/combined_2048_shuffle")

    scripts_dst = bundle / "runtime/scripts"
    for script_name in RUNTIME_SCRIPTS:
        src = PROJECT / "scripts" / script_name
        if not src.exists():
            raise SystemExit(f"missing runtime script: {src}")
        copy_file(src, scripts_dst / script_name)

    copy_file(
        PROJECT / "configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml",
        bundle / "runtime/configs/02_model/make_llm_1.2b_v0_0_9_80k.yaml",
    )
    copy_file(
        PROJECT / "configs/03_train/pretrain_1p2b_v0_0_9_targeted_clean_cpt.yaml",
        bundle / "runtime/configs/03_train/pretrain_1p2b_v0_0_9_targeted_clean_cpt.yaml",
    )
    shutil.copytree(PROJECT / "code", bundle / "runtime/code")
    copy_file(PROJECT.parent / "workspace/scripts/memory_guard.sh", bundle / "runtime/workspace_scripts/memory_guard.sh")

    audit = json.loads((pack / "v2_quality_audit.json").read_text(encoding="utf-8"))
    smoke = json.loads((pack / "tokenizer_smoke_report.json").read_text(encoding="utf-8"))
    counts = {}
    for path in sorted((bundle / "posttrain_pack").rglob("*.jsonl")):
        rel = str(path.relative_to(bundle / "posttrain_pack"))
        with path.open("rb") as fp:
            counts[rel] = sum(1 for _ in fp)

    manifest = {
        "bundle_id": "kpll_v009_pt_v2",
        "created_at_utc": utc_now(),
        "source_project": str(PROJECT),
        "source_pack": str(pack),
        "source_cpt_dataset": str(cpt_dataset),
        "bundle_path": str(bundle),
        "pack_id": pack.name,
        "cpt_dataset_included": True,
        "cpt_dataset_bundle_path": "/DATA/castle/data/kpll_v009_pt_v2/cpt_dataset/combined_2048_shuffle",
        "checkpoint_included": False,
        "tokenizer_included": False,
        "remote_expected_bundle_path": "/DATA/castle/data/kpll_v009_pt_v2",
        "remote_expected_project_path": "/DATA/castle/projects/make_llm",
        "audit_pass": audit.get("pass"),
        "audit_failure_reasons": audit.get("failure_reasons", []),
        "tokenizer_smoke_status": smoke.get("status"),
        "tokenizer_smoke_blocking_errors": smoke.get("blocking_errors", []),
        "jsonl_counts": counts,
        "runtime_scripts": RUNTIME_SCRIPTS,
    }
    write_text(bundle / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    write_text(bundle / "README.md", make_readme(bundle, pack, cpt_dataset, manifest))
    write_text(bundle / "runtime/install_runtime_into_project.sh", make_install_script(), executable=True)
    write_text(bundle / "runtime/verify_bundle.sh", make_verify_script(), executable=True)
    build_checksums(bundle)

    print(json.dumps({
        "bundle": str(bundle),
        "pack": str(pack),
        "cpt_dataset": str(cpt_dataset),
        "audit_pass": audit.get("pass"),
        "tokenizer_smoke_status": smoke.get("status"),
        "checksums": str(bundle / "checksums.sha256"),
    }, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
