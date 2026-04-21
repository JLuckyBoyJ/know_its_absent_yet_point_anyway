from __future__ import annotations

import json
import os
import re
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
import yaml


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _uses_an(obj: str) -> str:
    return "an" if obj and obj[0].lower() in "aeiou" else "a"


def _extract_object(question: str, pattern: re.Pattern[str]) -> str:
    m = pattern.match(question.strip())
    if not m:
        return "object"
    return m.group("object")


def _build_message(processor: AutoProcessor, image: Any, prompt: str) -> dict[str, Any]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    return {
        "prompt": processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        ),
        "multi_modal_data": {"image": [image]},
    }


def _normalize_cuda_visible_devices_for_mig() -> None:
    # EasySteer's vLLM fork in this environment expects integer device IDs.
    # Slurm on MIG can expose a UUID (e.g., MIG-xxxx), which causes startup errors.
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible_devices.startswith("MIG-"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def run_baseline_inference(
    config_path: Path,
    run_id: str | None = None,
    resume: bool = False,
    max_samples: int | None = None,
    batch_size_override: int | None = None,
) -> Path:
    project_root = Path(__file__).resolve().parents[3]
    configs_root = project_root / "configs"

    experiment_cfg = _load_yaml(config_path)
    refs = experiment_cfg["refs"]
    exp_meta = experiment_cfg["experiment"]

    model_cfg = _load_yaml(configs_root / refs["model"])
    dataset_loader_cfg = _load_yaml(configs_root / refs["dataset_loader"])
    transform_cfg = _load_yaml(configs_root / refs["dataset_transform"])
    prompt_cfg = _load_yaml(configs_root / refs["prompt_template"])
    sampling_cfg = _load_yaml(configs_root / refs["sampling"])

    prompt_type = exp_meta["prompt_type"]
    prompt_template = prompt_cfg["prompts"][prompt_type]
    batch_size = batch_size_override or exp_meta.get("batch_size", 1)

    dataset = load_dataset(
        dataset_loader_cfg["dataset_name"],
        dataset_loader_cfg["dataset_config"],
    )[dataset_loader_cfg["split"]]

    if max_samples is not None:
        max_len = min(max_samples, len(dataset))
        dataset = dataset.select(range(max_len))

    model_name = model_cfg["model_name"]
    date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if run_id is None:
        run_id = f"{exp_meta['name']}_{prompt_type}_{date_tag}"

    run_dir = project_root / "runs" / "baseline_inference" / run_id
    metadata_path = run_dir / "metadata.json"
    status_path = run_dir / "status.json"
    progress_path = run_dir / "progress.json"
    result_path = run_dir / "result.jsonl"

    if resume:
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory does not exist for resume: {run_dir}")
    else:
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)
        _write_json(
            metadata_path,
            {
                "experiment_type": "baseline_inference",
                "model": model_name,
                "dataset": dataset_loader_cfg,
                "transform": transform_cfg,
                "prompt_type": prompt_type,
                "prompt_template": prompt_template,
                "sampling_params": sampling_cfg,
                "batch_size": batch_size,
                "created_at": _utc_now_iso(),
                "config_path": str(config_path),
            },
        )
        _write_json(
            progress_path,
            {
                "next_index": 0,
                "total_samples": len(dataset),
                "updated_at": _utc_now_iso(),
            },
        )

    progress = _load_yaml(progress_path)
    next_index = int(progress.get("next_index", 0))

    _write_json(
        status_path,
        {
            "state": "running",
            "run_id": run_id,
            "updated_at": _utc_now_iso(),
        },
    )

    _normalize_cuda_visible_devices_for_mig()
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_CONFIGURE_LOGGING", "0")

    llm_kwargs: dict[str, Any] = {"model": model_name}
    optional_llm_keys = [
        "tensor_parallel_size",
        "trust_remote_code",
        "enforce_eager",
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "gpu_memory_utilization",
        "max_model_len",
    ]
    for key in optional_llm_keys:
        if key in model_cfg:
            llm_kwargs[key] = model_cfg[key]

    llm = LLM(**llm_kwargs)

    processor = AutoProcessor.from_pretrained(
        model_name,
        padding_side=model_cfg.get("processor", {}).get("padding_side", "left"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )

    sampling_params = SamplingParams(**sampling_cfg)

    pattern = re.compile(transform_cfg["pattern"], re.IGNORECASE)
    replacements = transform_cfg.get("question_normalization", {}).get("replace", [])
    image_field = dataset_loader_cfg["fields"]["image"]
    question_field = dataset_loader_cfg["fields"]["question"]

    try:
        for start in range(next_index, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            messages: list[dict[str, Any]] = []
            batch_records: list[dict[str, Any]] = []

            for index in range(start, end):
                row = dataset[index]
                question = str(row[question_field])
                for replacement in replacements:
                    question = question.replace(replacement["from"], replacement["to"])

                obj = _extract_object(question, pattern)
                prompt_text = prompt_template.format(a_an=_uses_an(obj), obj=obj)
                messages.append(_build_message(processor, row[image_field], prompt_text))
                batch_records.append(
                    {
                        "sample_index": index,
                        "question": question,
                        "object": obj,
                        "prompt": prompt_text,
                    }
                )

            outputs = llm.generate(messages, sampling_params=sampling_params)

            with result_path.open("a", encoding="utf-8") as out_file:
                for record, output in zip(batch_records, outputs):
                    payload = {
                        "id": record["sample_index"] + 1,
                        "sample_index": record["sample_index"],
                        "question": record["question"],
                        "object": record["object"],
                        "prompt": record["prompt"],
                        "output": output.outputs[0].text,
                    }
                    out_file.write(json.dumps(payload, ensure_ascii=False) + "\n")

            _write_json(
                progress_path,
                {
                    "next_index": end,
                    "total_samples": len(dataset),
                    "updated_at": _utc_now_iso(),
                },
            )
            _write_json(
                status_path,
                {
                    "state": "running",
                    "run_id": run_id,
                    "last_completed_index": end - 1,
                    "updated_at": _utc_now_iso(),
                },
            )

        _write_json(
            status_path,
            {
                "state": "completed",
                "run_id": run_id,
                "updated_at": _utc_now_iso(),
            },
        )
        return run_dir

    except Exception as exc:
        _write_json(
            status_path,
            {
                "state": "failed",
                "run_id": run_id,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "updated_at": _utc_now_iso(),
            },
        )
        raise
