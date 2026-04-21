from __future__ import annotations

import copy
import json
import os
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM
import yaml


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _configs_root() -> Path:
    return _project_root() / "configs"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _resolve_path(project_root: Path, raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return project_root / path


def _normalize_cuda_visible_devices_for_mig() -> None:
    # EasySteer's vLLM fork in this environment expects integer device IDs.
    cuda_visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cuda_visible_devices.startswith("MIG-"):
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"


def _build_llm_kwargs(model_cfg: dict[str, Any]) -> dict[str, Any]:
    llm_kwargs: dict[str, Any] = {"model": model_cfg["model_name"]}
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
    return llm_kwargs


def _import_easysteer_modules() -> tuple[Any, dict[str, Any]]:
    workspace_root = _project_root().parent
    easysteer_root = workspace_root / "EasySteer"
    if not easysteer_root.exists():
        raise FileNotFoundError(f"EasySteer directory not found at: {easysteer_root}")

    easysteer_root_str = str(easysteer_root)
    if easysteer_root_str not in sys.path:
        sys.path.insert(0, easysteer_root_str)

    from easysteer.hidden_states import get_all_hidden_states_generate
    from easysteer.steer import DiffMeanExtractor, LATExtractor, LinearProbeExtractor, PCAExtractor

    extractor_map: dict[str, Any] = {
        "diffmean": DiffMeanExtractor,
        "pca": PCAExtractor,
        "lat": LATExtractor,
        "linear_probe": LinearProbeExtractor,
    }
    return get_all_hidden_states_generate, extractor_map


def _load_pairs_collection(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        pairs: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    pairs.append(json.loads(line))
        return pairs

    data = _load_json(path)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "pairs" in data and isinstance(data["pairs"], list):
        return data["pairs"]
    raise ValueError("Pairs file must be a JSON list, JSONL, or JSON object with a 'pairs' list.")


def _open_image(path: str | Path) -> Image.Image:
    image_path = Path(path)
    with Image.open(image_path) as image:
        image.load()
        return image.convert("RGB")


def _resolve_multi_modal_data(mm_data: dict[str, Any]) -> dict[str, Any]:
    resolved = copy.deepcopy(mm_data)
    if "image" in resolved:
        image_value = resolved["image"]
        if isinstance(image_value, str):
            resolved["image"] = [_open_image(image_value)]
        elif isinstance(image_value, list):
            resolved["image"] = [
                _open_image(item) if isinstance(item, str) else item for item in image_value
            ]
    return resolved


def _build_generation_input(
    side: str | dict[str, Any],
    processor: AutoProcessor,
) -> dict[str, Any]:
    if isinstance(side, str):
        return {"prompt": side}

    if not isinstance(side, dict):
        raise ValueError(f"Pair side must be a string or object, got: {type(side)}")

    if "prompt" in side and "completion" not in side and "assistant_response" not in side and "messages" not in side:
        payload: dict[str, Any] = {"prompt": str(side["prompt"])}
        if "multi_modal_data" in side:
            payload["multi_modal_data"] = _resolve_multi_modal_data(side["multi_modal_data"])
        elif "image_path" in side:
            payload["multi_modal_data"] = {"image": [_open_image(side["image_path"])]}
        elif "image_paths" in side:
            payload["multi_modal_data"] = {"image": [_open_image(p) for p in side["image_paths"]]}
        return payload

    if "messages" in side:
        messages = side["messages"]
        add_generation_prompt = bool(side.get("add_generation_prompt", False))
    elif "prompt" in side and "completion" in side:
        messages = [
            {"role": "user", "content": [{"type": "text", "text": str(side["prompt"])}]},
            {"role": "assistant", "content": [{"type": "text", "text": str(side["completion"])}]},
        ]
        add_generation_prompt = False
    elif "user_prompt" in side and "assistant_response" in side:
        messages = [
            {"role": "user", "content": [{"type": "text", "text": str(side["user_prompt"])}]},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(side["assistant_response"])}],
            },
        ]
        add_generation_prompt = False
    else:
        raise ValueError(
            "Unsupported pair side format. Supported keys: "
            "prompt, prompt+completion, user_prompt+assistant_response, or messages."
        )

    payload = {
        "prompt": processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    }
    if "multi_modal_data" in side:
        payload["multi_modal_data"] = _resolve_multi_modal_data(side["multi_modal_data"])
    elif "image_path" in side:
        payload["multi_modal_data"] = {"image": [_open_image(side["image_path"])]}
    elif "image_paths" in side:
        payload["multi_modal_data"] = {"image": [_open_image(p) for p in side["image_paths"]]}
    return payload


def _to_cpu_hidden_states(samples_hidden_states: list[list[torch.Tensor]]) -> list[list[torch.Tensor]]:
    converted: list[list[torch.Tensor]] = []
    for sample_states in samples_hidden_states:
        layers: list[torch.Tensor] = []
        for layer_state in sample_states:
            if torch.is_tensor(layer_state):
                layers.append(layer_state.detach().cpu())
            else:
                layers.append(torch.as_tensor(layer_state).detach().cpu())
        converted.append(layers)
    return converted


def _infer_model_type(model_name: str) -> str:
    lowered = model_name.lower()
    if "qwen" in lowered and "2.5" in lowered:
        return "qwen2.5"
    if "qwen" in lowered and "3" in lowered:
        return "qwen3"
    if "qwen" in lowered:
        return "qwen"
    if "internvl" in lowered:
        return "internvl"
    if "llama" in lowered:
        return "llama"
    return "unknown"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def run_generate_hidden_states(
    config_path: Path,
    run_id: str | None = None,
    resume: bool = False,
    max_pairs: int | None = None,
    batch_size_override: int | None = None,
) -> Path:
    project_root = _project_root()
    configs_root = _configs_root()

    experiment_cfg = _load_yaml(config_path)
    exp_meta = experiment_cfg["experiment"]
    refs = experiment_cfg["refs"]
    pairs_cfg = experiment_cfg["pairs"]
    capture_cfg = experiment_cfg.get("capture", {})

    model_cfg = _load_yaml(configs_root / refs["model"])

    model_name = model_cfg["model_name"]
    date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if run_id is None:
        run_id = f"{exp_meta['name']}_{date_tag}"

    run_dir = project_root / "runs" / "generate_hidden_states" / run_id
    metadata_path = run_dir / "metadata.json"
    status_path = run_dir / "status.json"
    progress_path = run_dir / "progress.json"
    sample_manifest_path = run_dir / "sample_manifest.jsonl"
    chunks_manifest_path = run_dir / "hidden_states_manifest.json"
    indices_path = run_dir / "indices.json"
    chunks_dir = run_dir / "hidden_states"

    pair_path = _resolve_path(project_root, pairs_cfg["path"])
    pairs = _load_pairs_collection(pair_path)
    if max_pairs is not None:
        pairs = pairs[: max(0, max_pairs)]

    positive_key = pairs_cfg.get("positive_key", "positive")
    negative_key = pairs_cfg.get("negative_key", "negative")
    batch_size = batch_size_override or int(exp_meta.get("batch_size", 8))

    if resume:
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory does not exist for resume: {run_dir}")
    else:
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}")
        chunks_dir.mkdir(parents=True, exist_ok=False)
        _write_json(
            metadata_path,
            {
                "experiment_type": "generate_hidden_states",
                "model": model_name,
                "pairs_path": str(pair_path),
                "pairs_count": len(pairs),
                "positive_key": positive_key,
                "negative_key": negative_key,
                "batch_size": batch_size,
                "capture": capture_cfg,
                "created_at": _utc_now_iso(),
                "config_path": str(config_path),
            },
        )
        _write_json(
            progress_path,
            {
                "next_pair_index": 0,
                "next_sample_index": 0,
                "next_chunk_index": 0,
                "total_pairs": len(pairs),
                "updated_at": _utc_now_iso(),
            },
        )
        _write_json(chunks_manifest_path, {"chunks": []})
        _write_json(indices_path, {"positive_indices": [], "negative_indices": []})

    progress = _load_yaml(progress_path)
    chunks_manifest = _load_json(chunks_manifest_path)
    indices_data = _load_json(indices_path)

    next_pair_index = int(progress.get("next_pair_index", 0))
    next_sample_index = int(progress.get("next_sample_index", 0))
    next_chunk_index = int(progress.get("next_chunk_index", 0))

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

    llm = LLM(**_build_llm_kwargs(model_cfg))
    processor = AutoProcessor.from_pretrained(
        model_name,
        padding_side=model_cfg.get("processor", {}).get("padding_side", "left"),
        trust_remote_code=model_cfg.get("trust_remote_code", False),
    )

    get_all_hidden_states_generate, _ = _import_easysteer_modules()

    max_tokens = int(capture_cfg.get("max_tokens", 1))
    generation_kwargs = capture_cfg.get("generation_kwargs", {})
    split_by_samples = bool(capture_cfg.get("split_by_samples", True))
    if not split_by_samples:
        raise ValueError("split_by_samples must be true for this pipeline.")

    try:
        for start in range(next_pair_index, len(pairs), batch_size):
            end = min(start + batch_size, len(pairs))
            batch_inputs: list[dict[str, Any]] = []
            batch_rows: list[dict[str, Any]] = []

            for pair_index in range(start, end):
                pair = pairs[pair_index]
                pair_id = str(pair.get("id", f"pair_{pair_index}"))
                if positive_key not in pair or negative_key not in pair:
                    raise KeyError(
                        f"Pair at index {pair_index} must contain '{positive_key}' and '{negative_key}'."
                    )

                for label, side_key in [("positive", positive_key), ("negative", negative_key)]:
                    side = pair[side_key]
                    payload = _build_generation_input(side, processor)
                    batch_inputs.append(payload)
                    batch_rows.append(
                        {
                            "pair_index": pair_index,
                            "pair_id": pair_id,
                            "label": label,
                        }
                    )

            batch_hidden_states, _ = get_all_hidden_states_generate(
                llm,
                batch_inputs,
                max_tokens=max_tokens,
                split_by_samples=True,
                **generation_kwargs,
            )
            if len(batch_hidden_states) != len(batch_rows):
                raise RuntimeError(
                    f"Hidden states size mismatch: {len(batch_hidden_states)} vs {len(batch_rows)}"
                )

            cpu_hidden_states = _to_cpu_hidden_states(batch_hidden_states)
            chunk_file = chunks_dir / f"chunk_{next_chunk_index:06d}.pt"

            sample_indices = list(range(next_sample_index, next_sample_index + len(batch_rows)))
            for row, sample_index in zip(batch_rows, sample_indices):
                row["sample_index"] = sample_index

            torch.save(
                {
                    "sample_indices": sample_indices,
                    "rows": batch_rows,
                    "hidden_states": cpu_hidden_states,
                },
                chunk_file,
            )

            with sample_manifest_path.open("a", encoding="utf-8") as sample_file:
                for row in batch_rows:
                    sample_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if row["label"] == "positive":
                        indices_data["positive_indices"].append(row["sample_index"])
                    else:
                        indices_data["negative_indices"].append(row["sample_index"])

            chunks_manifest["chunks"].append(
                {
                    "chunk_index": next_chunk_index,
                    "file": str(chunk_file),
                    "pair_range": [start, end - 1],
                    "sample_index_start": sample_indices[0],
                    "sample_count": len(sample_indices),
                }
            )
            _write_json(chunks_manifest_path, chunks_manifest)
            _write_json(indices_path, indices_data)

            next_chunk_index += 1
            next_pair_index = end
            next_sample_index += len(sample_indices)

            _write_json(
                progress_path,
                {
                    "next_pair_index": next_pair_index,
                    "next_sample_index": next_sample_index,
                    "next_chunk_index": next_chunk_index,
                    "total_pairs": len(pairs),
                    "updated_at": _utc_now_iso(),
                },
            )
            _write_json(
                status_path,
                {
                    "state": "running",
                    "run_id": run_id,
                    "last_completed_pair_index": end - 1,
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
        _write_json(
            run_dir / "output_artifacts.json",
            {
                "hidden_states_manifest_path": str(chunks_manifest_path),
                "indices_path": str(indices_path),
                "sample_manifest_path": str(sample_manifest_path),
                "total_samples": next_sample_index,
                "total_pairs": len(pairs),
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


def _load_hidden_states_from_manifest(manifest_path: Path) -> list[list[torch.Tensor]]:
    manifest = _load_json(manifest_path)
    chunks = sorted(manifest.get("chunks", []), key=lambda item: int(item["chunk_index"]))
    all_hidden_states: list[list[torch.Tensor]] = []
    for chunk in chunks:
        chunk_file = Path(chunk["file"])
        if not chunk_file.is_absolute():
            chunk_file = manifest_path.parent / chunk_file
        chunk_data = torch.load(chunk_file, map_location="cpu")
        all_hidden_states.extend(chunk_data["hidden_states"])
    return all_hidden_states


def _load_indices(indices_path: Path, sample_manifest_path: Path | None = None) -> tuple[list[int], list[int]]:
    if indices_path.exists():
        data = _load_json(indices_path)
        return list(data.get("positive_indices", [])), list(data.get("negative_indices", []))

    if sample_manifest_path is None or not sample_manifest_path.exists():
        raise FileNotFoundError("Could not load indices: neither indices.json nor sample_manifest.jsonl exists.")

    positive_indices: list[int] = []
    negative_indices: list[int] = []
    with sample_manifest_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("label") == "positive":
                positive_indices.append(int(row["sample_index"]))
            elif row.get("label") == "negative":
                negative_indices.append(int(row["sample_index"]))
    return positive_indices, negative_indices


def run_create_steering_vector(
    config_path: Path,
    run_id: str | None = None,
    resume: bool = False,
) -> Path:
    project_root = _project_root()

    experiment_cfg = _load_yaml(config_path)
    exp_meta = experiment_cfg["experiment"]
    input_cfg = experiment_cfg["input"]
    vector_cfg = experiment_cfg["vector"]
    output_cfg = experiment_cfg.get("output", {})

    date_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if run_id is None:
        run_id = f"{exp_meta['name']}_{vector_cfg['method']}_{date_tag}"

    run_dir = project_root / "runs" / "create_steering_vector" / run_id
    metadata_path = run_dir / "metadata.json"
    status_path = run_dir / "status.json"

    if resume:
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory does not exist for resume: {run_dir}")
    else:
        if run_dir.exists():
            raise FileExistsError(f"Run directory already exists: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=False)

    hidden_states_run_id = input_cfg.get("hidden_states_run_id")
    if hidden_states_run_id:
        hidden_states_run_dir = project_root / "runs" / "generate_hidden_states" / hidden_states_run_id
    else:
        hidden_states_run_dir = None

    hidden_states_run_metadata: dict[str, Any] = {}
    if hidden_states_run_dir is not None:
        hidden_metadata_path = hidden_states_run_dir / "metadata.json"
        if hidden_metadata_path.exists():
            hidden_states_run_metadata = _load_json(hidden_metadata_path)

    hidden_states_manifest_path = (
        _resolve_path(project_root, input_cfg["hidden_states_manifest_path"])
        if "hidden_states_manifest_path" in input_cfg
        else hidden_states_run_dir / "hidden_states_manifest.json"
    )
    indices_path = (
        _resolve_path(project_root, input_cfg["indices_path"])
        if "indices_path" in input_cfg
        else hidden_states_run_dir / "indices.json"
    )
    sample_manifest_path = (
        _resolve_path(project_root, input_cfg["sample_manifest_path"])
        if "sample_manifest_path" in input_cfg
        else hidden_states_run_dir / "sample_manifest.jsonl"
    )

    _write_json(
        metadata_path,
        {
            "experiment_type": "create_steering_vector",
            "hidden_states_manifest_path": str(hidden_states_manifest_path),
            "indices_path": str(indices_path),
            "sample_manifest_path": str(sample_manifest_path),
            "method": vector_cfg["method"],
            "params": vector_cfg.get("params", {}),
            "created_at": _utc_now_iso(),
            "config_path": str(config_path),
        },
    )
    _write_json(
        status_path,
        {
            "state": "running",
            "run_id": run_id,
            "updated_at": _utc_now_iso(),
        },
    )

    try:
        _, extractor_map = _import_easysteer_modules()
        method = str(vector_cfg["method"]).lower()
        if method not in extractor_map:
            raise ValueError(f"Unsupported steering vector method: {method}")

        all_hidden_states = _load_hidden_states_from_manifest(hidden_states_manifest_path)
        positive_indices, negative_indices = _load_indices(indices_path, sample_manifest_path)

        if not all_hidden_states:
            raise ValueError("No hidden states loaded from manifest.")
        if not positive_indices or not negative_indices:
            raise ValueError("Both positive_indices and negative_indices must be non-empty.")

        extractor = extractor_map[method]()
        params = vector_cfg.get("params", {})
        model_hint = vector_cfg.get("model_name", hidden_states_run_metadata.get("model", "unknown"))
        model_type = vector_cfg.get("model_type", _infer_model_type(str(model_hint)))
        control_vector = extractor.extract(
            all_hidden_states=all_hidden_states,
            positive_indices=positive_indices,
            negative_indices=negative_indices,
            model_type=model_type,
            **params,
        )

        vector_filename = output_cfg.get("vector_filename", f"{run_id}.gguf")
        vector_path = run_dir / vector_filename
        control_vector.export_gguf(vector_path)

        artifact_vector_path: Path | None = None
        if output_cfg.get("copy_to_artifacts", True):
            artifact_vector_path = project_root / "artifacts" / "steering_vectors" / vector_filename
            artifact_vector_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(vector_path, artifact_vector_path)

        _write_json(
            run_dir / "vector_metadata.json",
            {
                "vector_path": str(vector_path),
                "artifact_vector_path": str(artifact_vector_path) if artifact_vector_path else None,
                "num_hidden_state_samples": len(all_hidden_states),
                "num_positive_samples": len(positive_indices),
                "num_negative_samples": len(negative_indices),
                "layers_extracted": len(control_vector.directions),
                "control_vector_metadata": _json_safe(control_vector.metadata),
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
