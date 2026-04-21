# Repository Map

Last updated: 2026-04-20 (UTC, two-step steering vector flow added)

This document describes the purpose of every current file in this repository.

## Root

`/.gitignore`  
Git ignore rules for caches, Python artifacts, and generated report output.

`/.gitkeep`  
Placeholder file to keep the repository root tracked when empty-only patterns are used.

`/README.md`  
Quick start and baseline run instructions.

`/pyproject.toml`  
Project metadata and package source root declaration.

`/REPOSITORY_MAP.md`  
This full repository documentation file.

## `artifacts/`

`/artifacts/caches/.gitkeep`  
Placeholder for cached intermediates.

`/artifacts/pairs/.gitkeep`  
Placeholder for saved steering pair datasets.

`/artifacts/pairs/pope_qwen25vl_inferred_pairs_sample.json`  
Example inferred-pairs collection for hidden-state generation input.

`/artifacts/steering_vectors/.gitkeep`  
Placeholder for generated steering vectors.

## `configs/`

`/configs/datasets/pope/loader.yaml`  
POPE dataset source and field mapping.

`/configs/datasets/pope/prompts/default.yaml`  
Prompt templates (normal and adversarial variants) for POPE.

`/configs/datasets/pope/transforms/extract_object_from_question.yaml`  
Regex-based object extraction and question normalization rules.

`/configs/experiments/baseline_inference/pope_qwen25vl_baseline.yaml`  
Baseline experiment definition for Qwen2.5-VL on POPE.

`/configs/experiments/create_pairs/.gitkeep`  
Placeholder for pair-creation experiment configs.

`/configs/experiments/create_steering_vector/.gitkeep`  
Placeholder for steering-vector creation configs.

`/configs/experiments/create_steering_vector/qwen25vl_diffmean_from_hidden_states.yaml`  
Step-2 config: build a DiffMean steering vector from hidden-state artifacts.

`/configs/experiments/evaluation/.gitkeep`  
Placeholder for evaluation configs.

`/configs/experiments/generate_hidden_states/pope_qwen25vl_inferred_pairs.yaml`  
Step-1 config: generate hidden states from inferred pairs for Qwen2.5-VL.

`/configs/experiments/steered_inference/.gitkeep`  
Placeholder for steered inference configs.

`/configs/models/internvl3_5_8b_hf.yaml`  
Model runtime configuration for InternVL3.5-8B HF.

`/configs/models/internvl3_8b_hf.yaml`  
Model runtime configuration for InternVL3-8B HF.

`/configs/models/qwen2_5_vl_7b_instruct.yaml`  
Model runtime configuration for Qwen2.5-VL-7B-Instruct.

`/configs/models/qwen3_vl_8b_instruct.yaml`  
Model runtime configuration for Qwen3-VL-8B-Instruct.

`/configs/sampling/default_baseline.yaml`  
Default sampling parameters for baseline generation.

`/configs/steering/pair_methods/.gitkeep`  
Placeholder for pair-construction method configs.

`/configs/steering/vector_methods/.gitkeep`  
Placeholder for steering-vector method configs.

## `docs/`

`/docs/dataset_contracts.md`  
Expected dataset fields and dataset assumptions.

`/docs/experiment_schema.md`  
Run artifact schema (`metadata.json`, `status.json`, `progress.json`, `result.jsonl`).

`/docs/steering_workflow.md`  
High-level steering workflow from baseline to steered evaluation.

`/docs/steering_vector_two_step.md`  
Detailed two-step process for hidden-state generation then vector extraction.

## `notebooks/`

`/notebooks/.gitkeep`  
Placeholder to keep notebooks folder tracked.

`/notebooks/experiments_stats.ipynb`  
Notebook for experiment-level statistics and summaries.

`/notebooks/get_hidden_states.ipynb`  
Notebook for extracting model hidden states.

`/notebooks/get_steer_vector.ipynb`  
Notebook for building steering vectors from prepared data.

`/notebooks/inference_baseline.ipynb`  
Notebook for baseline inference experiments.

`/notebooks/inference_on_steered_model (1).ipynb`  
Notebook variant for steered-model inference experiments.

`/notebooks/inference_steer.py`  
Script-style notebook export for steering inference workflows.

`/notebooks/inference_steered_model.ipynb`  
Notebook for running inference on steered models.

`/notebooks/inference_steered_model.py`  
Script-style notebook export for steered-model inference.

`/notebooks/show_attention_map.ipynb`  
Notebook for attention map visualization.

`/notebooks/show_pairs.ipynb`  
Notebook for inspecting selected steering pairs.

## `reports/`

`/reports/figures/.gitkeep`  
Placeholder for chart/image outputs.

`/reports/generated/.gitkeep`  
Placeholder for generated report bundles.

`/reports/templates/.gitkeep`  
Placeholder for report templates.

## `runs/`

`/runs/baseline_inference/.gitkeep`  
Placeholder for baseline run directories.

`/runs/baseline_inference/pope_outputs_qwen25vl_normal_2026-04-20_smoke/metadata.json`  
Static run metadata and resolved configuration for smoke run.

`/runs/baseline_inference/pope_outputs_qwen25vl_normal_2026-04-20_smoke/progress.json`  
Resume pointer and progress state for smoke run.

`/runs/baseline_inference/pope_outputs_qwen25vl_normal_2026-04-20_smoke/result.jsonl`  
Generated model outputs for each processed sample in smoke run.

`/runs/baseline_inference/pope_outputs_qwen25vl_normal_2026-04-20_smoke/status.json`  
Terminal status (`completed`) and update timestamp for smoke run.

`/runs/create_pairs/.gitkeep`  
Placeholder for pair-creation run outputs.

`/runs/generate_hidden_states/.gitkeep`  
Placeholder for hidden-state generation run outputs.

`/runs/create_steering_vector/.gitkeep`  
Placeholder for steering-vector run outputs.

`/runs/evaluation/.gitkeep`  
Placeholder for evaluation run outputs.

`/runs/steered_inference/.gitkeep`  
Placeholder for steered inference run outputs.

## `scripts/`

`/scripts/generate_report.py`  
CLI utility to summarize selected run IDs into a generated report folder.

`/scripts/resume_experiment.py`  
CLI entrypoint to resume baseline, hidden-state generation, or vector-creation experiments.

`/scripts/run_experiment.py`  
Main CLI entrypoint to execute baseline, hidden-state generation, and vector-creation experiments.

## `src/vlm_object_detection_hallu/`

`/src/vlm_object_detection_hallu/__init__.py`  
Top-level package initializer.

`/src/vlm_object_detection_hallu/datasets/__init__.py`  
Dataset module namespace initializer.

`/src/vlm_object_detection_hallu/evaluation/__init__.py`  
Evaluation module namespace initializer.

`/src/vlm_object_detection_hallu/experiments/__init__.py`  
Experiments module namespace initializer.

`/src/vlm_object_detection_hallu/experiments/baseline_runner.py`  
Core baseline runner with config loading, generation loop, and resume metadata handling.

`/src/vlm_object_detection_hallu/experiments/steering_vector_runner.py`  
Two-step steering-vector pipeline runner:
1) generate hidden states from inferred pairs,
2) create steering vectors from hidden states via EasySteer methods.

`/src/vlm_object_detection_hallu/models/__init__.py`  
Model integration namespace initializer.

`/src/vlm_object_detection_hallu/prompts/__init__.py`  
Prompt module namespace initializer.

`/src/vlm_object_detection_hallu/reporting/__init__.py`  
Reporting module namespace initializer.

`/src/vlm_object_detection_hallu/steering/__init__.py`  
Steering module namespace initializer.

`/src/vlm_object_detection_hallu/utils/__init__.py`  
Utility module namespace initializer.

## Generated Python Cache Files

`/src/vlm_object_detection_hallu/__pycache__/__init__.cpython-310.pyc`  
Auto-generated Python bytecode cache.

`/src/vlm_object_detection_hallu/experiments/__pycache__/__init__.cpython-310.pyc`  
Auto-generated Python bytecode cache.

`/src/vlm_object_detection_hallu/experiments/__pycache__/baseline_runner.cpython-310.pyc`  
Auto-generated Python bytecode cache.

## `tests/`

`/tests/integration/.gitkeep`  
Placeholder for integration tests.

`/tests/smoke/.gitkeep`  
Placeholder for smoke tests.

`/tests/unit/.gitkeep`  
Placeholder for unit tests.
