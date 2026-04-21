# VLM_Object_detection_hallu

Workspace for VLM hallucination experiments:
- Baseline inference
- Pair creation for steering
- Steering vector creation
- Steered inference
- Reporting and visualization

## Runtime environment

If running Python, use:

`/mnt/data/bacnbt/envs/easysteer/bin/python`

## Baseline run

```bash
/mnt/data/bacnbt/envs/easysteer/bin/python scripts/run_experiment.py \
  --type baseline_inference \
  --config configs/experiments/baseline_inference/pope_qwen25vl_baseline.yaml \
  --max-samples 8
```

## Two-step vector creation

Step 1: generate hidden states from inferred pairs

```bash
/mnt/data/bacnbt/envs/easysteer/bin/python scripts/run_experiment.py \
  --type generate_hidden_states \
  --config configs/experiments/generate_hidden_states/pope_qwen25vl_inferred_pairs.yaml \
  --run-id pope_qwen25vl_hidden_states_v1
```

Step 2: create steering vectors from hidden states

```bash
/mnt/data/bacnbt/envs/easysteer/bin/python scripts/run_experiment.py \
  --type create_steering_vector \
  --config configs/experiments/create_steering_vector/qwen25vl_diffmean_from_hidden_states.yaml
```

Before Step 2, set `input.hidden_states_run_id` in
`configs/experiments/create_steering_vector/qwen25vl_diffmean_from_hidden_states.yaml`
to the run id created in Step 1.
