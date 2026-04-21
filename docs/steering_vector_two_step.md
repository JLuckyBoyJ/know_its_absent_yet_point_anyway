# Two-Step Steering Vector Creation

This repository now separates steering vector creation into two explicit experiment steps.

## Step 1: `generate_hidden_states`

Purpose:
- Input: inferred pairs collection + model configuration
- Output: hidden state chunks + index files

Run with:

```bash
/mnt/data/bacnbt/envs/easysteer/bin/python scripts/run_experiment.py \
  --type generate_hidden_states \
  --config configs/experiments/generate_hidden_states/pope_qwen25vl_inferred_pairs.yaml \
  --run-id pope_qwen25vl_hidden_states_v1
```

Outputs are stored in:
- `runs/generate_hidden_states/<run_id>/hidden_states/chunk_*.pt`
- `runs/generate_hidden_states/<run_id>/hidden_states_manifest.json`
- `runs/generate_hidden_states/<run_id>/indices.json`
- `runs/generate_hidden_states/<run_id>/sample_manifest.jsonl`

## Step 2: `create_steering_vector`

Purpose:
- Input: hidden states from step 1 + steering vector method
- Output: GGUF steering vector

Run with:

```bash
/mnt/data/bacnbt/envs/easysteer/bin/python scripts/run_experiment.py \
  --type create_steering_vector \
  --config configs/experiments/create_steering_vector/qwen25vl_diffmean_from_hidden_states.yaml
```

Set `input.hidden_states_run_id` in the step-2 config to your step-1 run id.

Method options currently supported:
- `diffmean`
- `pca`
- `lat`
- `linear_probe`

## Inferred Pair Collection Schema

The step-1 runner accepts `.json` or `.jsonl`.

Each pair record must contain one positive side and one negative side:

```json
{
  "id": "pair_0001",
  "positive": { "prompt": "...", "completion": "..." },
  "negative": { "prompt": "...", "completion": "..." }
}
```

Supported side formats:
- string prompt
- `{ "prompt": "..." }`
- `{ "prompt": "...", "completion": "..." }`
- `{ "user_prompt": "...", "assistant_response": "..." }`
- `{ "messages": [...] }`

Optional multimodal fields on each side:
- `multi_modal_data`
- `image_path`
- `image_paths`
