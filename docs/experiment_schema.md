# Experiment Schema (Draft)

Each run directory contains:

- `metadata.json`: static run metadata and resolved configuration
- `status.json`: current state (`running`, `completed`, `failed`)
- `progress.json`: resumable pointer when experiment is incremental
- Type-specific outputs:
  - baseline inference: `result.jsonl`
  - generate hidden states: `hidden_states_manifest.json`, `indices.json`, `sample_manifest.jsonl`, `hidden_states/chunk_*.pt`
  - create steering vector: `<vector_name>.gguf`, `vector_metadata.json`
