# Steering Workflow (Draft)

1. Run baseline inference.
2. Select samples and create positive/negative pairs.
3. Generate hidden states from pairs (`generate_hidden_states` experiment).
4. Build steering vectors from hidden states (`create_steering_vector` experiment).
5. Run steered inference and compare to baseline in reports.
