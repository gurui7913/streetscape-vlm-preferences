"""Historical shared hyperparameters. The reported pilot uses its frozen design configuration."""

RUN_CONFIG = dict(
    K=10,                        # Legacy baseline defaults; the executed pilot settings are in frozen_design.json.
    degree=2,                    # Initial regular-graph degree.
    edge_multiplier=2.0,         # Target comparison count: 2 * N * log2(N).
    num_edges_per_iteration=500, # Comparison batch size for active selection.
    P=10.0,                      # Lowest percentile of utility-mean differences.
    Q=20.0,                      # Lowest percentile of comparison-degree sums.
    holdout_fraction=0.05,       # Held-out fraction.
    holdout_seed=42,             # Seed for the training/test split, separate from active selection.
    selection_seed=1729,         # Use the same selection seed for the initial graph and subsequent rounds.
                                  
                                  
                                  
                                  
                                  
    system_message="You are a helpful assistant.",
    use_pseudolabels=True,       # Enable the optional inferred-label final fit.
    pseudolabel_confidence_threshold=0.95,
    num_epochs=1000,             # Optimization epochs per fit.
    learning_rate=0.01,
)
