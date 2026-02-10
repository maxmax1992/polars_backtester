# Optimization Results

This directory stores timestamped optimization results.

## File Format

Each optimization run saves:
- `best_params_3st_MM_HH_DD_YYYY.json` - Timestamped results with full metadata

## Contents

- `timestamp`: ISO format timestamp
- `n_trials`: Number of trials run
- `cv_folds`: Number of CV folds used
- `best_params`: Optimized hyperparameters
- `train_metrics`: Performance on training data
- `test_metrics`: Performance on held-out test data

