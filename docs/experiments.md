# Experiment Tracking

AuditKIT tracks experiments with built-in comparison and diffing, plus
optional MLflow integration.

## Tagging Runs

```python
result = ak.evaluate(
    dataset,
    model="hf:gpt2",
    experiment_name="my_experiment",
    tags=["baseline", "v1"],
)
```

Every call with the same `experiment_name` adds its run to that experiment. A run with the same fingerprint as one
already stored (same model, data and settings) replaces its earlier record instead of being added twice.

## Loading Experiments

```python
exp = ak.ExperimentDB().load("my_experiment")
```

## Aggregate

```python
exp.aggregate()
# {"exact_match": 0.85, "bleu": 0.72}
```

## Leaderboard

```python
exp.leaderboard()
# [{"run_id": "...", "exact_match": 0.9, "bleu": 0.75}, ...]
```

Rows are ordered best first on the first run's first metric: highest first, or lowest first for a
lower-is-better metric. A run with no finite value for it is listed last.

## Significance Testing

```python
exp.significance("exact_match")
# {"baseline": "...", "contrast": "...", "delta": 0.05, "p_value": 0.032,
#  "significant": True, "ci": [0.008, 0.094], "ci_level": 0.95,
#  "method": "bootstrap", "n_resamples": 1000, "n_samples": 50}
```

`ci` is a percentile bootstrap interval on `delta` (best run minus runner-up);
`exp.significance("exact_match", confidence=0.9)` changes its level. The two runs compared are the best two on that metric, following its direction (the lowest two values for a lower-is-better metric), and the result names it under `"metric"`.

Compares the best two runs in the experiment (ranked by the mean of
`exact_match`). It aligns per-sample scores by `sample_id` and runs a paired
bootstrap resample.

## Compare

```python
ranking = ak.compare([result1, result2])
```

## Diff

```python
diff = ak.RunDiff(baseline, contrast)
diff.metric_deltas()
diff.grade("exact_match")  # PASS | WARN | FAIL
diff.summary()
```

## MLflow

`log_mlflow` is a method on `Experiment`, not a standalone function:

```python
exp.log_mlflow(tracking_uri="http://localhost:5000")
```
