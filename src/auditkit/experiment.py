"""Experiment tracking for multi-run comparison and persistence."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .diff import RunDiff, direction_for, metric_directions
from .errors import ExtraNotInstalled
from .report import RunResult
from .types import Direction


def _is_finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def rank_rows(rows: list[dict[str, Any]], metric: str, runs: list[RunResult]) -> list[dict[str, Any]]:
    """Rows best first on *metric*, following its direction (lowest first for a lower-is-better metric). A row that
    lacks the metric, or whose value is not a finite number, goes last: never ranked as 0, never disturbing the rest."""
    def finite(row: dict[str, Any]) -> bool:
        return _is_finite(row.get(metric))

    lower_is_better = direction_for(metric, metric_directions(runs)) == Direction.MINIMIZE
    ranked = sorted((r for r in rows if finite(r)), key=lambda r: r[metric], reverse=not lower_is_better)
    return ranked + [r for r in rows if not finite(r)]


@dataclass
class Experiment:
    name: str
    runs: list[RunResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, run: RunResult) -> None:
        self.runs.append(run)

    def aggregate(self, metric: str | None = None) -> dict[str, float | None]:
        """Mean of each headline metric over the runs that have it.

        A run that did not measure a metric is left out of that mean, never counted as 0. With
        ``metric`` and no run having it the value is ``None``: not measured.
        """
        if not self.runs:
            return {}
        if metric:
            vals = [r.headline[metric] for r in self.runs if r.headline and metric in r.headline]
            return {metric: sum(vals) / len(vals) if vals else None}
        all_metrics = set()
        for r in self.runs:
            all_metrics.update(r.headline.keys())
        result: dict[str, float | None] = {}
        for m in sorted(all_metrics):
            vals = [r.headline[m] for r in self.runs if r.headline and m in r.headline]
            result[m] = sum(vals) / len(vals) if vals else None
        return result

    def leaderboard(self) -> list[dict[str, Any]]:
        """One row per run, best first on the first run's first metric.

        The order follows the metric's own direction (a lower-is-better metric such as an
        error rate or an attack success rate lists the lowest value first). A run that lacks
        the metric, or whose value is not a finite number, is listed last, never ranked as a
        score of 0 and never allowed to disturb the order of the others.
        """
        if not self.runs:
            return []
        first_metric = next(iter(self.runs[0].headline.keys()), None)
        rows = []
        for r in self.runs:
            row = {"run_id": r.run_id, "fingerprint": r.fingerprint}
            row.update(r.headline)
            rows.append(row)
        if first_metric:
            rows = rank_rows(rows, first_metric, self.runs)
        return rows

    def pairwise_diff(self, run_a_index: int = 0, run_b_index: int = -1) -> RunDiff:
        return RunDiff(self.runs[run_a_index], self.runs[run_b_index])

    def log_mlflow(self, experiment_name: str | None = None, tracking_uri: str | None = None) -> None:
        try:
            import mlflow
        except ImportError:
            raise ExtraNotInstalled("mlflow", "pip install auditkit[mlflow]")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        exp_name = experiment_name or self.name
        mlflow.set_experiment(exp_name)
        for run in self.runs:
            with mlflow.start_run(run_name=run.run_id):
                for metric_name, value in run.headline.items():
                    mlflow.log_metric(metric_name, value)
                mlflow.log_param("fingerprint", run.fingerprint)
                mlflow.log_param("model", run.model_spec or "")
                if run.config:
                    for k in ("temperature", "seed", "limit", "num_fewshot", "concurrency"):
                        v = getattr(run.config, k, None)
                        if v is not None:
                            mlflow.log_param(k, v)
                if run.errors:
                    mlflow.log_metric("failed_count", run.failed_count)
                    mlflow.log_text(json.dumps(run.errors, default=str), "errors.json")

    def significance(self, metric: str, method: str = "bootstrap", n_resamples: int = 1000,
                     confidence: float = 0.95, *, seed: int = 42) -> dict[str, Any]:
        """Compare the best two runs on ``metric`` and return a p-value and a ``confidence`` interval.

        "Best" follows the metric's own direction, as :meth:`leaderboard` does: the highest values for a
        higher-is-better metric, the lowest for a lower-is-better one. A run that did not measure ``metric``
        is left out. ``delta`` is the best run's mean minus the runner-up's, and ``ci`` bounds that same difference.

        Aligns the per-sample scores of ``metric`` **by sample_id** via the shared paired bootstrap
        (see :mod:`auditkit._bootstrap`), rather than zipping by list position. A run with no per-metric
        breakdown (an lm-eval benchmark run) is paired on its primary per-sample score.
        """
        if len(self.runs) < 2:
            return {"error": "Need at least 2 runs for significance test"}
        from ._bootstrap import paired_bootstrap, score_pairs

        lower_is_better = direction_for(metric, metric_directions(self.runs)) == Direction.MINIMIZE
        scored = [(r.headline[metric], r) for r in self.runs if r.headline and _is_finite(r.headline.get(metric))]
        scored.sort(key=lambda x: x[0], reverse=not lower_is_better)
        if len(scored) < 2:
            return {"error": f"Need at least 2 runs that measured {metric!r} for significance test"}
        baseline_run = scored[0][1]
        contrast_run = scored[1][1]
        pairs = score_pairs(baseline_run, contrast_run, metric) or score_pairs(baseline_run, contrast_run, None)
        bs = paired_bootstrap(pairs, n_resamples=n_resamples, seed=seed, confidence=confidence)
        if "error" in bs:
            return {"error": "Need at least 2 paired predictions per run"}
        return {
            "baseline": baseline_run.run_id,
            "contrast": contrast_run.run_id,
            "metric": metric,
            "delta": round(bs["mean_baseline"] - bs["mean_candidate"], 6),
            "p_value": bs["p_value"],
            "p_value_floored": bs["p_value_floored"],
            "p_value_display": bs["p_value_display"],
            "significant": bs["significant"],
            # the bootstrap's interval is on contrast − baseline; negate and swap
            "ci": [0.0 - bs["ci"][1], 0.0 - bs["ci"][0]],  # 0.0 - x: no -0.0
            "ci_level": bs["ci_level"],
            "method": method,
            "n_resamples": n_resamples,
            "n_samples": bs["n"],
        }


class ExperimentDB:
    def __init__(self, path: str | None = None) -> None:
        self._dir = Path(path or os.path.join(
            os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share")),
            "auditkit", "experiments",
        ))
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        safe = name.replace("/", "_").replace(" ", "_")
        return self._dir / f"{safe}.json"

    def save(self, experiment: Experiment) -> None:
        data = {
            "name": experiment.name,
            "metadata": experiment.metadata,
            "run_count": len(experiment.runs),
            "runs": [r.to_dict() for r in experiment.runs],
        }
        with open(self._path(experiment.name), "w") as f:
            json.dump(data, f, indent=2, default=str)

    def load(self, name: str) -> Experiment:
        with open(self._path(name)) as f:
            data = json.load(f)
        exp = Experiment(name=data["name"], metadata=data.get("metadata", {}))
        for rd in data.get("runs", []):
            exp.add(RunResult.from_dict(rd))
        return exp

    def list_experiments(self) -> list[str]:
        return [p.stem for p in self._dir.iterdir() if p.suffix == ".json"]
