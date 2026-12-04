"""Development-epoch records and absolute-best checkpoint selection.

The selected report is the best development epoch. It is stored separately and
is not appended to the epoch history. Test frames are not accepted here.
"""

import json
import math
from pathlib import Path

from emotion_detection.evaluation.reporting import format_development_report
from emotion_detection.reference_baselines.tasks import task_for_track


def selected_development_record(history, monitor):
    """Pick the absolute best development epoch. Later epochs win exact ties."""
    if not history:
        raise ValueError("Training produced no development epoch records")
    for record in history:
        if record.get("split") != "dev":
            raise ValueError("Epoch history must contain development records only")
        value = record.get("metrics", {}).get(monitor)
        if value is None or not math.isfinite(value):
            raise ValueError(f"Development {monitor} is not finite")

    def rank(record):
        score = record["metrics"][monitor]
        if monitor == "loss":
            score = -score
        return (score, record["epoch"])

    return max(history, key=rank)


class DevelopmentLog:
    """Append one development report per epoch, then export the best epoch."""

    def __init__(self, run_dir, *, track, label_names, monitor, threshold=None):
        self.run_dir = Path(run_dir)
        self.track = track
        self.label_names = tuple(label_names)
        self.monitor = monitor
        self.threshold = threshold
        self.task = task_for_track(track)
        if monitor not in {self.task.primary_metric, "loss"}:
            raise ValueError(
                f"monitor must be '{self.task.primary_metric}' or 'loss' for this task"
            )
        self.history = []

    def record_epoch(
        self, *, epoch, targets, predictions, loss, global_step=None
    ):
        """Record development predictions for this epoch and print the report."""
        if not math.isfinite(loss):
            raise ValueError("Development loss must be finite")
        report = self.task.report(targets, predictions, self.label_names)
        report["metrics"]["loss"] = float(loss)
        report.update(
            schema_version=1,
            split="dev",
            epoch=float(epoch),
            global_step=int(epoch if global_step is None else global_step),
            monitor=self.monitor,
            direction="minimize" if self.monitor == "loss" else "maximize",
            track=self.track,
            threshold=self.threshold,
        )
        if not math.isfinite(report["metrics"][self.monitor]):
            raise ValueError(f"Development {self.monitor} is not finite")
        with (self.run_dir / "epoch_history.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps(report, allow_nan=False) + "\n")
        self.history.append(report)
        print(format_development_report(report), flush=True)
        return report

    def select_best(self):
        """Write the best development epoch without adding another history line."""
        chosen = dict(selected_development_record(self.history, self.monitor))
        (self.run_dir / "validation_report.json").write_text(
            json.dumps(chosen, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        metrics = {
            f"eval_{name}": value for name, value in chosen["metrics"].items()
        }
        (self.run_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(format_development_report(chosen, selected=True), flush=True)
        return chosen
