"""Structured experiment logging to JSON for cross-run comparison.

Each run is saved as a single JSON file with a standard schema that includes
run metadata (name, timestamp, duration, config parameters) alongside the
per-generation fitness stats.  This makes it easy to load and compare results
from runs that used different hyperparameters.

Schema::

    {
        "experiment_name": "baseline_run",
        "timestamp": "2026-03-10 14:05:22",
        "duration_s": 312.4,
        "config": {
            "population_size": 10,
            "n_generations": 50,
            "mu": 5,
            "lambda_": 5,
            "mutation_sigma": 0.3,
            "crossover_prob": 0.5,
            "tournament_size": 3,
            "fitness_weights": {
                "w_proximity": 1.0,
                "w_touch": 5.0,
                "w_ball_vel": 2.0,
                "w_goal": 10.0
            }
        },
        "final_best_fitness": 157432.1,
        "n_generations_run": 50,
        "best_genome_path": "experiments/runs/best_genome_20260310_140522.npy",
        "generations": [
            {"generation": 1, "best": 69000.0, "avg": 45000.0, "worst": 12000.0},
            ...
        ]
    }

Usage::

    from src.logger import ExperimentLogger, compare_logs

    logger = ExperimentLogger("my_run", config_dict, runs_dir=Path("experiments/runs"))
    for gen, best, avg, worst in ...:
        logger.log_generation(gen, best, avg, worst)
    log_path = logger.save(best_fitness=157432.1, best_genome_path="genome.npy")

    # Later: compare multiple runs
    compare_logs(["experiments/runs/run1.json", "experiments/runs/run2.json"])
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List


class ExperimentLogger:
    """Records per-generation fitness stats and run metadata, saves to JSON.

    Args:
        experiment_name: Short identifier for this run (used in filename + JSON).
        config: Dict of hyperparameter values for this run.  Should include at
                minimum the keys used by ``run_evolution()``.
        runs_dir: Directory where the JSON log will be written.
    """

    def __init__(self, experiment_name: str, config: dict, runs_dir: Path) -> None:
        self.experiment_name = experiment_name
        self.config = config
        self.runs_dir = Path(runs_dir)
        self._start_time = time.time()
        self._timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        self._file_timestamp = time.strftime("%Y%m%d_%H%M%S")
        self._generations: List[dict] = []

    def log_generation(self, generation: int, best: float, avg: float, worst: float) -> None:
        """Append one generation's fitness stats.

        Args:
            generation: Generation index (1-based).
            best: Best (maximum) fitness in the population this generation.
            avg: Average fitness in the population this generation.
            worst: Worst (minimum) fitness in the population this generation.
        """
        self._generations.append(
            {"generation": generation, "best": best, "avg": avg, "worst": worst}
        )

    def save(
        self,
        best_fitness: float,
        best_genome_path: str | Path | None = None,
    ) -> Path:
        """Serialise all logged data to a JSON file and return the path.

        Args:
            best_fitness: Final best fitness value (used as a top-level summary field).
            best_genome_path: Optional path to the saved best-genome .npy file.

        Returns:
            Path to the written JSON log file.
        """
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.runs_dir / f"{self.experiment_name}_{self._file_timestamp}.json"

        data = {
            "experiment_name": self.experiment_name,
            "timestamp": self._timestamp,
            "duration_s": round(time.time() - self._start_time, 2),
            "config": self.config,
            "final_best_fitness": best_fitness,
            "n_generations_run": len(self._generations),
            "best_genome_path": str(best_genome_path) if best_genome_path else None,
            "generations": self._generations,
        }

        with open(log_path, "w") as f:
            json.dump(data, f, indent=2)

        return log_path


# ---------------------------------------------------------------------------
# Utilities for loading and comparing logs
# ---------------------------------------------------------------------------


def load_log(path: str | Path) -> dict:
    """Load a structured experiment JSON log from disk.

    Args:
        path: Path to a JSON log file written by ExperimentLogger.

    Returns:
        The parsed log dict.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file does not contain a valid experiment log.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Log file not found: {path}")
    with open(path) as f:
        data = json.load(f)
    if "generations" not in data:
        raise ValueError(
            f"{path} does not look like a structured experiment log "
            "(missing 'generations' key). Legacy JSON files are not supported."
        )
    return data


def compare_logs(paths: List[str | Path]) -> None:
    """Print a comparison table for multiple experiment JSON logs.

    Loads each log and prints a summary row showing experiment name,
    timestamp, key config parameters, generation-1 best fitness, final best
    fitness, absolute improvement, and wall-clock duration.

    Args:
        paths: List of paths to JSON log files written by ExperimentLogger.
    """
    logs = []
    for p in paths:
        try:
            logs.append((Path(p), load_log(p)))
        except (FileNotFoundError, ValueError) as exc:
            print(f"  [skip] {p}: {exc}")

    if not logs:
        print("No valid experiment logs to compare.")
        return

    # ------------------------------------------------------------------
    # Determine which config keys appear in at least one log (for columns)
    # ------------------------------------------------------------------
    all_config_keys: list[str] = []
    for _, log in logs:
        for k in log.get("config", {}):
            if k not in all_config_keys and k != "fitness_weights":
                all_config_keys.append(k)

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    col_name = 24
    col_ts = 20
    col_fit = 12

    print()
    print("=" * (col_name + col_ts + col_fit * 4 + 10))
    header = (
        f"{'Experiment':<{col_name}}  "
        f"{'Timestamp':<{col_ts}}  "
        f"{'Gen-1 Best':>{col_fit}}  "
        f"{'Final Best':>{col_fit}}  "
        f"{'Improvement':>{col_fit}}  "
        f"{'Duration(s)':>{col_fit}}"
    )
    print(header)
    print("-" * (col_name + col_ts + col_fit * 4 + 10))

    for _, log in logs:
        name = log.get("experiment_name", "?")[:col_name]
        ts = log.get("timestamp", "?")[:col_ts]
        gens = log.get("generations", [])
        gen1_best = gens[0]["best"] if gens else float("nan")
        final_best = log.get("final_best_fitness", float("nan"))
        improvement = final_best - gen1_best
        duration = log.get("duration_s", float("nan"))

        print(
            f"{name:<{col_name}}  "
            f"{ts:<{col_ts}}  "
            f"{gen1_best:>{col_fit},.1f}  "
            f"{final_best:>{col_fit},.1f}  "
            f"{improvement:>+{col_fit},.1f}  "
            f"{duration:>{col_fit}.1f}"
        )

    print("=" * (col_name + col_ts + col_fit * 4 + 10))

    # ------------------------------------------------------------------
    # Config diff table (only if more than one log)
    # ------------------------------------------------------------------
    if len(logs) > 1 and all_config_keys:
        print()
        print("Config parameters:")
        print("-" * (col_name + len(all_config_keys) * 14))
        key_header = f"{'Experiment':<{col_name}}" + "".join(
            f"  {k[:12]:>12}" for k in all_config_keys
        )
        print(key_header)
        print("-" * (col_name + len(all_config_keys) * 14))
        for _, log in logs:
            name = log.get("experiment_name", "?")[:col_name]
            cfg = log.get("config", {})
            row = f"{name:<{col_name}}"
            for k in all_config_keys:
                val = cfg.get(k, "—")
                row += f"  {str(val)[:12]:>12}"
            print(row)
        print("-" * (col_name + len(all_config_keys) * 14))
