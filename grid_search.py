"""Sequential grid search using the standard trainer and its evaluator."""

import argparse
from itertools import product
import json
import logging
import math
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import train as trainer


PARAMETERS = ("CALIBRATION_WEIGHT", "DIVERSITY_WEIGHT", "LOCAL_WEIGHT", "MAX_LOCAL_WEIGHT")


class EarlyStop(Exception):
    """The current trial has exhausted its patience."""


def save_results(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_trial(config, output, overrides, trial, patience, persist):
    original_evaluate = trainer.evaluate
    epoch = 0  # The wrapper forces exactly one evaluation per epoch.

    def evaluate(*args, **kwargs):
        nonlocal epoch
        mean_map, protocols = original_evaluate(*args, **kwargs)
        epoch += 1
        if not math.isfinite(mean_map):
            raise ValueError(f"Non-finite mean mAP at epoch {epoch}")
        trial["last_evaluated_epoch"] = epoch
        if trial["best_mean_mAP"] is None or mean_map > trial["best_mean_mAP"]:
            trial.update(
                best_epoch=epoch,
                best_mean_mAP=mean_map,
                best_protocols={
                    name: {"mAP": metrics[0], "mINP": metrics[1], **metrics[2]}
                    for name, metrics in protocols.items()
                },
                best_retrieval="mixed" if args[0].EVIDENCE.ENABLED and not kwargs.get("global_only") else "global",
            )
        persist()
        if epoch - trial["best_epoch"] >= patience:
            raise EarlyStop
        return mean_map, protocols

    argv = ["train.py", "--config_file", str(config), *overrides]
    for name, value in trial["parameters"].items():
        argv.extend((f"EVIDENCE.{name}", repr(value)))
    argv.extend(("TEST.EVAL_PERIOD", "1", "OUTPUT_DIR", str(output)))
    try:
        with patch.object(trainer, "evaluate", evaluate), patch.object(sys, "argv", argv):
            trainer.main()
        trial["status"] = "completed"
    except EarlyStop:
        trial["status"] = "early_stopped"
    except KeyboardInterrupt:
        trial["status"] = "interrupted"
        raise
    except SystemExit as error:
        trial.update(status="failed", error=f"Trainer exited with status {error.code}")
        raise
    except Exception as error:
        trial.update(status="failed", error=str(error))
        raise
    finally:
        persist()
        for handler in list(logging.getLogger().handlers):
            logging.getLogger().removeHandler(handler)
            handler.close()


def main():
    parser = argparse.ArgumentParser(
        description="Grid search for CommonEvidence on one dataset configuration",
        epilog="Optional trainer overrides follow --, e.g. -- SOLVER.MAX_EPOCHS 50.",
    )
    parser.add_argument("--config_file", type=Path, default=trainer.DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, help="New directory for results, logs and shared weights")
    parser.add_argument("--patience", type=int, default=10)
    for name in PARAMETERS:
        parser.add_argument("--" + name.lower().replace("_", "-"), type=float, nargs="+", required=True)
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    overrides = args.overrides[1:] if args.overrides[:1] == ["--"] else args.overrides
    if args.patience < 1 or len(overrides) % 2:
        parser.error("Patience must be positive and trainer overrides must be KEY VALUE pairs")
    config = args.config_file.resolve()
    if not config.is_file():
        parser.error(f"Configuration does not exist: {config}")
    lists = []
    for name in PARAMETERS:
        values = getattr(args, name.lower())
        if any(not math.isfinite(v) or v < 0 or (name == "MAX_LOCAL_WEIGHT" and v > 1) for v in values):
            parser.error(f"Invalid search values for {name}: {values}")
        lists.append(list(dict.fromkeys(values)))

    with trainer.DEFAULT_CONFIG.open() as handle:
        cfg = trainer.CfgNode.load_cfg(handle)
    cfg.merge_from_file(str(config))
    cfg.merge_from_list(overrides)
    if not cfg.EVIDENCE.ENABLED or cfg.EVIDENCE.USE_FUSED_TRIPLET:
        parser.error("Searching these four weights requires EVIDENCE.ENABLED True and USE_FUSED_TRIPLET False")
    if cfg.SOLVER.MAX_EPOCHS < 1:
        parser.error("SOLVER.MAX_EPOCHS must be positive")

    if args.output_dir is None:
        parent = trainer.ROOT / "outputs"
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=f"{cfg.DATASETS.NAME}_grid_", dir=parent))
    else:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.error(f"Choose an empty output directory: {output}")
    report = {"dataset": cfg.DATASETS.NAME, "config_file": str(config), "overrides": overrides,
              "patience": args.patience, "trials": []}
    path = output / "grid_results.json"

    def persist():
        save_results(path, report)

    print(f"Grid results: {path}", flush=True)
    for number, values in enumerate(product(*lists), 1):
        trial = {
            "trial": number, "parameters": dict(zip(PARAMETERS, values)),
            "status": "running", "last_evaluated_epoch": 0,
            "best_epoch": None, "best_mean_mAP": None, "best_protocols": {},
        }
        report["trials"].append(trial)
        persist()
        print(f"Trial {number}: {trial['parameters']}", flush=True)
        run_trial(config, output, overrides, trial, args.patience, persist)
        print(f"Trial {number}: {trial['status']}, best epoch={trial['best_epoch']}, "
              f"mean_mAP={trial['best_mean_mAP']:.6f}", flush=True)


if __name__ == "__main__":
    main()
