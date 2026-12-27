"""Pipeline entry point.

Usage:
    python -m uv run python scripts/run_pipeline.py --stage acquire
"""

from __future__ import annotations

import argparse
import logging
import sys

STAGES = [
    "acquire",
    "features",
    "prep",
    "fs",
    "cluster",
    "classify",
    "site",
    "evaluate",
    "figures",
    "orange",
    "report",
]


def run_stage(stage: str, force: bool) -> None:
    if stage == "acquire":
        from evcs import acquire

        acquire.run(force=force)
    elif stage == "features":
        from evcs import features

        features.run(force=force)
    elif stage == "prep":
        from evcs import preprocessing

        preprocessing.run(force=force)
    elif stage == "fs":
        from evcs import feature_selection

        feature_selection.run(force=force)
    elif stage == "cluster":
        from evcs import clustering

        clustering.run(force=force)
    elif stage == "classify":
        from evcs import classification

        classification.run(force=force)
    elif stage == "site":
        from evcs import siting

        siting.run(force=force)
    elif stage == "evaluate":
        from evcs import evaluate

        evaluate.run(force=force)
    elif stage == "figures":
        from evcs import viz

        viz.run(force=force)
    elif stage == "orange":
        from evcs import orange_export

        orange_export.run(force=force)
    elif stage == "report":
        from evcs import report

        report.run(force=force)
    else:
        raise NotImplementedError(f"Stage '{stage}' is not implemented yet.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=STAGES + ["all"])
    parser.add_argument(
        "--force", action="store_true", help="re-download / recompute cached outputs"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    stages = STAGES if args.stage == "all" else [args.stage]
    for stage in stages:
        logging.getLogger("pipeline").info("=== stage: %s ===", stage)
        run_stage(stage, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
