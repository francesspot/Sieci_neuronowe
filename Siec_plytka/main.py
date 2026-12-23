"""CLI entrypoint for Defense Tech Investment Intelligence."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import load_config
from src.exceptions import (
    DataAcquisitionError,
    MissingDataError,
    PipelineError,
)
from src.logging_setup import setup_logging
from src.pipeline import (
    PipelineStep,
    run_eda,
    run_full_sequence,
    run_step,
    run_train_only,
)


def build_parser() -> argparse.ArgumentParser:
    steps = [member.value for member in PipelineStep]
    parser = argparse.ArgumentParser(
        description=(
            "Defense Tech Investment Intelligence — modularny pipeline od pobrania danych "
            "po trening i ocenę modeli."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--all",
        action="store_true",
        help="Pełny przebieg: pobranie → czyszczenie/integracja → EDA → trening i ocena modeli.",
    )
    mode.add_argument(
        "--eda",
        action="store_true",
        help="Tylko analiza eksploracyjna (statystyki i wykresy).",
    )
    mode.add_argument(
        "--train",
        action="store_true",
        help="Tylko trening i ocena modeli.",
    )
    mode.add_argument(
        "--step",
        choices=steps,
        help=(
            "Pojedynczy etap szczegółowy (download, verify, clean, merge, stats, train, all)."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Ścieżka do config.yaml (domyślnie: config.yaml w katalogu projektu).",
    )
    return parser


def _resolve_mode_label(args: argparse.Namespace) -> str:
    if args.all:
        return "all"
    if args.eda:
        return "eda"
    if args.train:
        return "train"
    return str(args.step)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    has_mode = args.all or args.eda or args.train or args.step is not None
    if not has_mode:
        parser.print_help()
        return 2

    config = load_config(args.config)
    logger = setup_logging(config)
    mode_label = _resolve_mode_label(args)
    logger.info("Projekt: %s", config.name)
    logger.info("Uruchamiany tryb: %s", mode_label)

    try:
        if args.all:
            run_full_sequence(config)
        elif args.eda:
            run_eda(config)
        elif args.train:
            run_train_only(config)
        else:
            run_step(config, PipelineStep(args.step))
    except DataAcquisitionError as err:
        logger.error("%s", err)
        return err.exit_code
    except MissingDataError as err:
        logger.error("%s", err)
        for issue in err.issues:
            logger.error("  • %s", issue)
        return 1
    except PipelineError as err:
        logger.error("Błąd pipeline: %s", err)
        return 1
    except Exception as err:  # noqa: BLE001 — last-resort CLI guard
        logger.exception("Nieoczekiwany błąd: %s", err)
        return 1

    logger.info("Tryb '%s' zakończony powodzeniem.", mode_label)
    return 0


if __name__ == "__main__":
    sys.exit(main())