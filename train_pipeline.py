import argparse

from pipeline.run_manager import orchestrate_runs


def parse_args() -> argparse.Namespace:
    """CLI entrypoint: accept high-level run options and defer execution to run_manager."""
    parser = argparse.ArgumentParser(
        description="Front door for running dynamic CNN experiments (delegates to pipeline.run_manager)."
    )
    parser.add_argument(
        "--mode",
        choices=["random", "file", "all"],
        default="random",
        help="random: sample architectures; file/all: read params from the provided file.",
    )
    parser.add_argument(
        "--params-file",
        type=str,
        default=None,
        help="Path to a params JSON/TXT file. Defaults to pipeline/default_run_params.txt if omitted.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a previously recorded sequence in pipeline/present_run_params.txt.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Specific checkpoint path to resume the current run (overrides present_run_params).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    # Parse top-level CLI arguments here to keep run_manager focused on orchestration logic.
    args = parse_args()

    # Hand off to the orchestrator; run_manager handles dataset prep, arch sampling, and training.
    orchestrate_runs(
        mode=args.mode,
        params_file=args.params_file,
        resume_sequence=args.resume,
        checkpoint_path=args.checkpoint,
    )
