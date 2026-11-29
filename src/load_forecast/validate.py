"""Validate the task data and frozen evaluation window before scoring."""

from .config import load_config
from .holdout import verify_holdout
from .train import prepare_backtest


def main() -> None:
    config = load_config()
    df, _, validation, holdout, stream = prepare_backtest(config)
    fingerprint = verify_holdout(config, df, holdout)
    if len(validation) != 104 or len(holdout) != 52 or len(stream) != 25:
        raise ValueError(
            "Unexpected chronological split sizes: "
            f"{len(validation)} validation, {len(holdout)} holdout, {len(stream)} stream"
        )
    print(
        f"Validated data and splits: {len(validation)} validation, "
        f"{len(holdout)} holdout, {len(stream)} monitoring weeks"
    )
    print(f"Holdout SHA-256: {fingerprint}")


if __name__ == "__main__":
    main()
