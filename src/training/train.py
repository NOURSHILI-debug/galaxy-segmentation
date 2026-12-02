"""D7 training entrypoint placeholder.

This module is intentionally non-executing in D7.  The training engine is
implemented and tested, but D8 pilot/real training has not been launched.
Use `src.training.engine.TrainingEngine` with explicit, validated config.
"""

from __future__ import annotations


def main() -> None:
    raise RuntimeError(
        "D7 implemented the training infrastructure only. "
        "Do not launch real training before D8 prerequisites are satisfied: "
        "explicit 5-band/3-channel input decision, training-only class weights "
        "provenance, and approved pilot-training protocol."
    )


if __name__ == "__main__":
    main()
