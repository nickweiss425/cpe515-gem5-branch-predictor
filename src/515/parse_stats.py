#!/usr/bin/env python3

import argparse
from pathlib import Path

METRICS = {
    "simInsts": "Instructions",
    "simTicks": "Ticks",
    "board.processor.cores.core.ipc": "IPC",
    "board.processor.cores.core.branchPred.lookups_0::total": "BP lookups",
    "board.processor.cores.core.branchPred.condPredicted": "Cond predicted",
    "board.processor.cores.core.branchPred.condIncorrect": "Cond incorrect",
    "board.processor.cores.core.branchPred.mispredicted_0::total": "Committed BP mispred",
    "board.processor.cores.core.branchPred.mispredictDueToPredictor_0::total": "Direction-predictor mispred",
    "board.processor.cores.core.branchPred.mispredictDueToBTBMiss_0::total": "BTB-miss mispred",
    "board.processor.cores.core.commit.branchMispredicts": "Commit branch mispred",
    "board.processor.cores.core.branchPred.BTBHitRatio": "BTB hit ratio",
}


def parse_stats_file(path: Path) -> dict[str, float]:
    stats = {}

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith("#") or line.startswith("---"):
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            name = parts[0]
            value_str = parts[1]

            try:
                value = float(value_str)
            except ValueError:
                continue

            stats[name] = value

    return stats


def fmt_number(value: float) -> str:
    if value is None:
        return "N/A"

    if abs(value) >= 1000:
        return f"{value:,.0f}"

    if value == int(value):
        return f"{int(value)}"

    return f"{value:.6f}"


def print_report(label: str, stats: dict[str, float]) -> None:
    print("=" * 60)
    print(f"Stats summary: {label}")
    print("=" * 60)

    for key, display_name in METRICS.items():
        value = stats.get(key)
        print(f"{display_name:30s}: {fmt_number(value)}")

    cond_pred = stats.get(
        "board.processor.cores.core.branchPred.condPredicted"
    )
    cond_wrong = stats.get(
        "board.processor.cores.core.branchPred.condIncorrect"
    )

    committed = stats.get(
        "board.processor.cores.core.branchPred.committed_0::total"
    )
    committed_wrong = stats.get(
        "board.processor.cores.core.branchPred.mispredicted_0::total"
    )

    print("-" * 60)

    if cond_pred and cond_wrong is not None:
        cond_rate = cond_wrong / cond_pred
        accuracy = 1.0 - cond_rate
        print(f"{'Conditional mispred rate':30s}: {cond_rate * 100:.3f}%")
        print(f"{'Conditional accuracy':30s}: {accuracy * 100:.3f}%")
    else:
        print(f"{'Conditional mispred rate':30s}: N/A")
        print(f"{'Conditional accuracy':30s}: N/A")

    if committed and committed_wrong is not None:
        committed_rate = committed_wrong / committed
        print(
            f"{'Committed BP mispred rate':30s}: {committed_rate * 100:.3f}%"
        )
    else:
        print(f"{'Committed BP mispred rate':30s}: N/A")

    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stats_files",
        nargs="+",
        help="Path(s) to gem5 stats.txt files",
    )
    args = parser.parse_args()

    for stats_path in args.stats_files:
        path = Path(stats_path)
        stats = parse_stats_file(path)
        print_report(str(path), stats)


if __name__ == "__main__":
    main()
