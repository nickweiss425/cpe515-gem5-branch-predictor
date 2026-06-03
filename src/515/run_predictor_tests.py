#!/usr/bin/env python3
"""
Run Embench workloads through gem5 SE mode for branch predictor experiments.

This rebuilt runner can also write a known-working gem5 config script. The config
uses an unconditional main() call because gem5 config scripts are not always run
with __name__ == "__main__".
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DEFAULT_GEM5_BINARY = Path.home() / "CPE515/gem5/build/X86/gem5.opt"
DEFAULT_CONFIG_SCRIPT = ROOT / "benchmark_test_working.py"
DEFAULT_EMBENCH_ROOT = Path.home() / "CPE515/disk-images/embench-iot"
DEFAULT_RESULTS_DIR = ROOT / "results_embench"

DEFAULT_PREDICTORS = [
    "default",
    "gshare",
    "local",
    "tournament",
    "bimode",
    "hybrid",
]

DEFAULT_BENCHMARKS = [
    "crc32",
    "huffbench",
    "slre",
    "aha-mont64",
    "matmult-int",
]

WORKING_CONFIG_SCRIPT = r"""#!/usr/bin/env python3

import argparse
import os

import m5
from m5.objects import (
    BranchPredictor,
    GshareBP,
    HybridPerceptronBP,
    LocalBP,
    TournamentBP,
    BiModeBP,
)
from m5.util import fatal

from gem5.components.boards.simple_board import SimpleBoard
from gem5.components.cachehierarchies.classic.private_l1_private_l2_cache_hierarchy import (
    PrivateL1PrivateL2CacheHierarchy,
)
from gem5.components.memory import DualChannelDDR4_2400
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import FileResource
from gem5.simulate.simulator import Simulator


SUPPORTED_PREDICTORS = [
    "default",
    "gshare",
    "local",
    "tournament",
    "bimode",
    "hybrid",
]


def make_branch_predictor(name: str):
    if name == "default":
        return BranchPredictor(
            conditionalBranchPred=HybridPerceptronBP(
                globalPerceptronTableSize=1024,
                globalHistoryLength=8,
                localHistoryTableSize=1024,
                localPerceptronTableSize=1024,
                localHistoryLength=8,
                weightBits=8,
                trainThreshold=16,
            )
        )

    if name == "gshare":
        return GshareBP()

    if name == "local":
        return BranchPredictor(conditionalBranchPred=LocalBP())

    if name == "tournament":
        return BranchPredictor(conditionalBranchPred=TournamentBP())

    if name == "bimode":
        return BranchPredictor(conditionalBranchPred=BiModeBP())

    if name == "hybrid":
        return BranchPredictor(
            conditionalBranchPred=HybridPerceptronBP(
                globalPerceptronTableSize=1024,
                globalHistoryLength=8,
                localHistoryTableSize=1024,
                localPerceptronTableSize=1024,
                localHistoryLength=8,
                weightBits=8,
                trainThreshold=16,
            )
        )

    raise ValueError(f"Unknown predictor: {name}")


def assign_branch_predictor(processor, predictor_name: str) -> None:
    for i, core in enumerate(processor.get_cores()):
        bp = make_branch_predictor(predictor_name)

        if not hasattr(core, "core"):
            fatal(f"Expected stdlib core wrapper with .core field, got {type(core)}")

        print(f"Assigning predictor '{predictor_name}' to core {i}", flush=True)
        print(f"Actual CPU SimObject type: {type(core.core)}", flush=True)
        core.core.branchPred = bp


def parse_args():
    parser = argparse.ArgumentParser(
        description="SE-mode gem5 branch predictor experiment config."
    )

    parser.add_argument("--binary", required=True, help="Path to the SE-mode executable.")
    parser.add_argument("--predictor", choices=SUPPORTED_PREDICTORS, default="default")
    parser.add_argument("--num-cores", type=int, default=1)
    parser.add_argument("--clk-freq", default="3GHz")
    parser.add_argument("--mem-size", default="3GiB")
    parser.add_argument("--l1d-size", default="32KiB")
    parser.add_argument("--l1i-size", default="32KiB")
    parser.add_argument("--l2-size", default="256KiB")

    # Compatibility arguments for old runners. They are accepted but ignored.
    parser.add_argument("--board", default="x86")
    parser.add_argument("--test", default="se")
    parser.add_argument("--benchmark", default=None)
    parser.add_argument("--size", default=None)
    parser.add_argument("--image", default=None)
    parser.add_argument("--partition", default=None)
    parser.add_argument("--kernel", default=None)
    parser.add_argument("--command", default="")

    return parser.parse_args()


def validate_args(args):
    if args.board != "x86":
        fatal("This SE-only config supports x86 only.")

    if args.test not in ("se", "embench"):
        fatal("This SE-only config supports only --test se or --test embench.")

    if not os.path.exists(args.binary):
        fatal(f"SE binary not found: {args.binary}")

    if args.predictor not in SUPPORTED_PREDICTORS:
        fatal(f"Unsupported predictor: {args.predictor}")


def main():
    print("ENTERED benchmark_test_working.py main()", flush=True)

    args = parse_args()
    validate_args(args)

    print("gem5 SE-mode branch predictor config", flush=True)
    print(f"Binary: {args.binary}", flush=True)
    print(f"Predictor: {args.predictor}", flush=True)
    print(f"Num cores: {args.num_cores}", flush=True)

    processor = SimpleProcessor(
        cpu_type=CPUTypes.O3,
        isa=ISA.X86,
        num_cores=args.num_cores,
    )
    assign_branch_predictor(processor, args.predictor)

    cache_hierarchy = PrivateL1PrivateL2CacheHierarchy(
        l1d_size=args.l1d_size,
        l1i_size=args.l1i_size,
        l2_size=args.l2_size,
    )

    memory = DualChannelDDR4_2400(size=args.mem_size)

    board = SimpleBoard(
        clk_freq=args.clk_freq,
        processor=processor,
        memory=memory,
        cache_hierarchy=cache_hierarchy,
    )

    abs_binary = os.path.abspath(args.binary)
    print(f"Setting SE workload: {abs_binary}", flush=True)
    board.set_se_binary_workload(binary=FileResource(local_path=abs_binary))

    simulator = Simulator(board=board)

    print("Starting simulation", flush=True)
    exit_event = simulator.run()
    print(f"Exit event: {exit_event}", flush=True)

    # Force a final stat dump. Do not reset here; this preserves full-run stats.
    m5.stats.dump()
    print("Dumped stats", flush=True)


# Important: gem5 may not execute config scripts with __name__ == "__main__".
# Use an unconditional call so this file always runs when gem5 loads it.
main()
"""


def normalize_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_stats_file(stats_path: Path) -> dict[str, float]:
    stats: dict[str, float] = {}

    if not stats_path.exists() or stats_path.stat().st_size == 0:
        return stats

    with stats_path.open("r", encoding="utf-8", errors="ignore") as file:
        for line in file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split()
            if len(parts) < 2:
                continue

            key = parts[0]
            raw_value = parts[1]

            try:
                stats[key] = float(raw_value)
            except ValueError:
                continue

    return stats


def stat_sum_by_suffix(
    stats: dict[str, float], *suffixes: str
) -> float | None:
    for suffix in suffixes:
        if suffix in stats:
            return stats[suffix]

    for suffix in suffixes:
        matches = [
            value for key, value in stats.items() if key.endswith(suffix)
        ]
        if matches:
            return sum(matches)

    return None


def resolve_embench_binary(embench_root: Path, benchmark: str) -> Path:
    return embench_root / "bd" / "src" / benchmark / benchmark


def write_working_config_script(path: Path, overwrite: bool = False) -> Path:
    path = path.resolve()
    if path.exists() and not overwrite:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(WORKING_CONFIG_SCRIPT, encoding="utf-8")
    path.chmod(0o755)
    return path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sweep gem5 branch predictors over Embench SE-mode workloads."
    )

    parser.add_argument(
        "--gem5-binary",
        default=str(DEFAULT_GEM5_BINARY),
        help="Path to gem5.opt.",
    )
    parser.add_argument(
        "--config-script",
        default=str(DEFAULT_CONFIG_SCRIPT),
        help="Path to the gem5 SE config script. By default this runner writes and uses benchmark_test_working.py.",
    )
    parser.add_argument(
        "--embench-root",
        default=str(DEFAULT_EMBENCH_ROOT),
        help="Path to the Embench root directory.",
    )
    parser.add_argument(
        "--benchmarks",
        default=",".join(DEFAULT_BENCHMARKS),
        help="Comma-separated Embench benchmark names.",
    )
    parser.add_argument(
        "--predictors",
        default=",".join(DEFAULT_PREDICTORS),
        help="Comma-separated predictor names.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_RESULTS_DIR),
        help="Output directory for gem5 runs and summary files.",
    )
    parser.add_argument(
        "--num-cores",
        type=int,
        default=1,
        help="Number of simulated CPU cores.",
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of gem5 runs to execute concurrently.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=0,
        help="Per-run timeout in seconds. 0 means no timeout.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip runs when non-empty stats.txt already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without running gem5.",
    )
    parser.add_argument(
        "--no-re",
        action="store_true",
        help="Do not pass gem5 -re. By default -re is used so run.log captures Python config output.",
    )
    parser.add_argument(
        "--write-config-only",
        action="store_true",
        help="Write the working config script, print its path, and exit.",
    )
    parser.add_argument(
        "--overwrite-config",
        action="store_true",
        help="Overwrite --config-script with the known-working embedded config script.",
    )

    return parser.parse_args()


def ensure_file_exists(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def make_run_spec(output_dir: Path, predictor: str, benchmark: str) -> dict:
    run_dir = output_dir / predictor / benchmark
    return {
        "predictor": predictor,
        "benchmark": benchmark,
        "run_dir": run_dir,
        "log_path": run_dir / "run.log",
        "stats_path": run_dir / "stats.txt",
        "config_path": run_dir / "config.ini",
        "return_code": None,
        "elapsed_sec": None,
        "error": "",
    }


def build_command(run_spec: dict, args) -> list[str]:
    binary = resolve_embench_binary(
        Path(args.embench_root).resolve(), run_spec["benchmark"]
    )

    command = [str(Path(args.gem5_binary).resolve())]
    if not args.no_re:
        command.append("-re")

    command.extend(
        [
            "-d",
            str(run_spec["run_dir"]),
            str(Path(args.config_script).resolve()),
            "--test",
            "se",
            "--predictor",
            run_spec["predictor"],
            "--binary",
            str(binary),
            "--num-cores",
            str(args.num_cores),
        ]
    )

    return command


def validate_inputs(args) -> None:
    gem5_binary = Path(args.gem5_binary).resolve()
    config_script = Path(args.config_script).resolve()
    embench_root = Path(args.embench_root).resolve()

    ensure_file_exists(gem5_binary, "gem5 binary")
    ensure_file_exists(config_script, "config script")
    ensure_file_exists(embench_root, "Embench root")

    predictors = normalize_list(args.predictors)
    allowed_predictors = set(DEFAULT_PREDICTORS)
    bad_predictors = [p for p in predictors if p not in allowed_predictors]
    if bad_predictors:
        raise ValueError(
            f"Unsupported predictors: {', '.join(bad_predictors)}"
        )

    for benchmark in normalize_list(args.benchmarks):
        binary = resolve_embench_binary(embench_root, benchmark)
        ensure_file_exists(binary, f"Embench binary for {benchmark}")


def run_simulation(run_spec: dict, args) -> dict:
    run_spec["run_dir"].mkdir(parents=True, exist_ok=True)

    if (
        args.resume
        and run_spec["stats_path"].exists()
        and run_spec["stats_path"].stat().st_size > 0
    ):
        run_spec["return_code"] = 0
        run_spec["elapsed_sec"] = 0.0
        run_spec["error"] = "resumed existing non-empty stats.txt"
        return run_spec

    command = build_command(run_spec, args)

    if args.dry_run:
        print(" ".join(command))
        run_spec["return_code"] = 0
        run_spec["elapsed_sec"] = 0.0
        return run_spec

    start = time.time()

    with run_spec["log_path"].open("w", encoding="utf-8") as log_file:
        log_file.write("Command: " + " ".join(command) + "\n")
        log_file.write("Start: " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        log_file.flush()

        try:
            completed = subprocess.run(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=args.timeout if args.timeout > 0 else None,
                cwd=str(Path(args.config_script).resolve().parent),
            )
            run_spec["return_code"] = completed.returncode
        except subprocess.TimeoutExpired as exc:
            run_spec["return_code"] = -1
            run_spec["error"] = f"Timeout after {args.timeout} seconds: {exc}"
            log_file.write(run_spec["error"] + "\n")
        except Exception as exc:
            run_spec["return_code"] = -1
            run_spec["error"] = str(exc)
            log_file.write("ERROR: " + run_spec["error"] + "\n")

    run_spec["elapsed_sec"] = time.time() - start

    if run_spec["return_code"] == 0:
        if not run_spec["stats_path"].exists():
            run_spec["error"] = "gem5 returned 0 but stats.txt is missing"
        elif run_spec["stats_path"].stat().st_size == 0:
            run_spec["error"] = "gem5 returned 0 but stats.txt is empty"
        elif not run_spec["config_path"].exists():
            run_spec["error"] = (
                "gem5 returned 0 and stats.txt exists, but config.ini is missing"
            )

    return run_spec


def parse_run_stats(run_spec: dict) -> dict:
    stats_path = run_spec["stats_path"]

    if not stats_path.exists():
        return {
            **run_spec,
            "parsed": False,
            "accuracy": None,
            "mispredict_rate": None,
            "ipc": None,
            "cpi": None,
            "sim_insts": None,
            "sim_ticks": None,
            "cond_predicted": None,
            "cond_incorrect": None,
            "committed_branches": None,
            "mispredicted_branches": None,
            "error": run_spec.get("error") or "stats.txt missing",
        }

    stats = parse_stats_file(stats_path)
    if not stats:
        return {
            **run_spec,
            "parsed": False,
            "accuracy": None,
            "mispredict_rate": None,
            "ipc": None,
            "cpi": None,
            "sim_insts": None,
            "sim_ticks": None,
            "cond_predicted": None,
            "cond_incorrect": None,
            "committed_branches": None,
            "mispredicted_branches": None,
            "error": run_spec.get("error") or "stats.txt empty or unparseable",
        }

    cond_predicted = stat_sum_by_suffix(
        stats, "branchPred.condPredicted", "condPredicted"
    )
    cond_incorrect = stat_sum_by_suffix(
        stats, "branchPred.condIncorrect", "condIncorrect"
    )
    committed_branches = stat_sum_by_suffix(
        stats, "branchPred.committed_0::total", "committed_0::total"
    )
    mispredicted_branches = stat_sum_by_suffix(
        stats, "branchPred.mispredicted_0::total", "mispredicted_0::total"
    )
    ipc = stat_sum_by_suffix(stats, "core.ipc", "cpu.ipc", "ipc")
    cpi = stat_sum_by_suffix(stats, "core.cpi", "cpu.cpi", "cpi")
    sim_insts = stat_sum_by_suffix(stats, "simInsts")
    sim_ticks = stat_sum_by_suffix(stats, "simTicks")

    accuracy = None
    mispredict_rate = None

    if (
        cond_predicted is not None
        and cond_incorrect is not None
        and cond_predicted != 0
    ):
        mispredict_rate = cond_incorrect / cond_predicted
        accuracy = 1.0 - mispredict_rate
    elif (
        committed_branches is not None
        and mispredicted_branches is not None
        and committed_branches != 0
    ):
        mispredict_rate = mispredicted_branches / committed_branches
        accuracy = 1.0 - mispredict_rate

    return {
        **run_spec,
        "parsed": True,
        "accuracy": accuracy,
        "mispredict_rate": mispredict_rate,
        "ipc": ipc,
        "cpi": cpi,
        "sim_insts": sim_insts,
        "sim_ticks": sim_ticks,
        "cond_predicted": cond_predicted,
        "cond_incorrect": cond_incorrect,
        "committed_branches": committed_branches,
        "mispredicted_branches": mispredicted_branches,
        "error": run_spec.get("error", ""),
    }


def aggregate_results(
    run_specs: list[dict], output_dir: Path
) -> tuple[list[dict], Path, Path]:
    results = [parse_run_stats(spec) for spec in run_specs]

    csv_path = output_dir / "results.csv"
    json_path = output_dir / "results.json"

    headers = [
        "predictor",
        "benchmark",
        "return_code",
        "elapsed_sec",
        "parsed",
        "accuracy",
        "mispredict_rate",
        "ipc",
        "cpi",
        "sim_insts",
        "sim_ticks",
        "cond_predicted",
        "cond_incorrect",
        "committed_branches",
        "mispredicted_branches",
        "stats_path",
        "log_path",
        "error",
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=headers)
        writer.writeheader()

        for entry in results:
            writer.writerow(
                {
                    "predictor": entry["predictor"],
                    "benchmark": entry["benchmark"],
                    "return_code": entry.get("return_code", ""),
                    "elapsed_sec": (
                        f"{entry['elapsed_sec']:.3f}"
                        if entry.get("elapsed_sec") is not None
                        else ""
                    ),
                    "parsed": entry.get("parsed", False),
                    "accuracy": (
                        f"{entry['accuracy']:.6f}"
                        if entry.get("accuracy") is not None
                        else ""
                    ),
                    "mispredict_rate": (
                        f"{entry['mispredict_rate']:.6f}"
                        if entry.get("mispredict_rate") is not None
                        else ""
                    ),
                    "ipc": (
                        f"{entry['ipc']:.6f}"
                        if entry.get("ipc") is not None
                        else ""
                    ),
                    "cpi": (
                        f"{entry['cpi']:.6f}"
                        if entry.get("cpi") is not None
                        else ""
                    ),
                    "sim_insts": (
                        f"{entry['sim_insts']:.0f}"
                        if entry.get("sim_insts") is not None
                        else ""
                    ),
                    "sim_ticks": (
                        f"{entry['sim_ticks']:.0f}"
                        if entry.get("sim_ticks") is not None
                        else ""
                    ),
                    "cond_predicted": (
                        f"{entry['cond_predicted']:.0f}"
                        if entry.get("cond_predicted") is not None
                        else ""
                    ),
                    "cond_incorrect": (
                        f"{entry['cond_incorrect']:.0f}"
                        if entry.get("cond_incorrect") is not None
                        else ""
                    ),
                    "committed_branches": (
                        f"{entry['committed_branches']:.0f}"
                        if entry.get("committed_branches") is not None
                        else ""
                    ),
                    "mispredicted_branches": (
                        f"{entry['mispredicted_branches']:.0f}"
                        if entry.get("mispredicted_branches") is not None
                        else ""
                    ),
                    "stats_path": str(entry["stats_path"]),
                    "log_path": str(entry["log_path"]),
                    "error": entry.get("error", ""),
                }
            )

    with json_path.open("w", encoding="utf-8") as json_file:
        json.dump(results, json_file, indent=2, default=str)

    return results, csv_path, json_path


def summarize_results(results: list[dict], output_dir: Path) -> Path:
    summary_path = output_dir / "summary.txt"

    successful = [
        result
        for result in results
        if result.get("return_code") == 0
        and result.get("accuracy") is not None
    ]

    by_predictor: dict[str, list[float]] = {}
    by_benchmark: dict[str, dict[str, float]] = {}

    for result in successful:
        predictor = result["predictor"]
        benchmark = result["benchmark"]
        accuracy = result["accuracy"]
        by_predictor.setdefault(predictor, []).append(accuracy)
        by_benchmark.setdefault(benchmark, {})[predictor] = accuracy

    def avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    with summary_path.open("w", encoding="utf-8") as file:
        file.write("EMBENCH BRANCH PREDICTOR SWEEP SUMMARY\n")
        file.write("======================================\n\n")
        file.write(f"Total runs: {len(results)}\n")
        file.write(
            f"Successful runs with parsed accuracy: {len(successful)}\n"
        )
        file.write(
            f"Failed or unparsed runs: {len(results) - len(successful)}\n\n"
        )

        file.write("AVERAGE ACCURACY BY PREDICTOR\n")
        file.write("-----------------------------\n")
        ranking = sorted(
            (
                (predictor, avg(values))
                for predictor, values in by_predictor.items()
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        for predictor, value in ranking:
            file.write(f"{predictor:<16s} {value * 100:.3f}%\n")

        file.write("\nBEST PREDICTOR PER BENCHMARK\n")
        file.write("----------------------------\n")
        for benchmark, predictor_map in sorted(by_benchmark.items()):
            best_predictor, best_accuracy = max(
                predictor_map.items(), key=lambda item: item[1]
            )
            file.write(
                f"{benchmark:<16s} {best_predictor:<16s} {best_accuracy * 100:.3f}%\n"
            )

        failures = [
            r
            for r in results
            if r.get("return_code") != 0 or r.get("accuracy") is None
        ]
        if failures:
            file.write("\nRUNS NEEDING ATTENTION\n")
            file.write("----------------------\n")
            for result in failures:
                file.write(
                    f"{result['predictor']:<16s} {result['benchmark']:<16s} "
                    f"rc={result.get('return_code')} error={result.get('error', '')}\n"
                )
                file.write(f"  log: {result['log_path']}\n")
                file.write(f"  stats: {result['stats_path']}\n")

        if not successful:
            file.write("\nNo successful parsed results were found.\n")
            file.write("Try one small run first:\n")
            file.write(
                "  python3 run_predictor_tests_rebuilt.py --benchmarks crc32 --predictors default --overwrite-config\n"
            )
            file.write("Then inspect:\n")
            file.write("  cat results_embench/default/crc32/run.log\n")
            file.write(
                "  grep -i 'branch' results_embench/default/crc32/stats.txt\n"
            )

    return summary_path


def run_all(args):
    config_script = write_working_config_script(
        Path(args.config_script), overwrite=args.overwrite_config
    )
    args.config_script = str(config_script)

    if args.write_config_only:
        print(config_script)
        return []

    validate_inputs(args)

    predictors = normalize_list(args.predictors)
    benchmarks = normalize_list(args.benchmarks)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_specs = [
        make_run_spec(output_dir, predictor, benchmark)
        for predictor in predictors
        for benchmark in benchmarks
    ]

    print(f"Using config script: {Path(args.config_script).resolve()}")
    print(f"Running {len(run_specs)} gem5 simulations")
    print(f"Predictors: {', '.join(predictors)}")
    print(f"Benchmarks: {', '.join(benchmarks)}")
    print(f"Output directory: {output_dir}")

    if args.dry_run:
        for spec in run_specs:
            run_simulation(spec, args)
        return []

    if args.parallel > 1:
        with ThreadPoolExecutor(max_workers=args.parallel) as executor:
            futures = {
                executor.submit(run_simulation, spec, args): spec
                for spec in run_specs
            }
            for future in as_completed(futures):
                spec = futures[future]
                try:
                    result = future.result()
                    print(
                        f"Finished {result['predictor']} / {result['benchmark']} "
                        f"-> {result['return_code']} in {result['elapsed_sec']:.1f}s"
                    )
                except Exception as exc:
                    print(
                        f"Run failed for {spec['predictor']} / {spec['benchmark']}: {exc}"
                    )
    else:
        for spec in run_specs:
            result = run_simulation(spec, args)
            print(
                f"Finished {result['predictor']} / {result['benchmark']} "
                f"-> {result['return_code']} in {result['elapsed_sec']:.1f}s"
            )
            if result.get("error"):
                print(f"  Warning: {result['error']}")

    results, csv_path, json_path = aggregate_results(run_specs, output_dir)
    summary_path = summarize_results(results, output_dir)

    print(f"Results CSV: {csv_path}")
    print(f"Results JSON: {json_path}")
    print(f"Summary: {summary_path}")

    return results


def main() -> int:
    args = parse_args()

    try:
        run_all(args)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
