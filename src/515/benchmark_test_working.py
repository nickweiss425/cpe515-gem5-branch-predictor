#!/usr/bin/env python3

import argparse
import os

import m5
from m5.objects import (
    BiModeBP,
    BranchPredictor,
    GshareBP,
    HybridPerceptronBP,
    LocalBP,
    TournamentBP,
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
            fatal(
                f"Expected stdlib core wrapper with .core field, got {type(core)}"
            )

        print(
            f"Assigning predictor '{predictor_name}' to core {i}", flush=True
        )
        print(f"Actual CPU SimObject type: {type(core.core)}", flush=True)
        core.core.branchPred = bp


def parse_args():
    parser = argparse.ArgumentParser(
        description="SE-mode gem5 branch predictor experiment config."
    )

    parser.add_argument(
        "--binary", required=True, help="Path to the SE-mode executable."
    )
    parser.add_argument(
        "--predictor", choices=SUPPORTED_PREDICTORS, default="default"
    )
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
