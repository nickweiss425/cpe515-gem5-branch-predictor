#!/usr/bin/env python3

print("LOADED benchmark_test.py", flush=True)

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
    """
    Return a top-level branch predictor object.

    In your gem5 25.1 tree:
      - GshareBP is registered as a top-level BranchPredictor.
      - LocalBP, TournamentBP, BiModeBP, and HybridPerceptronBP are
        ConditionalPredictor components, so wrap them in BranchPredictor.
    """

    if name == "default":
        return BranchPredictor()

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

        print(f"Assigning predictor '{predictor_name}' to core {i}")
        print(f"Actual CPU SimObject type: {type(core.core)}")

        core.core.branchPred = bp


def parse_args():
    parser = argparse.ArgumentParser(
        description="SE-mode gem5 branch predictor experiment config."
    )

    parser.add_argument(
        "--binary",
        required=True,
        help="Path to the SE-mode executable.",
    )

    parser.add_argument(
        "--predictor",
        choices=SUPPORTED_PREDICTORS,
        default="default",
        help="Branch predictor to use.",
    )

    parser.add_argument(
        "--num-cores",
        type=int,
        default=1,
        help="Number of CPU cores. Use 1 for Embench.",
    )

    parser.add_argument(
        "--clk-freq",
        default="3GHz",
        help="Clock frequency.",
    )

    parser.add_argument(
        "--mem-size",
        default="3GiB",
        help="Memory size.",
    )

    parser.add_argument(
        "--l1d-size",
        default="32KiB",
        help="L1 data cache size.",
    )

    parser.add_argument(
        "--l1i-size",
        default="32KiB",
        help="L1 instruction cache size.",
    )

    parser.add_argument(
        "--l2-size",
        default="256KiB",
        help="L2 cache size.",
    )

    # Compatibility args for your existing runner. They are ignored.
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
    print("ENTERED main()", flush=True)

    args = parse_args()
    print(f"PARSED args: {args}", flush=True)

    validate_args(args)
    print("VALIDATED args", flush=True)

    print("gem5 SE-mode branch predictor config", flush=True)
    print(f"Binary: {args.binary}", flush=True)
    print(f"Predictor: {args.predictor}", flush=True)
    print(f"Num cores: {args.num_cores}", flush=True)

    print("CREATING processor", flush=True)
    processor = SimpleProcessor(
        cpu_type=CPUTypes.O3,
        isa=ISA.X86,
        num_cores=args.num_cores,
    )
    print("CREATED processor", flush=True)

    print("ASSIGNING predictor", flush=True)
    assign_branch_predictor(processor, args.predictor)
    print("ASSIGNED predictor", flush=True)

    print("CREATING cache hierarchy", flush=True)
    cache_hierarchy = PrivateL1PrivateL2CacheHierarchy(
        l1d_size=args.l1d_size,
        l1i_size=args.l1i_size,
        l2_size=args.l2_size,
    )
    print("CREATED cache hierarchy", flush=True)

    print("CREATING memory", flush=True)
    memory = DualChannelDDR4_2400(size=args.mem_size)
    print("CREATED memory", flush=True)

    print("CREATING board", flush=True)
    board = SimpleBoard(
        clk_freq=args.clk_freq,
        processor=processor,
        memory=memory,
        cache_hierarchy=cache_hierarchy,
    )
    print("CREATED board", flush=True)

    abs_binary = os.path.abspath(args.binary)
    print(f"SETTING SE workload: {abs_binary}", flush=True)

    board.set_se_binary_workload(binary=FileResource(local_path=abs_binary))
    print("SET SE workload", flush=True)

    print("CREATING simulator", flush=True)
    simulator = Simulator(board=board)
    print("CREATED simulator", flush=True)

    print("STARTING simulation", flush=True)
    exit_event = simulator.run()
    print(f"Exit event: {exit_event}", flush=True)

    print("FINISHED simulation", flush=True)


# if __name__ == "__main__":
#     main()
main()
