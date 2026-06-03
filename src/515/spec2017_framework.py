import argparse
import os
import time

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
from gem5.components.boards.x86_board import X86Board
from gem5.components.cachehierarchies.classic.private_l1_private_l2_cache_hierarchy import (
    PrivateL1PrivateL2CacheHierarchy,
)
from gem5.components.memory import (
    DualChannelDDR4_2400,
    SingleChannelDDR3_1600,
)
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import (
    DiskImageResource,
    FileResource,
    KernelResource,
    obtain_resource,
)
from gem5.simulate.simulator import Simulator

DEFAULT_X86_KERNEL = "x86-linux-kernel-4.19.83"

SUPPORTED_BOARDS = ["x86"]
SUPPORTED_TESTS = ["parsec", "npb", "fs", "se", "embench"]
SUPPORTED_PREDICTORS = ["local", "tournament", "bimode", "gshare", "hybrid"]

PARSEC_BENCHMARKS = [
    "blackscholes",
    "bodytrack",
    "canneal",
    "dedup",
    "facesim",
    "ferret",
    "fluidanimate",
    "freqmine",
    "raytrace",
    "streamcluster",
    "swaptions",
    "vips",
    "x264",
]
PARSEC_SIZES = ["simsmall", "simmedium", "simlarge"]

NPB_BENCHMARKS = ["bt", "cg", "ep", "ft", "is", "lu", "mg", "sp", "ua"]
NPB_SIZES = ["S", "A", "B", "C", "D"]

EMBENCH_BENCHMARKS = [
    "crc32",
    "huffbench",
    "slre",
    "aha-mont64",
    "matmult-int",
    "picojpeg",
    "wikisort",
    "ud",
    "statemate",
    "nettle-aes",
    "nettle-sha256",
]


def make_branch_predictor(name: str) -> BranchPredictor:
    if name == "tournament":
        return BranchPredictor(conditionalBranchPred=TournamentBP())

    if name == "local":
        return BranchPredictor(conditionalBranchPred=LocalBP())

    if name == "bimode":
        return BranchPredictor(conditionalBranchPred=BiModeBP())

    if name == "gshare":
        return GshareBP()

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


# def assign_branch_predictor(processor, predictor_name: str) -> None:
#     def assign_to_core(core):
#         core.core.branchPred = make_branch_predictor(predictor_name)


#     if hasattr(processor, "start") and hasattr(processor, "switch"):
#         for core in list(processor.start) + list(processor.switch):
#             assign_to_core(core)
#     else:
#         for core in processor.get_cores():
#             assign_to_core(core)
def assign_branch_predictor(processor, predictor_name: str) -> None:
    for i, core in enumerate(processor.get_cores()):
        print(f"Assigning {predictor_name} predictor to core {i}")

        if hasattr(core, "core"):
            print(f"  core wrapper type: {type(core)}")
            print(f"  actual core type: {type(core.core)}")
            core.core.branchPred = make_branch_predictor(predictor_name)
        else:
            print(f"  direct core type: {type(core)}")
            core.branchPred = make_branch_predictor(predictor_name)


def get_isa_for_board(board: str) -> ISA:
    if board == "x86":
        return ISA.X86

    raise ValueError(f"Unsupported board type: {board}")


def parse_kernel_resource(kernel: str) -> KernelResource:
    if os.path.exists(kernel):
        return KernelResource(local_path=os.path.abspath(kernel))

    return obtain_resource(kernel)


def create_processor(args):
    isa = get_isa_for_board(args.board)

    return SimpleProcessor(
        cpu_type=CPUTypes.O3,
        isa=isa,
        num_cores=args.num_cores,
    )


def create_board(args, processor, cache_hierarchy, memory):
    return SimpleBoard(
        clk_freq=args.clk_freq,
        processor=processor,
        memory=memory,
        cache_hierarchy=cache_hierarchy,
    )


def create_memory(args):
    return DualChannelDDR4_2400(size="3GiB")


def create_cache_hierarchy(args):
    return PrivateL1PrivateL2CacheHierarchy(
        l1d_size="32KiB",
        l1i_size="32KiB",
        l2_size="256KiB",
    )


def configure_workload(args, board):
    if args.test == "parsec":
        if args.board != "x86":
            fatal("PARSEC is only supported on x86 boards.")

        if args.image is None:
            fatal(
                "PARSEC requires --image to point to a full-system disk image."
            )

        if args.benchmark is None or args.size is None:
            fatal("PARSEC requires both --benchmark and --size.")

        output_dir = "parseclogs_" + "".join(
            x.strip() for x in time.asctime().split()
        )
        output_dir = output_dir.replace(":", "")

        os.makedirs(os.path.join(m5.options.outdir, output_dir), exist_ok=True)

        command = (
            f"cd /home/gem5/parsec-benchmark;"
            f"source env.sh;"
            f"parsecmgmt -a run -p {args.benchmark} -c gcc-hooks "
            f"-i {args.size} -n {args.num_cores};"
            "sleep 5;"
            "m5 exit;"
        )

        board.set_kernel_disk_workload(
            kernel=parse_kernel_resource(args.kernel or DEFAULT_X86_KERNEL),
            disk_image=DiskImageResource(
                args.image, root_partition=args.partition
            ),
            readfile_contents=command,
        )

        return output_dir

    if args.test == "npb":
        if args.board != "x86":
            fatal("NPB is only supported on x86 boards.")

        if args.image is None:
            fatal("NPB requires --image to point to a full-system disk image.")

        if args.benchmark is None or args.size is None:
            fatal("NPB requires both --benchmark and --size.")

        size_tag = args.size.upper()

        command = (
            f"/home/gem5/NPB3.4-OMP/bin/{args.benchmark}.{size_tag}.x;"
            "sleep 5;"
            "m5 exit;"
        )

        board.set_kernel_disk_workload(
            kernel=parse_kernel_resource(args.kernel or DEFAULT_X86_KERNEL),
            disk_image=DiskImageResource(
                args.image, root_partition=args.partition
            ),
            readfile_contents=command,
        )

        return None

    if args.test == "fs":
        board.set_kernel_disk_workload(
            kernel=parse_kernel_resource(args.kernel),
            disk_image=DiskImageResource(
                args.image, root_partition=args.partition
            ),
            readfile_contents=args.command,
        )

        return None

    if args.test in ("se", "embench"):
        board.set_se_binary_workload(
            binary=FileResource(local_path=args.binary)
        )
        return None

    fatal(f"Unsupported test mode: {args.test}")


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "General-purpose branch predictor framework for full-system and "
            "SE workloads. Supports PARSEC, NPB, generic full-system, SE, and Embench."
        )
    )

    parser.add_argument(
        "--board",
        choices=SUPPORTED_BOARDS,
        default="x86",
        help="Board type to simulate.",
    )

    parser.add_argument(
        "--test",
        choices=SUPPORTED_TESTS,
        default="embench",
        help="Which workload mode to run.",
    )

    parser.add_argument(
        "--predictor",
        choices=SUPPORTED_PREDICTORS,
        default="local",
        help="Branch predictor to install on each core.",
    )

    parser.add_argument(
        "--benchmark",
        type=str,
        help="Benchmark name to run.",
    )

    parser.add_argument(
        "--size",
        type=str,
        help=(
            "Input size or class for the selected benchmark. "
            "Use simsmall/simmedium/simlarge for PARSEC, S/A/B/C/D for NPB, "
            "or default for Embench."
        ),
    )

    parser.add_argument(
        "--image",
        default=None,
        help="Path to the full-system disk image.",
    )

    parser.add_argument(
        "--partition",
        default=None,
        help='Root partition to mount for the disk image, e.g. 1, 2, or "".',
    )

    parser.add_argument(
        "--kernel",
        default=None,
        help=(
            "Kernel resource name or local kernel path. "
            "When omitted, the default x86 kernel is used for full-system benchmarks."
        ),
    )

    parser.add_argument(
        "--binary",
        default="src/515/hello",
        help="Path to an SE-mode binary workload, including Embench binaries.",
    )

    parser.add_argument(
        "--command",
        default="",
        help="Command string to place into the full-system readfile for generic FS runs.",
    )

    parser.add_argument(
        "--num-cores",
        type=int,
        default=2,
        help="Number of CPU cores to simulate.",
    )

    parser.add_argument(
        "--clk-freq",
        default="3GHz",
        help="Clock frequency for the board.",
    )

    return parser.parse_args()


def validate_args(args):
    if args.test == "parsec":
        if args.board != "x86":
            fatal("PARSEC workload only supports the x86 board.")

        if args.image is None:
            fatal(
                "PARSEC requires --image to point to a full-system disk image."
            )

        if args.benchmark is None or args.size is None:
            fatal("PARSEC requires --benchmark and --size.")

    if args.test == "npb":
        if args.board != "x86":
            fatal("NPB workload only supports the x86 board.")

        if args.image is None:
            fatal("NPB requires --image to point to a full-system disk image.")

        if args.benchmark is None or args.size is None:
            fatal("NPB requires --benchmark and --size.")

    if args.test == "fs":
        if args.image is None:
            fatal("Full-system mode requires --image and --kernel.")

        if args.kernel is None:
            fatal("Full-system mode requires --kernel.")

    if args.test in ("se", "embench") and not os.path.exists(args.binary):
        fatal(f"{args.test} mode binary not found: {args.binary}")

    if args.board not in SUPPORTED_BOARDS:
        fatal(f"Board {args.board} is not supported.")

    if args.predictor not in SUPPORTED_PREDICTORS:
        fatal(f"Predictor {args.predictor} is not supported.")


def main():
    args = parse_args()
    validate_args(args)

    processor = create_processor(args)
    assign_branch_predictor(processor, args.predictor)

    memory = create_memory(args)
    cache_hierarchy = create_cache_hierarchy(args)
    board = create_board(args, processor, cache_hierarchy, memory)

    output_dir = configure_workload(args, board)

    print(
        f"Running {args.test} on {args.board} with predictor {args.predictor}"
    )

    if args.test in ("se", "embench"):
        print(f"SE binary: {args.binary}")

    if output_dir:
        print(f"Benchmark output directory: {output_dir}")

    simulator = Simulator(board=board)

    m5.stats.reset()
    exit_event = simulator.run()
    print(f"Exit event: {exit_event}")

    m5.stats.dump()


if __name__ == "__main__":
    main()
