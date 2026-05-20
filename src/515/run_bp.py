import argparse

from m5.objects import (
    BiModeBP,
    BranchPredictor,
    GshareBP,
    HybridPerceptronBP,
    LocalBP,
    TournamentBP,
)

from gem5.components.boards.simple_board import SimpleBoard
from gem5.components.cachehierarchies.classic.private_l1_private_l2_cache_hierarchy import (
    PrivateL1PrivateL2CacheHierarchy,
)
from gem5.components.memory import SingleChannelDDR3_1600
from gem5.components.processors.cpu_types import CPUTypes
from gem5.components.processors.simple_processor import SimpleProcessor
from gem5.isas import ISA
from gem5.resources.resource import FileResource
from gem5.simulate.simulator import Simulator


def make_branch_predictor(name):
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


parser = argparse.ArgumentParser()
parser.add_argument(
    "--predictor",
    choices=["local", "tournament", "bimode", "gshare", "hybrid"],
    default="local",
    help="Branch predictor to use",
)
parser.add_argument(
    "--binary",
    default="src/515/hello",
    help="Path to SE-mode binary workload",
)
args = parser.parse_args()

# Create processor (O3, x86, 1 core)
processor = SimpleProcessor(
    cpu_type=CPUTypes.O3,
    isa=ISA.X86,
    num_cores=1,
)

# Set branch predictor
processor.get_cores()[0].core.branchPred = make_branch_predictor(
    args.predictor
)

# Create memory
memory = SingleChannelDDR3_1600(size="1GiB")

# Create cache hierarchy
cache_hierarchy = PrivateL1PrivateL2CacheHierarchy(
    l1d_size="32KiB",
    l1i_size="32KiB",
    l2_size="256KiB",
)

# Create board
board = SimpleBoard(
    clk_freq="3GHz",
    processor=processor,
    memory=memory,
    cache_hierarchy=cache_hierarchy,
)

# Set workload
board.set_se_binary_workload(binary=FileResource(local_path=args.binary))

# Run simulation
print(f"Running with predictor: {args.predictor}")
simulator = Simulator(board=board)
simulator.run()
