#include "cpu/pred/hybrid_perceptron.hh"

#include <cstdlib>

#include "base/intmath.hh"
#include "base/logging.hh"
#include "base/trace.hh"
#include "debug/Fetch.hh"

namespace gem5
{
namespace branch_prediction
{
HybridPerceptronBP::HybridPerceptronBP(
    const HybridPerceptronBPParams &params)
    : ConditionalPredictor(params),
      globalPerceptronTableSize(params.globalPerceptronTableSize),
      globalHistoryLength(params.globalHistoryLength),
      localHistoryTableSize(params.localHistoryTableSize),
      localPerceptronTableSize(params.localPerceptronTableSize),
      localHistoryLength(params.localHistoryLength),
      weightBits(params.weightBits),
      trainThreshold(params.trainThreshold),
      globalPerceptrons(
          globalPerceptronTableSize,
          std::vector<int>(globalHistoryLength + 1, 0)
      ),
      localPerceptrons(
          localPerceptronTableSize,
          std::vector<int>(localHistoryLength + 1, 0)
      ),
      localHistories(localHistoryTableSize, 0),
      globalHistory(0),
      globalHistoryMask((1U << globalHistoryLength) - 1),
      localHistoryMask((1U << localHistoryLength) - 1),
      globalIndexMask(globalPerceptronTableSize - 1),
      localHistoryIndexMask(localHistoryTableSize - 1),
      localIndexMask(localPerceptronTableSize - 1),
      maxWeight((1 << (weightBits - 1)) - 1),
      minWeight(-(1 << (weightBits - 1)))
{
    if (!isPowerOf2(globalPerceptronTableSize)) {
        fatal("Global perceptron table size must be power of 2.\n");
    }

    if (!isPowerOf2(localHistoryTableSize)) {
        fatal("Local history table size must be power of 2.\n");
    }

    if (!isPowerOf2(localPerceptronTableSize)) {
        fatal("Local perceptron table size must be power of 2.\n");
    }

    if (globalHistoryLength >= 32 || localHistoryLength >= 32) {
        fatal("History lengths must be less than 32.\n");
    }

    if (weightBits < 2 || weightBits > 16) {
        fatal("weightBits must be between 2 and 16.\n");
    }

    DPRINTF(Fetch, "HybridPerceptronBP global table size: %u\n",
            globalPerceptronTableSize);
    DPRINTF(Fetch, "HybridPerceptronBP local history table size: %u\n",
            localHistoryTableSize);
    DPRINTF(Fetch, "HybridPerceptronBP local perceptron table size: %u\n",
            localPerceptronTableSize);
    DPRINTF(Fetch, "HybridPerceptronBP global history length: %u\n",
            globalHistoryLength);
    DPRINTF(Fetch, "HybridPerceptronBP local history length: %u\n",
            localHistoryLength);
    DPRINTF(Fetch, "HybridPerceptronBP train threshold: %i\n",
            trainThreshold);
}

void
HybridPerceptronBP::squash(ThreadID tid, void * &bp_history)
{
    // THIS GETS CALLED FOR SPECULATIVE
    // BRANCHES THAT ARE SQUASHED BC OF MISPREDICTION
    BPHistory *history = static_cast<BPHistory *>(bp_history);

    if (history == nullptr) {
        return;
    }

    // this a phantom branch that was on the wrong path
    // we only need to restore its specific local history entry,
    // because the global history will be completely
    // overwritten by the culprit branch anyway.
    localHistories[history->localHistoryIndex] = history->localHistory;

    // the base BPredUnit expects us to delete the memory here.
    delete history;
    bp_history = nullptr;
}


void
HybridPerceptronBP::branchPlaceholder(ThreadID tid, Addr pc,
                                      bool uncond, void * &bpHistory)
{
    // ** THIS IS CALLED ON UNCONDITIONAL BRANCHES (jumps, calls)
    // create a snapshot just like we do in lookup()
    // if this is on the wrong path, we need to
    // restore context after branch is resolved
    BPHistory *history = new BPHistory;
    history->globalHistory = globalHistory;
    history->isUncond = true;
    const unsigned localHistoryIndex = getLocalHistoryIndex(pc);
    history->localHistoryIndex = localHistoryIndex;
    history->localHistory = localHistories[localHistoryIndex];

    bpHistory = static_cast<void *>(history);
}

void
HybridPerceptronBP::updateHistories(ThreadID tid, Addr pc, bool uncond,
                                    bool taken, Addr target,
                                    const StaticInstPtr &inst,
                                    void * &bp_history)
{

    // ** THIS IS CALLED IMMEDIATELY AFTER lookup() or branchPlaceholder()

    const unsigned localHistoryIndex = getLocalHistoryIndex(pc);

    // speculatively shift the predicted direction into the history registers
    // !! branch is not resolved at this point, this is just speculation !!
    updateGlobalHistory(taken);
    updateLocalHistory(localHistoryIndex, taken);
}

bool
HybridPerceptronBP::lookup(ThreadID tid, Addr branch_addr,
                           void * &bp_history)
{
    // get index into local history table from PC
    const unsigned localHistoryIndex = getLocalHistoryIndex(branch_addr);

    // get local history for this branch
    const unsigned localHistory = localHistories[localHistoryIndex];

    // get index into global perceptron table from PC and global history
    const unsigned globalIndex = getGlobalIndex(branch_addr, globalHistory);

    // get index into local perceptron table from PC and local history
    const unsigned localIndex = getLocalIndex(branch_addr, localHistory);

    // compute global and local score
    const int globalScore = computeGlobalScore(globalIndex, globalHistory);
    const int localScore = computeLocalScore(localIndex, localHistory);

    // Local predictor is primary.
    // global predictor only helps when local confidence is low.
    const bool usedGlobal = std::abs(localScore) <= trainThreshold;

    // either use just local or sum of local and global score
    int score = localScore;
    if (usedGlobal) {
        score += globalScore;
    }

    // get prediction based on sign of score
    const bool prediction = score >= 0;


    // need to save a snapshot when prediction is made
    // if prediction is wrong, we need to restore this info later
    BPHistory *history = new BPHistory;
    history->isUncond = false;
    history->globalIndex = globalIndex;
    history->localIndex = localIndex;
    history->localHistoryIndex = localHistoryIndex;

    history->globalHistory = globalHistory;
    history->localHistory = localHistory;

    history->globalScore = globalScore;
    history->localScore = localScore;
    history->score = score;

    history->prediction = prediction;
    history->usedGlobal = usedGlobal;

    // give this branch history the snapshot info to carry with it
    bp_history = static_cast<void *>(history);

    DPRINTF(Fetch,
            "HybridPerceptronBP lookup gidx %#x lidx %#x "
            "gScore %i lScore %i final %i pred %i usedGlobal %i\n",
            globalIndex, localIndex, globalScore, localScore,
            score, prediction, usedGlobal);

    return prediction;
}

void
HybridPerceptronBP::update(ThreadID tid, Addr branch_addr, bool taken,
                           void * &bp_history, bool squashed,
                           const StaticInstPtr &inst, Addr target)
{
    // **IMPORTANT: when the original culprit branch
    // is predicted wrong, this function is CALLED TWICE!!!
    // once with squashed = true, a second time with squashed = false
    // other branches that were fetched after the culprit
    // and are squashed never call the update function, they call
    // the squash function

    // get the history snapshot for either a squashed
    // branch or the resolved branch
    BPHistory *history = static_cast<BPHistory *>(bp_history);

    if (history == nullptr) {
        // this is just a safeguard
        return;
    }


    // first call when branch mispredicted
    if (squashed) {
        // REWIND: restore clean snapshot to erase
        // specualtive garbage from wrong path
        globalHistory = history->globalHistory;
        localHistories[history->localHistoryIndex] = history->localHistory;

        // shift in true outcome so the new path has right context
        updateGlobalHistory(taken);
        updateLocalHistory(history->localHistoryIndex, taken);

        return;
    }

    // training logic
    // only train if this was a conditional branch!
    // this will hit if the branch is correct AND if the branch was incorrect
    if (!history->isUncond) {
        // see if the prediction is correct or incorrect
        const int actual = taken ? 1 : -1;
        const bool wrong = history->prediction != taken;
        const bool lowConfidence = std::abs(history->score) <= trainThreshold;


        // we train on unconditional branches if the
        // prediction was wrong or low confidence
        if (wrong || lowConfidence) {

            // train local perceptrons
            trainLocal(history->localIndex, history->localHistory, actual);

            // if we used global history to predict or we
            // were wrong, update global weights
            if (history->usedGlobal || wrong) {
                trainGlobal(history->globalIndex,\
                    history->globalHistory, actual);
            }
        }
    }

    delete history;
    bp_history = nullptr;
}

unsigned
HybridPerceptronBP::getGlobalIndex(Addr pc, unsigned history) const
{
    const unsigned shiftedPc = pc >> instShiftAmt;
    return (shiftedPc ^ (shiftedPc >> 8) ^ history) & globalIndexMask;
}

unsigned
HybridPerceptronBP::getLocalHistoryIndex(Addr pc) const
{
    const unsigned shiftedPc = pc >> instShiftAmt;
    return (shiftedPc ^ (shiftedPc >> 8)) & localHistoryIndexMask;
}

unsigned
HybridPerceptronBP::getLocalIndex(Addr pc, unsigned localHistory) const
{
    const unsigned shiftedPc = pc >> instShiftAmt;
    return (shiftedPc ^ (shiftedPc >> 8) ^ localHistory) & localIndexMask;
}

int
HybridPerceptronBP::getHistoryBit(unsigned history, unsigned bit) const
{
    return ((history >> bit) & 1) ? 1 : -1;
}

int
HybridPerceptronBP::clampWeight(int value) const
{
    if (value > maxWeight) {
        return maxWeight;
    }

    if (value < minWeight) {
        return minWeight;
    }

    return value;
}

int
HybridPerceptronBP::computeGlobalScore(unsigned index,
                                       unsigned history) const
{
    const std::vector<int> &weights = globalPerceptrons[index];

    int score = weights[0];

    for (unsigned i = 0; i < globalHistoryLength; i++) {
        score += weights[i + 1] * getHistoryBit(history, i);
    }

    return score;
}

int
HybridPerceptronBP::computeLocalScore(unsigned index,
                                      unsigned history) const
{
    const std::vector<int> &weights = localPerceptrons[index];

    int score = weights[0];

    for (unsigned i = 0; i < localHistoryLength; i++) {
        score += weights[i + 1] * getHistoryBit(history, i);
    }

    return score;
}

void
HybridPerceptronBP::trainGlobal(unsigned index, unsigned history, int actual)
{
    std::vector<int> &weights = globalPerceptrons[index];

    weights[0] = clampWeight(weights[0] + actual);

    for (unsigned i = 0; i < globalHistoryLength; i++) {
        const int h = getHistoryBit(history, i);
        weights[i + 1] = clampWeight(weights[i + 1] + actual * h);
    }
}

void
HybridPerceptronBP::trainLocal(unsigned index, unsigned history, int actual)
{
    std::vector<int> &weights = localPerceptrons[index];

    weights[0] = clampWeight(weights[0] + actual);

    for (unsigned i = 0; i < localHistoryLength; i++) {
        const int h = getHistoryBit(history, i);
        weights[i + 1] = clampWeight(weights[i + 1] + actual * h);
    }
}

void
HybridPerceptronBP::updateGlobalHistory(bool taken)
{
    globalHistory =
        ((globalHistory << 1) | (taken ? 1 : 0)) & globalHistoryMask;
}

void
HybridPerceptronBP::updateLocalHistory(unsigned localHistoryIndex, bool taken)
{
    localHistories[localHistoryIndex] =
        ((localHistories[localHistoryIndex] << 1) | (taken ? 1 : 0)) &
        localHistoryMask;
}

}
}]
