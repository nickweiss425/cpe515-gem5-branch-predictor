#ifndef __CPU_PRED_HYBRID_PERCEPTRON_HH__
#define __CPU_PRED_HYBRID_PERCEPTRON_HH__

#include <vector>

#include "base/types.hh"
#include "cpu/pred/conditional.hh"
#include "params/HybridPerceptronBP.hh"

namespace gem5
{

namespace branch_prediction
{

class HybridPerceptronBP : public ConditionalPredictor
{
  private:
    struct BPHistory
    {
        unsigned globalIndex;
        unsigned localIndex;
        unsigned localHistoryIndex;

        unsigned globalHistory;
        unsigned localHistory;

        int globalScore;
        int localScore;
        int score;

        bool prediction;
        bool usedGlobal;
    };

  public:
    HybridPerceptronBP(const HybridPerceptronBPParams &params);

    bool lookup(ThreadID tid, Addr pc, void * &bp_history) override;

    void branchPlaceholder(ThreadID tid, Addr pc, bool uncond,
                           void * &bpHistory) override;

    void updateHistories(ThreadID tid, Addr pc, bool uncond, bool taken,
                         Addr target, const StaticInstPtr &inst,
                         void * &bp_history) override;

    void update(ThreadID tid, Addr pc, bool taken,
                void * &bp_history, bool squashed,
                const StaticInstPtr &inst, Addr target) override;

    void squash(ThreadID tid, void * &bp_history) override
    {
        BPHistory *history = static_cast<BPHistory *>(bp_history);
        delete history;
        bp_history = nullptr;
    }

  private:
    unsigned getGlobalIndex(Addr pc, unsigned history) const;
    unsigned getLocalHistoryIndex(Addr pc) const;
    unsigned getLocalIndex(Addr pc, unsigned localHistory) const;

    int getHistoryBit(unsigned history, unsigned bit) const;
    int clampWeight(int value) const;

    int computeGlobalScore(unsigned index, unsigned history) const;
    int computeLocalScore(unsigned index, unsigned history) const;

    void trainGlobal(unsigned index, unsigned history, int actual);
    void trainLocal(unsigned index, unsigned history, int actual);

    void updateGlobalHistory(bool taken);
    void updateLocalHistory(unsigned localHistoryIndex, bool taken);

    const unsigned globalPerceptronTableSize;
    const unsigned globalHistoryLength;

    const unsigned localHistoryTableSize;
    const unsigned localPerceptronTableSize;
    const unsigned localHistoryLength;

    const unsigned weightBits;
    const int trainThreshold;

    std::vector<std::vector<int>> globalPerceptrons;
    std::vector<std::vector<int>> localPerceptrons;

    std::vector<unsigned> localHistories;
    unsigned globalHistory;

    const unsigned globalHistoryMask;
    const unsigned localHistoryMask;

    const unsigned globalIndexMask;
    const unsigned localHistoryIndexMask;
    const unsigned localIndexMask;

    const int maxWeight;
    const int minWeight;
};

} // namespace branch_prediction
} // namespace gem5

#endif // __CPU_PRED_HYBRID_PERCEPTRON_HH__
