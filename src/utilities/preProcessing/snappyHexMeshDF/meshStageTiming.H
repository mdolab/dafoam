#ifndef meshStageTiming_H
#define meshStageTiming_H

#include "clockTime.H"
#include "IOstreams.H"
#include "PstreamReduceOps.H"

namespace Foam
{
// Wall time for a complete stage (including retries) and for the mesher so far.
class meshStageTiming
{
    clockTime total_;
    clockTime stage_;

public:
    void startStage()
    {
        stage_.resetTime();
    }

    void finishStage(const char* name) const
    {
        // Report elapsed seconds on the slowest rank, independent of MPI size.
        const double duration = returnReduce(stage_.elapsedTime(), maxOp<double>());
        const double total = returnReduce(total_.elapsedTime(), maxOp<double>());
        Info << name << " wall time = " << duration
             << " s; total wall time = " << total << " s" << endl;
    }

    double totalTime() const
    {
        return returnReduce(total_.elapsedTime(), maxOp<double>());
    }
};
}
#endif
