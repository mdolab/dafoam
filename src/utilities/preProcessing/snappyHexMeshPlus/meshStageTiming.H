/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

Class
    Foam::meshStageTiming

Description
    Report elapsed mesh stage and total wall time across MPI ranks.

\*---------------------------------------------------------------------------*/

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
        /*
            Description:
                Start the clock of a new stage.
        */

        stage_.resetTime();
    }

    void finishStage(const char* name) const
    {
        /*
            Description:
                Print the wall time of the stage and of the mesher so far.

            Input:
                name: name of the stage
        */

        // Report elapsed seconds on the slowest rank, independent of MPI size.
        const double duration = returnReduce(stage_.elapsedTime(), maxOp<double>());
        const double total = returnReduce(total_.elapsedTime(), maxOp<double>());
        Info << name << " wall time = " << duration
             << " s; total wall time = " << total << " s" << endl;
    }

    double totalTime() const
    {
        /*
            Description:
                Get the wall time since the start of the mesher.

            Output:
                return: time of the slowest rank [s]
        */

        return returnReduce(total_.elapsedTime(), maxOp<double>());
    }
};
}
#endif
