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

Description
    Declare prism gap repair and adjacent cell volume diagnostics.

SourceFiles
    prismGapRepair.C

\*---------------------------------------------------------------------------*/

#ifndef prismGapRepair_H
#define prismGapRepair_H

#include "fvMesh.H"
#include <functional>

namespace Foam
{
class cellCuts;
// Build cut addressing without leaving OpenFOAM diagnostic OBJ files in the case.
autoPtr<cellCuts> makePrismCuts(const std::function<autoPtr<cellCuts>()>& construct);

// Replace the working mesh only after a batch of wall-contact cuts passes validation.
void repairPrismGaps(autoPtr<fvMesh>&, labelUList& walls, labelList& origin, const label nColumns, const dictionary& quality, const scalar limit, const label maxIter);
void reportPrismVolumeJump(const fvMesh&, const char* stage);
}
#endif
