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
    Prism limits and mesh quality diagnostics.

SourceFiles
    prismQuality.C

\*---------------------------------------------------------------------------*/

#ifndef prismQuality_H
#define prismQuality_H

#include "fvMesh.H"

namespace Foam
{
// Optional whole-mesh limits. Ratios are relative to the target wall distance.
struct prismLimits
{
    scalar volumeRatio = GREAT;
    label faces = labelMax;
    scalar minDistanceRatio = 0;
    scalar maxDistanceRatio = GREAT;
    scalar reference = 0;
    label target = 0;
    scalar growth = 1;
    scalar firstLayerThickness = -1;
    label maxBatchRetries = 8;

    prismLimits() = default;
    explicit prismLimits(const dictionary&);
    // Count cells that exceed configured bounds, including inherited violations.
    void report(const fvMesh&, const labelUList& walls, scalar peakRatio) const;
    scalar minimum() const
    {
        return minDistanceRatio * reference;
    }
    scalar maximum() const
    {
        return maxDistanceRatio == GREAT ? GREAT : maxDistanceRatio * reference;
    }
};

// Normal distance from the wall polygon to the owner centre.
scalar wallDistance(const fvMesh&, label facei);

// Mark the smaller cell across every excessive jump, including processor faces.
boolList smallNeighbours(const fvMesh&, scalar limit);

// Report the final geometry and topology. Full histograms are optional.
scalar reportMeshStatistics(const fvMesh&, const char* stage, bool detailed = false, scalar ratioLimit = GREAT);
}
#endif
