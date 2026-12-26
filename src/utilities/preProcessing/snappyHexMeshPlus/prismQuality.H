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
    Report of the mesh size and quality.

SourceFiles
    prismQuality.C

\*---------------------------------------------------------------------------*/

#ifndef prismQuality_H
#define prismQuality_H

#include "fvMesh.H"

namespace Foam
{
// Limits above which a face is bad and gets repaired.
struct qualityLimits
{
    scalar angle = 70, skewness = 4, ratio = 100; // non-orthogonality [deg], skewness, volume ratio
};

// Faces that violate the limits, inverted faces, and cells without a positive volume.
// Each bad face adds to the score, more the further it is past its limit:
//     angle           log2(cos(limit)/cos(angle)), like the non-orthogonal correction
//     skewness        2*log2(skewness/limit)
//     volume ratio    log2(ratio/limit)
//     inverted        4
struct qualityCheck
{
    const qualityLimits limits;
    label negative = 0; // number of cells without a positive volume
    label inverted = 0, angle = 0, skewness = 0, ratio = 0; // number of bad faces
    scalar score = 0;
    scalar maxAngle = 0, maxSkewness = 0, maxRatio = 0;
    boolList cells; // cells of the bad faces

    qualityCheck(const fvMesh&, const qualityLimits&);

    label bad() const
    {
        return negative + inverted + angle + skewness + ratio;
    }
    // Fewer negative volumes first, then at most two inverted faces or else fewer,
    // then the lower score, then lower worst values.
    bool better(const qualityCheck& other) const;
};

// Report the final geometry and topology. Full histograms are optional.
void reportMeshStatistics(const fvMesh&, const char* stage, bool detailed = false);
}
#endif
