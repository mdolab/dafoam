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
    Foam::sectorFvMesh

Description
    Optional STL generation and conformal sector preparation for snappyHexMeshPlus.

    Each cut face must match one partner vertex-for-vertex after rotation.
    sectorGeometry.C establishes the cyclic pair on the cube before decomposition.
    cyclicRefinement.C propagates owner-cell splits across the pair so the two
    sides retain the same face topology. During snapping and layer growth,
    sectorFvMesh::movePoints synchronizes axial position and radius while each
    point stays in its own cut plane. Freezing those points pinches the wall
    layers at the spinner. cyclicLayerSides.C assigns each new prism side face
    along the seam to its adjoining cyclic patch.
    DevTests/Propeller/checkSector.py verifies the ordered vertices after rotation.

SourceFiles
    sectorGeometry.C

\*---------------------------------------------------------------------------*/

#ifndef sectorGeometry_H
#define sectorGeometry_H
#include "fvMesh.H"
namespace Foam
{
// Constrain mesh motion on rotational cuts while snapping and growing wall layers.
class sectorFvMesh : public fvMesh
{
    const dictionary* sector_ = nullptr;

public:
    using fvMesh::fvMesh;
    void setSector(const dictionary* sector)
    {
        sector_ = sector;
    }
    const dictionary* sector() const
    {
        return sector_;
    }
    void movePoints(const pointField& proposed) override;
};

// Write the configured far-field geometry into constant/triSurface.
void writeFarField(const fvMesh& mesh, const dictionary& controls);
// Map the Cartesian block to an enclosing sector and couple its radial cuts.
void prepareCyclicSector(fvMesh& mesh, const dictionary& sector);
}
#endif
