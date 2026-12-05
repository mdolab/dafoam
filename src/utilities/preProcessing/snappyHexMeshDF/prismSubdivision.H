/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2016 OpenFOAM Foundation
    Copyright (C) 2015-2023 OpenCFD Ltd.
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

Function
    subdividePrisms

Description
    Asking snappyHexMesh to extrude many layers around corners or surface
    junctions can leave large parts of a wall with fewer layers than
    requested. Subdivision lets snappy establish the thickness and coverage
    with one seed layer, then fits the requested number of layers inside it.

    For each wall face with a complete seed, the cutter divides the edges
    running away from the wall and connects the cuts across the prism.
    The first and last faces stay in place: the stack keeps its thickness
    and the surface mesh keeps its original faces. If a cut creates poor
    cells, the cutter retries from the seed mesh, skipping the affected
    columns. The run succeeds only if enough faces receive the full stack.

Case inputs (snappyHexMeshDict)
    addLayersControls.layers selects the wall patches. nSurfaceLayers is
    the number of layers snappy extrudes before cutting, usually one.
    All selected patches must use the same positive seed count.

    finalLayerThickness requests the thickness of the outermost seed.
    With one seed, this is the requested thickness of the entire stack.
    With relativeSizes true, it is a multiple of the local undisturbed
    cell size. With relativeSizes false, it is a length in mesh units.

    In the prismSubdivision dictionary:
      targetLayers       Total layers wanted in a complete column after
                         cutting. Must exceed the seed count.
      growthRatio        Thickness of a sublayer divided by that of its
                         immediate inner neighbour within the same seed.
                         Use 1 for equal thickness or 1.2 for 20% growth.
      minimumCoverage    Fraction of selected wall faces that must have
                         a complete column. Coverage must strictly exceed
                         this value (default 0.90). Each face counts once.
      meshQualityControls
                         Optional overrides for the inherited seed-mesh
                         quality limits, such as maxNonOrtho for the
                         maximum allowed face non-orthogonality in degrees.

Function inputs
    mesh             Working copy of the extruded mesh to cut.
    parameters       Resolved patch selection and seed counts from snappy.
    target           Value of targetLayers.
    requestedGrowth  Value of growthRatio.
    quality          Mesh quality limits after applying the overrides.
    minimumCoverage  Required full-column face fraction described above.
    seedCounts       Snappy's nSurfaceLayers field. It records the achieved
                     depth at each wall face and identifies extruded cells.
    rejected         Columns to skip on this attempt. A failed quality
                     check adds columns to this mask for the next retry.

SourceFiles
    prismSubdivision.C

\*---------------------------------------------------------------------------*/

#ifndef prismSubdivision_H
#define prismSubdivision_H

#include "volFields.H"
#include "layerParameters.H"
#include "bitSet.H"

// Subdivide complete snapped-wall prism columns without moving the wall mesh.
bool subdividePrisms
(
    Foam::fvMesh& mesh,
    const Foam::layerParameters& parameters,
    const Foam::label target,
    const Foam::scalar requestedGrowth,
    const Foam::dictionary& quality,
    const Foam::scalar minimumCoverage,
    const Foam::volScalarField& seedCounts,
    Foam::bitSet& rejected
);

#endif
