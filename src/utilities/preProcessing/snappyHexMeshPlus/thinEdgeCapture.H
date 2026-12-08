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
    Detect thin blunt edges on the input surfaces, such as blunt trailing
    edges, and refine the cells around them so the narrow face that closes
    the edge (the cap) is captured by about capCells cells.

    Feature snapping holds both cap corners reliably only with about two
    cells across the cap. With one cell, part of the cap is chamfered and
    the edge zigzags along the span, at a much lower cell count. This
    function finds the caps from the surface alone, so no
    geometry-specific input is needed.

    A cap is a connected group of triangles bounded by sharp edges (or open
    surface edges) that is long and narrow. For each group, with area A and
    bounding edge length P, the mean width is w = 2A/P and the length is
    P/2. A group is a cap when its length/width ratio reaches
    minAspectRatio and its width does not exceed maxCapWidth. Wing tips and
    other flat faces bounded by sharp edges are much less slender. A cap
    that would need a level above maxLevel is skipped as a surface sliver.

    Each cap is written to constant/triSurface/thinEdge<level>_<surface>.stl,
    added to the geometry, and refined with a distance refinement region at
    the smallest level whose cell size gives capCells cells across the
    width (a 7% shortfall is accepted to avoid an extra level).

    Case inputs (snappyHexMeshDict, top level)
    thinEdgeCapture
    {
        surfaces        (aircraft_Wing aircraft_Tail); // optional geometry
                                                       // names; default all
                                                       // triSurfaceMesh
        featureAngle    60;    // edges sharper than this bound a cap [deg]
        capCells        2;     // cells across the cap width
        minAspectRatio  50;    // cap length / width
        maxCapWidth     1e15;  // optional upper bound on the width [m]
        distanceCells   2;     // refine within this many cap cells of it
        maxLevel        14;    // highest level; caps needing more are skipped
    }

Note
    DAFoam v5.

SourceFiles
    thinEdgeCapture.C

\*---------------------------------------------------------------------------*/

#ifndef thinEdgeCapture_H
#define thinEdgeCapture_H

#include "fvMesh.H"
#include "dictionary.H"

// Add cap surfaces to geometryDict and distance regions to refinementRegions.
// level0Size is the edge length of an unrefined background cell.
void addThinEdgeCapture(
    const Foam::fvMesh& mesh,
    const Foam::dictionary& captureDict,
    const Foam::scalar level0Size,
    Foam::dictionary& geometryDict,
    Foam::dictionary& refinementRegions);

#endif
