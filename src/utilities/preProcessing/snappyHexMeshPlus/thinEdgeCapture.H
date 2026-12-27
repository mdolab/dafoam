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

    From each sharp or open surface edge, the distance straight across the
    surface to the next sharp edge, parallel within 30 degrees, is the local
    width. Connected places of similar width form a cap when their length is at
    least minAspectRatio times their mean width, so a cap is also found where it
    runs into a wider face, such as a rounded wing tip. The STL needs no named
    parts. A tapered cap can get several levels along its length. A cap that
    would need a level above maxLevel gets maxLevel, unless it is a speck.

    Each cap is written to constant/triSurface/thinEdge<level>_<surface>.stl,
    added to the geometry, and refined with a distance refinement region at
    the smallest level whose cell size gives capCells cells across the
    width (a 7% shortfall is accepted to avoid an extra level).

    A knife edge, where two sides meet at less than 30 degrees without a cap,
    is refined evenly at maxLevel (constant/triSurface/knifeEdge*.stl).

    With intersectionLevel, the lines where two surfaces meet, such as a wing
    root, are refined to that level too (constant/triSurface/intersection*.stl).
    The surfaces must be trimmed at these lines.

    Case inputs (snappyHexMeshDict, top level)
    thinEdgeCapture
    {
        surfaces        (aircraft_Wing aircraft_Tail); // optional geometry
                                                       // names; default all
                                                       // triSurfaceMesh
        featureAngle    45;    // edges sharper than this bound a cap [deg]
        capCells        2;     // cells across the cap width
        minAspectRatio  50;    // cap length / width
        maxCapWidth     1e15;  // optional upper bound on the width [m]
        distanceCells   2;     // refine within this many cap cells of it
        maxLevel        14;    // highest level; thinner caps get this level
        intersectionLevel 9;   // optional level of the intersection lines;
                               // default: the level of the feature edges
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

void addThinEdgeCapture(
    const Foam::fvMesh& mesh,
    const Foam::dictionary& captureDict,
    const Foam::scalar level0Size,
    Foam::dictionary& geometryDict,
    Foam::dictionary& refinementRegions);

#endif
