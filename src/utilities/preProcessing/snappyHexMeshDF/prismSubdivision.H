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

    For each wall face with a complete seed, and with a single seed layer
    also for each face snappy left unextruded whose wall cell is
    prism-shaped, the cutter divides the edges
    running away from the wall and connects the cuts across the prism.
    With a single seed layer, a cell that touches the wall only along edges
    or at points (where snappy stops extruding) is also cut, from its wall
    points, so the neighbouring layers carry through the corner.
    The initial trial uses these face and edge fans. Wall faces left with
    zero layers or whose cut passes are exhausted request a seed opening.
    The repaired seed must pass the subdivision checks before it is written.
    Openings follow connected unextruded faces and preserve the fan
    around intersections of distinct selected patches.
    The initial cap displacement is half the local core depth (cell volume
    divided by exposed wall area), limited by the shortest incident wall
    edge. The original wall vertices stay fixed. Poor openings are halved
    or locally disabled. The cap between an opened stack and its
    core neighbour must meet prismSubdivision.minVolRatio. A partial stack
    or one recovered seed layer can satisfy this check. If a cut creates poor
    cells, the cutter retries from the seed mesh with fewer bisection passes
    in the affected columns. Near convergence it can go straight to a single
    pass around a remaining hard failure. After maxRetries, a face that is wrongly
    oriented, non-orthogonal above 79 degrees or skewed above 6 makes every
    column that can change it fall back to its seed. Milder failures, faces
    already bad in the seed mesh and a coverage below minimumCoverage are
    kept with a warning. The near-wall cell centre distance is reported at
    the end. For single-seed cases, a final pass scans uncut wall-face
    and edge-only contacts for terminating neighbouring interfaces. It
    tries conforming cuts along these interfaces independently of the
    target count, checks trial mesh quality, and limits the measured
    axial volume ratio using the same prismSubdivision.minVolRatio.
    Final diagnostics include remaining gaps and the maximum adjacent
    volume ratio, including coupled faces, before and after gap repair.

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
      minVolRatio        Minimum smaller/larger adjacent cell volume ratio
                         for seed and final gap repair (default 0.1, range
                         (0, 1]). For example, 0.01 permits a 100-fold jump.
                         meshQualityControls still applies independently.
      gapRepair          Fill remaining near-wall gaps after single-seed subdivision
                         (default true). Seed repair runs independently.
      gapRepairMaxIter   Maximum outer gap-repair sweeps (positive integer,
                         or -1 to continue until no further repair, the default).
      minimumCoverage    Fraction of selected wall faces that should have
                         a complete column (default 0.90). Each face counts
                         once. A lower coverage gives a warning.
      maxMildFaces       Early acceptance budget for mild non-orthogonality
                         or skewness (default 16 face reports across all ranks).
                         When within budget, limits of 70 to 75 degrees or 4
                         to 4.5 skewness may relax to 75 or 4.5, respectively.
                         Stricter limits and all volume checks still apply.
                         Set to zero to disable early acceptance.
      maxRetries         Quality retries allowed after the first attempt
                         (default 20). Retries reduce the cut depth of
                         columns at bad faces. After that, columns
                         near severe faces (see above) return to the seed.
      meshQualityControls
                         Optional overrides for the inherited seed-mesh
                         quality limits, such as maxNonOrtho for the
                         maximum allowed face non-orthogonality in degrees.

Function inputs
    workingMesh      Owned working mesh; accepted gap batches replace it.
    parameters       Resolved patch selection and seed counts from snappy.
    target           Value of targetLayers.
    requestedGrowth  Value of growthRatio.
    maxVolumeJump    Reciprocal of prismSubdivision.minVolRatio.
    gapRepair        Enable the final gap-filling pass.
    gapRepairMaxIter Maximum number of gap-repair sweeps (-1 for unlimited).
    maxMildFaces     Face-report budget for early quality acceptance.
    quality          Mesh quality limits after applying the overrides.
    minimumCoverage  Required full-column face fraction described above.
    seedCounts       Snappy's nSurfaceLayers field. It records the achieved
                     depth at each wall face and identifies extruded cells.
    state            Per-column bisection limits, original cell addressing
                     and cap geometry carried across seed reloads.
    finalAttempt     Keep mild quality failures and remove every pass from
                     the columns that can change a severe face instead of
                     lowering them by one.
                     Returns false when seed openings or column passes need a retry.
                     Bad faces that no cut column affects (already bad in
                     the seed) and low coverage give warnings, not errors.

SourceFiles
    prismSubdivision.C

\*---------------------------------------------------------------------------*/

#ifndef prismSubdivision_H
#define prismSubdivision_H

#include "volFields.H"
#include "layerParameters.H"
#include "bitSet.H"
#include "Map.H"

namespace Foam
{
class meshStageTiming;
}

// State shared by retries on fresh copies of the same seed mesh.
struct prismSubdivisionState
{
    Foam::labelList passLimit;
    Foam::labelList openingReductions;
    Foam::Map<Foam::label> pointPassLimits;
    Foam::labelList originalPointCells;
    Foam::label mildSkewCorrections = 0;
    Foam::boolList gaps;
    Foam::Map<Foam::pointField> previousCaps;
    bool repair = false;
    bool seedReady = false;
};

// Subdivide complete snapped-wall prism columns without moving the wall mesh.
bool subdividePrisms(
    Foam::autoPtr<Foam::fvMesh>& workingMesh,
    const Foam::layerParameters& parameters,
    const Foam::label target,
    const Foam::scalar requestedGrowth,
    const Foam::scalar maxVolumeJump,
    const bool gapRepair,
    const Foam::label gapRepairMaxIter,
    const Foam::label maxMildFaces,
    const Foam::dictionary& quality,
    const Foam::scalar minimumCoverage,
    const Foam::volScalarField& seedCounts,
    prismSubdivisionState& state,
    Foam::meshStageTiming& timing,
    const bool finalAttempt);

#endif
