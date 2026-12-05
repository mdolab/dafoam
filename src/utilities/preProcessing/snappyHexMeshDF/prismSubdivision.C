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

Description
    Split a thick layer of prisms into thinner layers near a wall while
    keeping the same surface mesh. See prismSubdivision.H for an example.

\*---------------------------------------------------------------------------*/

#include "fvMesh.H"
#include "OSspecific.H"
#include <cstdlib>
#include "layerParameters.H"
#include "volFields.H"
#include "cellCuts.H"
#include "syncTools.H"
#include "meshCutter.H"
#include "polyTopoChange.H"
#include "mapPolyMesh.H"
#include "motionSmoother.H"
#include "prismSubdivision.H"

using namespace Foam;

namespace
{
// A prism has one disjoint matching cap and one quad per bottom edge.
// Transition polyhedra are kept as neighbours; their volumes are never cut.
label oppositeCap(const fvMesh& mesh, label celli, label bottom)
{
    const face& base = mesh.faces()[bottom];
    const cell& faces = mesh.cells()[celli];
    if (faces.size() != base.size() + 2)
        return -1;
    label cap = -1;
    for (const label facei : faces)
    {
        if (facei == bottom)
            continue;
        const face& f = mesh.faces()[facei];
        label shared = 0;
        for (const label pointi : f)
            shared += base.found(pointi);
        if (!shared && f.size() == base.size() && cap == -1)
            cap = facei;
        else if (shared != 2 || f.size() != 4)
            return -1;
    }
    return cap;
}

// Collect the cells and lower caps of a continuous prism column from the wall.
bool trace(const fvMesh& mesh, label wall, labelList& cells, labelList& bottoms)
{
    label facei = wall;
    label celli = mesh.faceOwner()[facei];
    forAll(cells, i)
    {
        bottoms[i] = facei;
        cells[i] = celli;
        facei = oppositeCap(mesh, celli, facei);
        if (facei < 0)
            return false;
        // The last seed cap may adjoin the core on the neighbouring rank.
        if (!mesh.isInternalFace(facei))
            return i + 1 == cells.size() && mesh.boundaryMesh()[mesh.boundaryMesh().whichPatch(facei)].coupled();
        celli = mesh.faceOwner()[facei] == celli
            ? mesh.faceNeighbour()[facei]
            : mesh.faceOwner()[facei];
    }
    return true;
}

// Transfer edge cuts and face diagonals to the other copy of each processor face.
// The selected-cell constructor computes these only from locally cut cells.
void setParallelCuts(const fvMesh& mesh, const cellCuts& local, meshCutter& cutter, polyTopoChange& changes)
{
    boolList cutEdges(local.edgeIsCut());
    syncTools::syncEdgeList(mesh, cutEdges, orEqOp<bool>(), false);
    scalarField weights(mesh.nEdges(), Zero);
    forAll(weights, edgei) if (local.edgeIsCut()[edgei]) weights[edgei] = local.edgeWeight()[edgei] - 0.5;
    // Reversing an edge negates the signed distance from its midpoint.
    syncTools::syncEdgeList(mesh, weights, maxMagSqrEqOp<scalar>(), scalar(0), mapDistribute::transform(), flipOp());
    forAll(weights, edgei) weights[edgei] += 0.5;

    Map<edge> splits(local.faceSplitCut());
    labelList first(mesh.nBoundaryFaces(), -1), second(first);
    forAllConstIters(local.faceSplitCut(), iter)
    {
        const label facei = iter.key();
        if (mesh.isInternalFace(facei))
            continue;
        const labelList& edges = mesh.faceEdges()[facei];
        const label boundaryi = facei - mesh.nInternalFaces();
        first[boundaryi] = edges.find(local.getEdge(iter.val()[0]));
        second[boundaryi] = edges.find(local.getEdge(iter.val()[1]));
    }
    syncTools::swapBoundaryFaceList(mesh, first);
    syncTools::swapBoundaryFaceList(mesh, second);
    for (const polyPatch& patch : mesh.boundaryMesh())
    {
        if (!patch.coupled())
            continue;
        forAll(patch, i)
        {
            const label facei = patch.start() + i;
            const label b = facei - mesh.nInternalFaces();
            if (first[b] < 0)
                continue;
            const labelList& e = mesh.faceEdges()[facei];
            const edge diagonal(local.edgeToEVert(e[e.size() - 1 - first[b]]),
                                local.edgeToEVert(e[e.size() - 1 - second[b]]));
            if (!splits.insert(facei, diagonal) && splits[facei] != diagonal)
                FatalErrorInFunction << "Inconsistent coupled cut on " << patch.name() << exit(FatalError);
        }
    }
    const cellCuts synced(mesh, local.pointIsCut(), cutEdges, weights, splits, local.cellLoops(), local.nLoops(), local.cellAnchorPoints(), false);
    cutter.setRefinement(synced, changes);
}

}

bool subdividePrisms(fvMesh& mesh, const layerParameters& parameters, const label target, const scalar requestedGrowth, const dictionary& quality, const scalar minimumCoverage, const volScalarField& seedCounts, bitSet& rejected)
{

    const word instance = mesh.facesInstance();
    DynamicList<label> walls;
    DynamicList<bool> fullSeed;
    label seed = -1;
    forAll(parameters.numLayers(), patchi)
    {
        const label n = parameters.numLayers()[patchi];
        if (n <= 0)
            continue;
        if (seed != -1 && n != seed)
            FatalErrorInFunction << "Selected patches must use the same seed depth" << exit(FatalError);
        seed = n;
        const auto& patch = mesh.boundaryMesh()[patchi];
        forAll(patch, i)
        {
            walls.append(patch.start() + i);
            fullSeed.append(seedCounts.boundaryField()[patchi][i] >= seed);
        }
    }
    const label totalWalls = returnReduce(walls.size(), sumOp<label>());
    reduce(seed, maxOp<label>());
    if (!totalWalls || seed <= 0 || target <= seed)
        FatalErrorInFunction << "Target must exceed the positive seed depth" << exit(FatalError);

    // Compare to the same seed coordinates the cutter receives. ASCII output
    // may round the in-memory snappy coordinates when the trial mesh is read back.
    List<pointField> originalWalls(walls.size());
    forAll(walls, w)
        originalWalls[w] = mesh.faces()[walls[w]].points(mesh.points());

    // Assign extra subdivisions to the wall side first when the division is uneven.
    labelList subdivisions(seed);
    forAll(subdivisions, i) subdivisions[i] = target / seed + (i < target % seed);
    // A segment spans a consecutive range of final layers in its original seed.
    struct Segment
    {
        label seedIndex;
        label layers;
    };
    DynamicList<Segment> segments;
    forAll(subdivisions, i) segments.append(Segment {i, subdivisions[i]});
    boolList eligible(walls.size(), true);
    // Protect edges on selected wall faces, including edges shared by two patches.
    boolList protectedEdges(mesh.nEdges(), false);
    for (const label wall : walls)
        for (const label edgei : mesh.faceEdges(wall))
            protectedEdges[edgei] = true;
    syncTools::syncEdgeList(mesh, protectedEdges, orEqOp<bool>(), false);
    labelList origin(mesh.nCells(), -1);
    while (segments.size() < target)
    {
        const label depth = segments.size();
        labelList cells(depth), bottoms(depth);
        bitSet cutCells(mesh.nCells());
        Map<scalar> weights;
        forAll(walls, w)
        {
            if (rejected.test(w) || !fullSeed[w] || !eligible[w])
            {
                eligible[w] = false;
                continue;
            }
            if (!trace(mesh, walls[w], cells, bottoms))
            {
                eligible[w] = false;
                continue;
            }
            if (depth == seed)
            {
                forAll(cells, i)
                {
                    // Never continue a truncated column into a hexahedral core cell.
                    if (seedCounts[cells[i]] <= 0)
                        eligible[w] = false;
                    const face& base = mesh.faces()[bottoms[i]];
                    for (const label edgei : mesh.cellEdges(cells[i]))
                    {
                        const edge& e = mesh.edges()[edgei];
                        if (protectedEdges[edgei] && base.found(e.start()) != base.found(e.end()))
                            eligible[w] = false;
                    }
                }
                if (!eligible[w])
                    continue;
                for (const label c : cells)
                    origin[c] = w;
            }
            forAll(segments, level)
            {
                const Segment& segment = segments[level];
                if (segment.layers > 1)
                {
                    const label c = cells[level];
                    const face& base = mesh.faces()[bottoms[level]];
                    // Bisect the layer count at its geometric-series height.
                    const label lower = (segment.layers + 1) / 2;
                    const scalar logR = std::log(requestedGrowth);
                    const scalar fraction = mag(logR) < SMALL
                        ? scalar(lower) / segment.layers
                        : std::expm1(lower * logR) / std::expm1(segment.layers * logR);
                    cutCells.set(c);
                    for (const label edgei : mesh.cellEdges(c))
                    {
                        const edge& e = mesh.edges()[edgei];
                        const bool from = base.found(e.start());
                        if (from == base.found(e.end()))
                            continue;
                        // Store each common longitudinal edge once in mesh orientation.
                        const scalar value = from ? fraction : 1.0 - fraction;
                        auto iter = weights.find(edgei);
                        if (iter.good() && mag(iter() - value) > SMALL)
                            FatalErrorInFunction << "Inconsistent longitudinal edge " << edgei << exit(FatalError);
                        weights.set(edgei, value);
                    }
                }
            }
        }
        const labelList edges(weights.toc());
        scalarField fractions(edges.size());
        forAll(edges, i) fractions[i] = weights[edges[i]];
        // cellCuts can dump OBJ files to "." even with verbosity disabled.
        // Isolate just its constructor so all case I/O still uses the normal directory.
        const fileName previousDir(cwd());
        char scratch[] = "/tmp/snappyHexMeshDF-XXXXXX";
        if (!::mkdtemp(scratch) || !chDir(scratch))
            FatalErrorInFunction << "Cannot create diagnostic directory" << exit(FatalError);
        cellCuts cuts(mesh, cutCells.toc(), labelList(), edges, fractions, false);
        if (!chDir(previousDir) || !rmDir(scratch))
            FatalErrorInFunction << "Cannot clean diagnostic directory " << scratch << exit(FatalError);
        meshCutter cutter(mesh);
        polyTopoChange changes(mesh);
        if (Pstream::parRun())
            setParallelCuts(mesh, cuts, cutter, changes);
        else
            cutter.setRefinement(cuts, changes);
        autoPtr<mapPolyMesh> map = changes.changeMesh(mesh, false);
        labelList newOrigin(mesh.nCells(), -1);
        forAll(newOrigin, c) if (map().cellMap()[c] >= 0) newOrigin[c] = origin[map().cellMap()[c]];
        origin.transfer(newOrigin);
        mesh.updateMesh(map());
        if (map().hasMotionPoints())
            mesh.movePoints(map().preMotionPoints());
        for (label& wall : walls)
            wall = map().reverseFaceMap()[wall];
        DynamicList<Segment> next;
        for (const Segment& segment : segments)
        {
            const label lower = (segment.layers + 1) / 2;
            next.append(Segment {segment.seedIndex, lower});
            if (lower < segment.layers)
                next.append(Segment {segment.seedIndex, segment.layers - lower});
        }
        segments.transfer(next);
        Info << "Prism subdivision pass to " << segments.size() << " layers" << endl;
    }

    // Retry from the untouched seed when a cut violates the case quality limits.
    labelHashSet badFaces;
    motionSmoother::checkMesh(false, mesh, quality, badFaces);
    const label badCount = returnReduce(badFaces.size(), sumOp<label>());
    if (badCount)
    {
        const label before = returnReduce(label(rejected.count()), sumOp<label>());
        boolList badPoints(mesh.nPoints(), false);
        for (const label facei : badFaces)
            for (const label pointi : mesh.faces()[facei])
                badPoints[pointi] = true;
        syncTools::syncPointList(mesh, badPoints, orEqOp<bool>(), false);
        forAll(badPoints, pointi) if (badPoints[pointi]) for (const label c : mesh.pointCells()[pointi]) if (origin[c] >= 0) rejected.set(origin[c]);
        const label after = returnReduce(label(rejected.count()), sumOp<label>());
        Info << "Rejected " << badCount << " face reports; excluding "
             << after << " seed columns" << endl;
        if (after == before)
            FatalErrorInFunction << "Quality failure outside all candidate columns" << exit(FatalError);
        return false;
    }

    // Verify the new cap-to-cap connectivity before writing the final mesh.
    labelList cells(target), bottoms(target);
    labelList complete(mesh.boundaryMesh().size(), Zero);
    label finalFaceCount = 0;
    forAll(parameters.numLayers(), patchi) if (parameters.numLayers()[patchi] > 0)
        finalFaceCount += mesh.boundaryMesh()[patchi].size();
    if (finalFaceCount != walls.size())
        FatalErrorInFunction << "Wall face count changed" << exit(FatalError);
    scalar wallArea = 0, coveredArea = 0;
    forAll(walls, w)
    {
        const label wall = walls[w];
        const pointField& oldFace = originalWalls[w];
        const face& newFace = mesh.faces()[wall];
        if (oldFace.size() != newFace.size())
            FatalErrorInFunction << "Wall polygon changed" << exit(FatalError);
        // Face loops can rotate during remapping. Their ordered coordinates must match.
        label start = -1;
        forAll(newFace, j) if (mesh.points()[newFace[j]] == oldFace[0]) start = j;
        forAll(oldFace, j)
        {
            if (start == -1 || mesh.points()[newFace[(start + j) % newFace.size()]] != oldFace[j])
                FatalErrorInFunction << "Wall geometry changed" << exit(FatalError);
        }

        const scalar area = mag(mesh.faceAreas()[wall]);
        wallArea += area;
        if (!eligible[w] || !trace(mesh, wall, cells, bottoms))
            continue;
        // All counted cells must descend from the verified seed column.
        bool ownColumn = true;
        for (const label c : cells)
            ownColumn = ownColumn && origin[c] == w;
        if (ownColumn)
        {
            ++complete[mesh.boundaryMesh().whichPatch(wall)];
            coveredArea += area;
        }
    }
    label totalComplete = 0;
    for (label patchi = 0; patchi < mesh.boundaryMesh().nNonProcessor(); ++patchi)
    {
        if (parameters.numLayers()[patchi] <= 0)
            continue;
        const auto& patch = mesh.boundaryMesh()[patchi];
        const label count = returnReduce(complete[patchi], sumOp<label>());
        const label faces = returnReduce(patch.size(), sumOp<label>());
        totalComplete += count;
        Info << "Verified " << target << "-prism columns " << patch.name()
             << ": " << count << '/' << faces << nl;
    }
    reduce(coveredArea, sumOp<scalar>());
    reduce(wallArea, sumOp<scalar>());
    const scalar coverage = scalar(totalComplete) / totalWalls;
    Info << "Verified " << target << "-prism columns total: " << totalComplete
         << '/' << totalWalls << " (" << 100 * coverage << "%)" << endl;
    Info << "Verified coverage by selected wall area: " << 100 * coveredArea / wallArea << "%" << endl;
    if (coverage <= minimumCoverage)
        FatalErrorInFunction << "Prism coverage does not exceed " << minimumCoverage << exit(FatalError);
    mesh.setInstance(instance);
    if (!mesh.write())
        FatalErrorInFunction << "Mesh write failed" << exit(FatalError);
    return true;
}
