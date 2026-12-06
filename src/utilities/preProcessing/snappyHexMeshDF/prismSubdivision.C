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
#include "polyMeshGeometry.H"
#include "prismSubdivision.H"

using namespace Foam;

namespace
{
// A column cell is cut by splitting every edge that leaves its bottom face. That gives
// one closed loop when no other face crosses between bottom points and the rest more
// than twice. Side faces may span several bottom edges and the top may be several faces
// or taper onto the bottom, as at refinement transitions and where snappy's seed layer
// thins to zero. Other polyhedra are kept as neighbours; their volumes are never cut.
bool columnCell(const fvMesh& mesh, label celli, label bottom)
{
    const face& base = mesh.faces()[bottom];
    for (const label facei : mesh.cells()[celli])
    {
        if (facei == bottom)
            continue;
        const face& f = mesh.faces()[facei];
        label crossings = 0, onBase = 0;
        forAll(f, k)
        {
            onBase += base.found(f[k]);
            crossings += (base.found(f[k]) != base.found(f.nextLabel(k)));
        }
        if (crossings > 2 || onBase == f.size())
            return false;
    }
    return true;
}

// The single face of a column cell sharing no point with its bottom, or -1.
label oppositeCap(const fvMesh& mesh, label celli, label bottom)
{
    const face& base = mesh.faces()[bottom];
    label cap = -1;
    for (const label facei : mesh.cells()[celli])
    {
        if (facei == bottom)
            continue;
        bool shared = false;
        for (const label pointi : mesh.faces()[facei])
            shared = shared || base.found(pointi);
        if (!shared)
        {
            if (cap != -1)
                return -1;
            cap = facei;
        }
    }
    return cap;
}

// Collect the cells and lower caps of a continuous column from the wall. Cells below
// the top must have a single cap leading to the next cell; the top cell may taper.
bool trace(const fvMesh& mesh, label wall, labelList& cells, labelList& bottoms)
{
    label facei = wall;
    label celli = mesh.faceOwner()[facei];
    forAll(cells, i)
    {
        bottoms[i] = facei;
        cells[i] = celli;
        if (!columnCell(mesh, celli, facei))
            return false;
        if (i + 1 == cells.size())
            return true;
        facei = oppositeCap(mesh, celli, facei);
        if (facei < 0 || !mesh.isInternalFace(facei))
            return false;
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

bool subdividePrisms(fvMesh& mesh, const layerParameters& parameters, const label target, const scalar requestedGrowth, const dictionary& quality, const scalar minimumCoverage, const volScalarField& seedCounts, labelList& passLimit, const bool finalAttempt)
{

    const word instance = mesh.facesInstance();
    DynamicList<label> walls;
    DynamicList<bool> fullSeed;
    // Faces snappy did not extrude; with a single seed layer their wall cell is cut instead.
    DynamicList<bool> unextruded;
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
            unextruded.append(seedCounts.boundaryField()[patchi][i] <= 0);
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
    // Layers in a column after each bisection pass; a column stopped early keeps the
    // same graded cuts as the full stack, only fewer of them.
    DynamicList<label> layersAfter(1, seed);
    {
        labelList counts(subdivisions);
        while (counts.size() < target)
        {
            DynamicList<label> next;
            for (const label n : counts)
            {
                next.append((n + 1) / 2);
                if ((n + 1) / 2 < n)
                    next.append(n - (n + 1) / 2);
            }
            counts.transfer(next);
            layersAfter.append(counts.size());
        }
    }
    const label nPasses = layersAfter.size() - 1;
    // Each column starts with every pass allowed; a failed quality check lowers it.
    if (passLimit.empty())
        passLimit.setSize(walls.size(), nPasses);
    boolList eligible(walls.size(), true);
    // Protect edges on selected wall faces, including edges shared by two patches.
    boolList protectedEdges(mesh.nEdges(), false);
    for (const label wall : walls)
        for (const label edgei : mesh.faceEdges(wall))
            protectedEdges[edgei] = true;
    syncTools::syncEdgeList(mesh, protectedEdges, orEqOp<bool>(), false);
    labelList origin(mesh.nCells(), -1);
    label pass = 0;
    while (segments.size() < target)
    {
        const label depth = segments.size();
        labelList cells(depth), bottoms(depth);
        bitSet cutCells(mesh.nCells());
        Map<scalar> weights;
        forAll(walls, w)
        {
            if (passLimit[w] <= 0 || !(fullSeed[w] || (unextruded[w] && seed == 1)) || !eligible[w])
            {
                eligible[w] = false;
                continue;
            }
            // A column whose limit is reached keeps its cells; only active columns are traced.
            if (pass >= passLimit[w])
                continue;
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
                    if (fullSeed[w] && seedCounts[cells[i]] <= 0)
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
        // cellCuts warns and dumps three OBJ files for every cell whose anchors look
        // geometrically inconsistent, even with verbosity disabled, and still cuts it.
        // Silence its constructor, keep the files in a scratch directory, and report
        // only how many cells it flagged.
        const fileName previousDir(cwd());
        char scratch[] = "/tmp/snappyHexMeshDF-XXXXXX";
        if (!::mkdtemp(scratch) || !chDir(scratch))
            FatalErrorInFunction << "Cannot create diagnostic directory" << exit(FatalError);
        const int messageLevel = messageStream::level;
        messageStream::level = 0;
        // A failed stream state is fatal in OpenFOAM, so discard the text instead.
        struct discardBuffer : std::streambuf
        {
            int overflow(int c) override
            {
                return traits_type::not_eof(c);
            }
        } discard;
        std::streambuf* poutBuffer = Pout.stdStream().rdbuf(&discard);
        cellCuts cuts(mesh, cutCells.toc(), labelList(), edges, fractions, false);
        Pout.stdStream().rdbuf(poutBuffer);
        messageStream::level = messageLevel;
        label nFlagged = 0;
        for (const fileName& f : readDir(scratch))
            nFlagged += f.starts_with("anchors_");
        if (!chDir(previousDir) || !rmDir(scratch))
            FatalErrorInFunction << "Cannot clean diagnostic directory " << scratch << exit(FatalError);
        if (returnReduce(nFlagged, sumOp<label>()))
            Info << "Cut cells whose anchors cellCuts flagged as inconsistent (cut anyway): "
                 << returnReduce(nFlagged, sumOp<label>()) << endl;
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
        ++pass;
        Info << "Prism subdivision pass to " << segments.size() << " layers" << endl;
    }

    // Retry from the untouched seed when a cut violates the case quality limits.
    // Columns touching a bad face lose one bisection pass instead of the whole stack,
    // so a difficult column still gets as many graded layers as the limits allow.
    labelHashSet badFaces;
    motionSmoother::checkMesh(false, mesh, quality, badFaces);
    if (finalAttempt)
    {
        // After maxRetries, fall back to the seed only for severe faces: wrongly oriented,
        // non-orthogonality above 79 degrees or skewness above 6. Milder failures are kept.
        const scalar severeNonOrtho = 79, severeSkewness = 6;
        const labelList failed(badFaces.toc());
        const label nFailed = returnReduce(failed.size(), sumOp<label>());
        badFaces.clear();
        polyMeshGeometry::checkFacePyramids(false, 0, mesh, mesh.cellCentres(), mesh.points(), failed, List<labelPair>(), &badFaces);
        polyMeshGeometry::checkFaceDotProduct(false, severeNonOrtho, mesh, mesh.cellCentres(), mesh.faceAreas(), failed, List<labelPair>(), &badFaces);
        polyMeshGeometry::checkFaceSkewness(false, severeSkewness, severeSkewness, mesh, mesh.points(), mesh.cellCentres(), mesh.faceCentres(), mesh.faceAreas(), failed, List<labelPair>(), &badFaces);
        const label nMild = nFailed - returnReduce(badFaces.size(), sumOp<label>());
        if (nMild)
            WarningInFunction << "Keeping " << nMild << " faces that fail the quality limits after maxRetries"
                              << " but are not wrongly oriented, non-orthogonal above " << severeNonOrtho
                              << " degrees or skewed above " << severeSkewness << endl;
    }
    const label badCount = returnReduce(badFaces.size(), sumOp<label>());
    if (badCount)
    {
        // Blame the columns on either side of a bad face. When neither side can lose a
        // pass (a core cell or an already uncut column), the face was disturbed by cuts
        // in nearby columns, which split its edges and shift the cell centres, so blame
        // the columns around its points instead.
        // After maxRetries, every column that can change a severe face loses all passes,
        // so the next attempt restores the seed geometry there instead of keeping the face.
        bitSet implicated(walls.size());
        boolList badPoints(mesh.nPoints(), false);
        labelList sideOrigin(mesh.nBoundaryFaces(), -1);
        forAll(sideOrigin, b)
        {
            const label w = origin[mesh.faceOwner()[mesh.nInternalFaces() + b]];
            sideOrigin[b] = w >= 0 && passLimit[w] > 0 ? w : -1;
        }
        syncTools::swapBoundaryFaceList(mesh, sideOrigin);
        // The owner-pyramid check flags a coupled face only on the rank whose cell fails.
        // Share the flag so the other rank also blames the columns on its side.
        boolList remoteBad(mesh.nBoundaryFaces(), false);
        for (const label facei : badFaces)
            if (!mesh.isInternalFace(facei))
                remoteBad[facei - mesh.nInternalFaces()] = true;
        syncTools::swapBoundaryFaceList(mesh, remoteBad);
        forAll(remoteBad, b) if (remoteBad[b]) badFaces.insert(mesh.nInternalFaces() + b);
        // Points touched by a cut column in this attempt.
        boolList cutPoint(mesh.nPoints(), false);
        forAll(origin, c) if (origin[c] >= 0) for (const label pointi : mesh.cellPoints()[c]) cutPoint[pointi] = true;
        syncTools::syncPointList(mesh, cutPoint, orEqOp<bool>(), false);
        for (const label facei : badFaces)
        {
            label own = origin[mesh.faceOwner()[facei]];
            label nei = mesh.isInternalFace(facei) ? origin[mesh.faceNeighbour()[facei]] : -1;
            if (own >= 0 && passLimit[own] <= 0)
                own = -1;
            if (nei >= 0 && passLimit[nei] <= 0)
                nei = -1;
            if (own >= 0)
                implicated.set(own);
            if (nei >= 0)
                implicated.set(nei);
            // A column on the other rank is blamed there through its own copy of the face.
            const bool remote = !mesh.isInternalFace(facei) && sideOrigin[facei - mesh.nInternalFaces()] >= 0;
            if (!finalAttempt && (own >= 0 || nei >= 0 || remote))
                continue;
            const face& f = mesh.faces()[facei];
            bool nearCut = false;
            for (const label pointi : f)
                nearCut = nearCut || cutPoint[pointi];
            if (nearCut && !finalAttempt)
            {
                // Cuts touching the face points split its edges; blame those columns first.
                for (const label pointi : f)
                    badPoints[pointi] = true;
                continue;
            }
            // Cuts that only touch the owner or neighbour cell still move its centre through
            // its split faces. Their columns are all that can change the face, so blame them.
            // A remote neighbour is covered by the other rank's copy of the face.
            for (const label pointi : mesh.cellPoints()[mesh.faceOwner()[facei]])
                badPoints[pointi] = true;
            if (mesh.isInternalFace(facei))
                for (const label pointi : mesh.cellPoints()[mesh.faceNeighbour()[facei]])
                    badPoints[pointi] = true;
        }
        syncTools::syncPointList(mesh, badPoints, orEqOp<bool>(), false);
        forAll(badPoints, pointi) if (badPoints[pointi]) for (const label c : mesh.pointCells()[pointi]) if (origin[c] >= 0) implicated.set(origin[c]);
        label lowered = 0;
        for (const label w : implicated)
        {
            if (passLimit[w] > 0)
            {
                passLimit[w] = finalAttempt ? 0 : passLimit[w] - 1;
                ++lowered;
            }
        }
        reduce(lowered, sumOp<label>());
        label uncut = 0;
        for (const label limit : passLimit)
            uncut += (limit <= 0);
        reduce(uncut, sumOp<label>());
        Info << "Rejected " << badCount << " face reports; " << (finalAttempt ? "removed all passes from " : "lowered the pass limit of ")
             << lowered << " seed columns (" << uncut << " left uncut)" << endl;
        if (lowered)
            return false;
        // No cut column can change these faces, so they already fail in the seed mesh.
        WarningInFunction << "No cut column affects the " << badCount
                          << " bad faces; keeping them from the seed mesh" << endl;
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
    labelList partialCounts(nPasses + 1, Zero);
    label unextrudedComplete = 0, unextrudedTotal = 0;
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
        unextrudedTotal += unextruded[w];
        if (!eligible[w])
            continue;
        if (passLimit[w] <= 0)
            continue;
        if (passLimit[w] < nPasses)
        {
            ++partialCounts[passLimit[w]];
            continue;
        }
        if (!trace(mesh, wall, cells, bottoms))
            continue;
        // All counted cells must descend from the verified seed column.
        bool ownColumn = true;
        for (const label c : cells)
            ownColumn = ownColumn && origin[c] == w;
        if (ownColumn)
        {
            unextrudedComplete += unextruded[w];
            ++complete[mesh.boundaryMesh().whichPatch(wall)];
            coveredArea += area;
        }
    }
    reduce(partialCounts, sumOp<labelList>());
    Info << "Unextruded wall faces whose wall cell received the full stack: "
         << returnReduce(unextrudedComplete, sumOp<label>()) << '/' << returnReduce(unextrudedTotal, sumOp<label>()) << nl;
    for (label p = 1; p < nPasses; ++p)
        Info << "Partially subdivided columns with " << layersAfter[p] << " layers: " << partialCounts[p] << nl;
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

    // Report how far the wall-adjacent cell centres sit from their wall faces.
    scalarField distance(walls.size());
    forAll(walls, w)
    {
        const label facei = walls[w];
        const vector n = mesh.faceAreas()[facei] / mag(mesh.faceAreas()[facei]);
        distance[w] = mag((mesh.cellCentres()[mesh.faceOwner()[facei]] - mesh.faceCentres()[facei]) & n);
    }
    List<scalarField> gathered(Pstream::nProcs());
    gathered[Pstream::myProcNo()] = distance;
    Pstream::allGatherList(gathered);
    scalarField all(ListListOps::combine<scalarField>(gathered, accessOp<scalarField>()));
    Foam::sort(all);
    const scalar median = all[all.size() / 2];
    label far = 0;
    for (const scalar d : all)
        far += (d > 10 * median);
    Info << "Near-wall cell centre distance: min " << all.first() << " mean " << average(all)
         << " median " << median << " p99 " << all[label(0.99 * (all.size() - 1))]
         << " max " << all.last() << nl
         << "Near-wall cells farther than 10x the median distance: " << far << '/' << all.size() << endl;
    if (coverage <= minimumCoverage)
        WarningInFunction << "Prism coverage " << coverage << " does not exceed minimumCoverage "
                          << minimumCoverage << endl;
    mesh.setInstance(instance);
    if (!mesh.write())
        FatalErrorInFunction << "Mesh write failed" << exit(FatalError);
    return true;
}
