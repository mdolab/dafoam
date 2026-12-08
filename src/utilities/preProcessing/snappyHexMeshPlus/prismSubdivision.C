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
#include "layerParameters.H"
#include "volFields.H"
#include "cellCuts.H"
#include "addPatchCellLayer.H"
#include "syncTools.H"
#include "meshCutter.H"
#include "polyTopoChange.H"
#include "mapPolyMesh.H"
#include "polyMeshGeometry.H"
#include "prismSubdivision.H"
#include "meshStageTiming.H"
#include "prismGapRepair.H"
#include "motionSmoother.H"
#include "cyclicPolyPatch.H"
#include "processorCyclicPolyPatch.H"

using namespace Foam;

namespace
{
// A column cell is cut by splitting every edge that leaves its bottom face. That gives
// one closed loop when no other face crosses between bottom points and the rest more
// than twice. Side faces may span several bottom edges and the top may be several faces
// or taper onto the bottom, as at refinement transitions and where snappy's seed layer
// thins to zero. Other polyhedra are kept as neighbours; their volumes are never cut.
// The base is the bottom face's points, or the wall points of a cell that touches the
// wall only along edges or at points (bottom -1); the same test applies to both.
bool columnCell(const fvMesh& mesh, label celli, const labelUList& base, label bottom)
{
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

// The single face of a column cell sharing no point with its base, or -1.
label oppositeCap(const fvMesh& mesh, label celli, const labelUList& base, label bottom)
{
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
// The column starts at celli on the face bottom, or on the wall points wallBase when
// bottom is -1; bottoms[0] is then -1 and every higher level starts on a face.
bool trace(const fvMesh& mesh, label celli, label bottom, const labelUList& wallBase, labelList& cells, labelList& bottoms)
{
    label facei = bottom;
    forAll(cells, i)
    {
        bottoms[i] = facei;
        cells[i] = celli;
        const labelUList& base = facei >= 0 ? labelUList(mesh.faces()[facei]) : wallBase;
        if (!columnCell(mesh, celli, base, facei))
            return false;
        if (i + 1 == cells.size())
            return true;
        facei = oppositeCap(mesh, celli, base, facei);
        if (facei < 0 || !mesh.isInternalFace(facei))
            return false;
        celli = mesh.faceOwner()[facei] == celli
            ? mesh.faceNeighbour()[facei]
            : mesh.faceOwner()[facei];
    }
    return true;
}

// Column of a selected wall face, starting from the cell that owns it.
bool trace(const fvMesh& mesh, label wall, labelList& cells, labelList& bottoms)
{
    return trace(mesh, mesh.faceOwner()[wall], wall, mesh.faces()[wall], cells, bottoms);
}

// Verify a continuous target-depth stack without counting unrelated core cells.
bool fullWallColumn(const fvMesh& mesh, label wall, label w, const labelList& origin, labelList& cells, labelList& bottoms)
{
    if (origin[mesh.faceOwner()[wall]] != w || !trace(mesh, wall, cells, bottoms))
        return false;
    for (const label c : cells)
        if (origin[c] != w)
            return false;
    return true;
}

// Measure coverage and wall-normal owner-centre distances on the supplied mesh.
// Return the fraction of selected wall faces with verified complete stacks.
scalar reportWallStatistics(const fvMesh& mesh, const labelUList& walls, const boolList& completeWall, const layerParameters& parameters, label target, label totalWalls)
{
    labelList complete(mesh.boundaryMesh().size(), Zero);
    scalar wallArea = 0, coveredArea = 0;
    forAll(walls, w)
    {
        const label wall = walls[w];
        const scalar area = mag(mesh.faceAreas()[wall]);
        wallArea += area;
        if (completeWall[w])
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
    return coverage;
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

// Give a terminated single-layer seed a cap on the fluid side of the wall.
// Each opened vertex has two copies: the original on the surface and a new
// one used by the core. Existing tapered layer sides acquire the missing
// corner, and a face with no seed cell receives a cell between wall and cap.
bool openSeed(
    fvMesh& mesh,
    DynamicList<label>& walls,
    const DynamicList<bool>& unextruded,
    boolList& layerCell,
    const dictionary& quality,
    prismSubdivisionState& state,
    const scalar maxVolumeJump,
    Map<label>& capWall,
    labelList& originalCells)
{
    labelList& openingReductions = state.openingReductions;
    const label np = mesh.nPoints();
    boolList surface(np, false), core(np, false), selected(mesh.nFaces(), false);
    vectorField normal(np, Zero), constraint(np, Zero);
    scalarField length(np, GREAT);
    for (const label fi : walls)
    {
        selected[fi] = true;
        const face& f = mesh.faces()[fi];
        const vector n = -normalised(mesh.faceAreas()[fi]);
        forAll(f, j)
        {
            const label p = f[j];
            surface[p] = true;
            normal[p] += n;
            length[p] = min(length[p], mag(mesh.points()[p] - mesh.points()[f.nextLabel(j)]));
            length[p] = min(length[p], mag(mesh.points()[p] - mesh.points()[f.prevLabel(j)]));
        }
    }
    // Seed openings start at wall faces the face/edge cutter could not cover.
    // Estimate available normal depth from the core volume and all its exposed
    // wall faces, including split wall polygons belonging to the same cell.
    scalarField exposedArea(mesh.nCells(), Zero), room(np, GREAT);
    forAll(walls, w) if (unextruded[w])
        exposedArea[mesh.faceOwner()[walls[w]]] += mag(mesh.faceAreas()[walls[w]]);
    boolList gapPoint(np, false);
    forAll(walls, w)
    {
        if (!unextruded[w])
            continue;
        const label c = mesh.faceOwner()[walls[w]];
        for (const label p : mesh.faces()[walls[w]])
        {
            gapPoint[p] = gapPoint[p] || state.gaps[w];
            room[p] = min(room[p], mesh.cellVolumes()[c] / exposedArea[c]);
        }
    }
    syncTools::syncPointList(mesh, gapPoint, orEqOp<bool>(), false);
    syncTools::syncPointList(mesh, room, minEqOp<scalar>(), scalar(GREAT));
    // The existing edge fan follows the intersection of distinct selected
    // patches. An averaged displacement there would pinch a well-graded fan.
    labelList firstPatch(np, labelMax), lastPatch(np, -1);
    for (const label fi : walls)
    {
        const label patch = mesh.boundaryMesh().whichPatch(fi);
        for (const label p : mesh.faces()[fi])
        {
            firstPatch[p] = min(firstPatch[p], patch);
            lastPatch[p] = max(lastPatch[p], patch);
        }
    }
    syncTools::syncPointList(mesh, firstPatch, minEqOp<label>(), labelMax);
    syncTools::syncPointList(mesh, lastPatch, maxEqOp<label>(), label(-1));
    boolList seam(np, false);
    forAll(firstPatch, p) if (firstPatch[p] < lastPatch[p]) for (const label c : mesh.pointCells()[p]) for (const label q : mesh.cellPoints()[c]) seam[q] = true;
    syncTools::syncPointList(mesh, seam, orEqOp<bool>(), false);

    // A hole can occupy several unextruded polygons. Opening just one corner
    // of its neighbour creates a sliver. Follow connected unextruded faces
    // up to the extruded perimeter or a protected patch junction.
    bool grew;
    do
    {
        grew = false;
        forAll(walls, w)
        {
            if (!unextruded[w])
                continue;
            const face& f = mesh.faces()[walls[w]];
            bool active = false;
            for (const label p : f)
                active = active || (gapPoint[p] && !seam[p]);
            if (!active)
                continue;
            for (const label p : f)
                if (!seam[p] && !gapPoint[p])
                {
                    gapPoint[p] = true;
                    grew = true;
                }
        }
        syncTools::syncPointList(mesh, gapPoint, orEqOp<bool>(), false);
        reduce(grew, orOp<bool>());
    } while (grew);
    // A core-only rank can share the same point without owning a wall face.
    boolList keep(surface);
    syncTools::syncPointList(mesh, surface, orEqOp<bool>(), false);
    forAll(surface, p)
    {
        if (surface[p])
            for (const label c : mesh.pointCells(p))
                if (!layerCell[c])
                {
                    core[p] = true;
                    break;
                }
    }
    syncTools::syncPointList(mesh, core, orEqOp<bool>(), false);
    if (!returnReduce(core.found(true), orOp<bool>()))
        return true;
    syncTools::syncPointList(mesh, normal, plusEqOp<vector>(), vector(Zero));
    syncTools::syncPointList(mesh, length, minEqOp<scalar>(), scalar(GREAT));

    // At the symmetry plane the cap must move in the plane. Preserve other
    // physical boundaries unless they are locally planar as well.
    for (const polyPatch& patch : mesh.boundaryMesh())
        if (!patch.coupled())
            forAll(patch, i)
            {
                const label fi = patch.start() + i;
                if (!selected[fi])
                    for (const label p : mesh.faces()[fi])
                        constraint[p] += normalised(mesh.faceAreas()[fi]);
            }
    syncTools::syncPointList(mesh, constraint, plusEqOp<vector>(), vector(Zero));
    indirectPrimitivePatch pp(IndirectList<face>(mesh.faces(), walls), mesh.points());
    const globalIndex globalFaces(mesh.nFaces());
    const auto edgeFaces = addPatchCellLayer::globalEdgeFaces(mesh, globalFaces, pp);
    labelList sidePatch, sideZone, inflate;
    boolList sideFlip;
    label nPatches;
    Map<label> procToPatch, patchToProc;
    addPatchCellLayer::calcExtrudeInfo(true, mesh, globalFaces, edgeFaces, pp, sidePatch, nPatches, procToPatch, patchToProc, sideZone, sideFlip, inflate);
    // A string of shared edges between the same two wall polygons would add
    // several faces between the same cells. Keep the original fan on that
    // string, as well as at non-manifold or unsupported processor junctions.
    boolList skip(np, false);
    // Preserve the paired interface when repairing a tapered wall seed.
    for (const polyPatch& patch : mesh.boundaryMesh())
        if (isA<cyclicPolyPatch>(patch) || isA<processorCyclicPolyPatch>(patch))
            for (label p : patch.meshPoints())
                skip[p] = true;
    forAll(pp.edges(), i)
    {
        const edge& e = pp.edges()[i];
        const label a = pp.meshPoints()[e.start()], b = pp.meshPoints()[e.end()];
        if (!core[a] || !core[b])
            continue;
        bool unsupported = edgeFaces[i].size() > 2 || sidePatch[i] >= mesh.boundaryMesh().size()
            || (pp.edgeFaces()[i].size() == 1 && sidePatch[i] < 0);
        // calcExtrudeInfo indexes remote patches by rank. When an ordinary
        // and a processor-cyclic patch share a neighbour it can return the
        // transformed patch for a physical edge. Keep that edge tapered.
        if (!unsupported && sidePatch[i] >= 0
            && isA<processorCyclicPolyPatch>(mesh.boundaryMesh()[sidePatch[i]]))
            unsupported = true;
        if (edgeFaces[i].size() == 2)
        {
            const label w = pp.edgeFaces()[i][0];
            const label other = edgeFaces[i][0] == globalFaces.toGlobal(walls[w])
                ? edgeFaces[i][1]
                : edgeFaces[i][0];
            for (const label edgej : pp.faceEdges()[w])
                if (edgej != i && edgeFaces[edgej].found(other))
                    unsupported = true;
        }
        if (unsupported)
        {
            skip[a] = true;
            skip[b] = true;
        }
    }
    // An existing side must have a single wall-to-cap transition at the
    // point being opened. More complex sides keep their seed connectivity.
    boolList sideFace(mesh.nFaces(), false);
    forAll(mesh.faces(), fi)
    {
        if (selected[fi])
            continue;
        const face& f = mesh.faces()[fi];
        for (const label p : f)
            sideFace[fi] = sideFace[fi] || (surface[p] && !core[p]);
        if (sideFace[fi])
        {
            forAll(f, j) if (surface[f.prevLabel(j)] == surface[f.nextLabel(j)])
                skip[f[j]] = true;
        }
    }
    if (openingReductions.empty())
        openingReductions.setSize(np, 0);
    syncTools::syncPointList(mesh, openingReductions, maxEqOp<label>(), label(0));
    const label maxReductions = 4;
    forAll(skip, p) if (openingReductions[p] >= maxReductions) skip[p] = true;
    forAll(normal, p)
    {
        const vector n = normalised(constraint[p]);
        normal[p] -= (normal[p] & n) * n;
        if (mag(normal[p]) < SMALL)
            skip[p] = true;
    }
    for (const polyPatch& patch : mesh.boundaryMesh())
        if (!patch.coupled())
            forAll(patch, i)
            {
                const label fi = patch.start() + i;
                if (!selected[fi])
                    for (const label p : mesh.faces()[fi])
                        if (mag(vector(normalised(normal[p])) & vector(normalised(mesh.faceAreas()[fi]))) > SMALL)
                            skip[p] = true;
            }
    syncTools::syncPointList(mesh, skip, orEqOp<bool>(), false);
    labelList cap(np, -1);
    polyTopoChange changes(mesh);
    label nOpen = 0;
    forAll(cap, p) if (gapPoint[p] && core[p] && !skip[p] && !seam[p])
    {
        // An even split leaves comparable volumes on the two sides of a flat cap.
        const scalar height = std::ldexp(min(length[p], 0.5 * room[p]), -openingReductions[p]);
        cap[p] = changes.addPoint(mesh.points()[p] + height * normalised(normal[p]), p, -1, true);
        ++nOpen;
    }
    if (!returnReduce(nOpen, sumOp<label>()))
        return true;

    labelList wallCells(walls.size());
    DynamicList<label> added;
    forAll(walls, w)
    {
        const label fi = walls[w];
        const label own = mesh.faceOwner()[fi];
        wallCells[w] = own;
        if (!unextruded[w])
            continue;
        face top(mesh.faces()[fi]);
        bool opened = false;
        for (label& p : top)
            if (cap[p] >= 0)
            {
                p = cap[p];
                opened = true;
            }
        if (!opened)
            continue;
        DynamicList<label> zones;
        changes.cellZones(own, zones);
        const label celli = changes.addCell(-1, -1, -1, own, zones);
        added.append(celli);
        wallCells[w] = celli;
        DynamicList<bool> flips;
        changes.faceZones(fi, zones, flips);
        changes.modifyFace(mesh.faces()[fi], fi, celli, -1, false, mesh.boundaryMesh().whichPatch(fi), zones, flips);
        const label capFace = changes.addFace(top, own, celli, -1, -1, fi, false, -1, -1, false);
        capWall.insert(capFace, w);
    }

    forAll(mesh.faces(), fi)
    {
        if (selected[fi])
            continue;
        const face& f = mesh.faces()[fi];
        bool affected = false;
        for (const label p : f)
            affected = affected || cap[p] >= 0;
        if (!affected)
            continue;
        DynamicList<label> verts;
        forAll(f, j)
        {
            const label p = f[j];
            if (cap[p] < 0)
            {
                verts.append(p);
                continue;
            }
            // A side triangle spans a wall edge and the existing cap point.
            // Insert the missing longitudinal edge in its original winding.
            if (sideFace[fi] && surface[f.prevLabel(j)])
            {
                verts.append(p);
                keep[p] = true;
            }
            verts.append(cap[p]);
            if (sideFace[fi] && surface[f.nextLabel(j)])
            {
                verts.append(p);
                keep[p] = true;
            }
        }
        DynamicList<label> zones;
        DynamicList<bool> flips;
        changes.faceZones(fi, zones, flips);
        changes.modifyFace(face(verts), fi, mesh.faceOwner()[fi], mesh.isInternalFace(fi) ? mesh.faceNeighbour()[fi] : -1, false, mesh.boundaryMesh().whichPatch(fi), zones, flips);
    }

    // A wall edge with both ends formerly collapsed had no side face.
    forAll(pp.edges(), i)
    {
        const edge& e = pp.edges()[i];
        label a = pp.meshPoints()[e[0]], b = pp.meshPoints()[e[1]];
        if (!core[a] || !core[b] || (cap[a] < 0 && cap[b] < 0))
            continue;
        const labelList& adj = pp.edgeFaces()[i];
        const label w = adj[0];
        if (mesh.faces()[walls[w]].edgeDirection(edge(a, b)) < 0)
            Foam::Swap(a, b);
        DynamicList<label> verts;
        verts.append(b);
        verts.append(a);
        if (cap[a] >= 0)
            verts.append(cap[a]);
        if (cap[b] >= 0)
            verts.append(cap[b]);
        face f(verts);
        label own = wallCells[w], nei = adj.size() == 2 ? wallCells[adj[1]] : -1;
        if (nei >= 0 && own > nei)
        {
            Foam::Swap(own, nei);
            f.flip();
        }
        // calcExtrudeInfo supplies a zone flip in patch-edge orientation.
        const edge patchEdge(pp.meshPoints()[e[0]], pp.meshPoints()[e[1]]);
        const bool zoneFlip = sideZone[i] >= 0 && (sideFlip[i] != (f.edgeDirection(patchEdge) < 0));
        changes.addFace(f, own, nei, -1, -1, inflate[i], false, nei < 0 ? sidePatch[i] : -1, sideZone[i], zoneFlip);
    }
    // A rank holding only core faces no longer uses its old surface point.
    forAll(cap, p) if (cap[p] >= 0 && !keep[p]) changes.removePoint(p, -1);
    autoPtr<mapPolyMesh> map = changes.changeMesh(mesh, false);
    mesh.updateMesh(map());
    if (map().hasMotionPoints())
        mesh.movePoints(map().preMotionPoints());
    if (!state.seedReady)
        originalCells = map().cellMap();
    for (label& fi : walls)
        fi = map().reverseFaceMap()[fi];
    boolList newLayer(mesh.nCells(), false);
    forAll(newLayer, c) if (map().cellMap()[c] >= 0) newLayer[c] = layerCell[map().cellMap()[c]];
    for (const label c : added)
        newLayer[map().reverseCellMap()[c]] = true;
    layerCell.transfer(newLayer);

    Map<label> mappedCaps;
    forAllConstIters(capWall, iter)
        mappedCaps.insert(map().reverseFaceMap()[iter.key()], iter.val());
    capWall.transfer(mappedCaps);

    // Halve openings around poor seed faces before attempting any cuts.
    // Replaying the accepted openings gives every cut retry the same topology.
    if (!state.seedReady)
    {
        labelHashSet bad;
        motionSmoother::checkMesh(false, mesh, quality, bad);
        boolList moved(mesh.nPoints(), false), badPoint(mesh.nPoints(), false);
        forAll(cap, p) if (cap[p] >= 0) moved[map().reversePointMap()[cap[p]]] = true;
        for (const label fi : bad)
        {
            bool onFace = false;
            for (const label p : mesh.faces()[fi])
                if (moved[p])
                {
                    badPoint[p] = true;
                    onFace = true;
                }
            if (!onFace)
            {
                for (const label p : mesh.cellPoints(mesh.faceOwner()[fi]))
                    badPoint[p] = true;
                if (mesh.isInternalFace(fi))
                    for (const label p : mesh.cellPoints(mesh.faceNeighbour()[fi]))
                        badPoint[p] = true;
            }
        }
        // If even one layer is too small for its neighbour, shrinking the
        // opening would make the jump worse. Restore the original fan there.
        boolList tooThin(mesh.nPoints(), false);
        forAllConstIters(capWall, iter)
        {
            const label fi = iter.key(), w = iter.val();
            const label seedCell = mesh.faceOwner()[walls[w]];
            const label coreCell = mesh.faceOwner()[fi] == seedCell
                ? mesh.faceNeighbour()[fi]
                : mesh.faceOwner()[fi];
            const scalar coreVolume = mesh.cellVolumes()[coreCell];
            const scalar seedVolume = mesh.cellVolumes()[seedCell];
            if (coreVolume > maxVolumeJump * seedVolume)
                for (const label p : mesh.faces()[walls[w]])
                    tooThin[p] = true;
            else if (seedVolume > maxVolumeJump * coreVolume)
                for (const label p : mesh.faces()[walls[w]])
                    badPoint[p] = true;
        }
        syncTools::syncPointList(mesh, badPoint, orEqOp<bool>(), false);
        syncTools::syncPointList(mesh, tooThin, orEqOp<bool>(), false);
        label rejected = 0;
        forAll(cap, p)
        {
            if (cap[p] < 0)
                continue;
            const label original = map().reversePointMap()[p];
            if (keep[p] && tooThin[original])
                openingReductions[p] = maxReductions;
            else if (badPoint[map().reversePointMap()[cap[p]]] || (keep[p] && badPoint[original]))
                ++openingReductions[p];
            else
                continue;
            ++rejected;
        }
        reduce(rejected, sumOp<label>());
        if (rejected)
            return false;
    }
    return true;
}
}

bool subdividePrisms(autoPtr<fvMesh>& workingMesh, const layerParameters& parameters, const label target, const scalar requestedGrowth, const scalar maxVolumeJump, const bool gapRepair, const label gapRepairMaxIter, const label maxMildFaces, const dictionary& quality, const scalar minimumCoverage, const volScalarField& seedCounts, prismSubdivisionState& state, meshStageTiming& timing, const bool finalAttempt)
{

    fvMesh& mesh = workingMesh();
    labelList& passLimit = state.passLimit;
    Map<label> capWall;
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

    boolList layerCell(mesh.nCells(), false);
    forAll(layerCell, c) layerCell[c] = seedCounts[c] > 0;
    List<labelList> originalBase(state.repair ? walls.size() : 0);
    if (state.repair)
        forAll(walls, w) if (unextruded[w]) originalBase[w] = mesh.faces()[walls[w]];
    labelList originalCells;
    if (state.repair && !openSeed(mesh, walls, unextruded, layerCell, quality, state, maxVolumeJump, capWall, originalCells))
        return false;

    const bool rebuiltSeed = state.repair && !state.seedReady;
    state.seedReady = true;
    boolList hasSeed(walls.size(), false);
    forAll(walls, w) hasSeed[w] = layerCell[mesh.faceOwner()[walls[w]]];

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
    // Protect edges on selected wall faces, including edges shared by two patches.
    boolList protectedEdges(mesh.nEdges(), false);
    for (const label wall : walls)
        for (const label edgei : mesh.faceEdges(wall))
            protectedEdges[edgei] = true;
    syncTools::syncEdgeList(mesh, protectedEdges, orEqOp<bool>(), false);

    // Where snappy stops extruding, the wall points along the layer edge stay on the wall.
    // A cell above them then touches the wall only along edges or at points, with no wall
    // face, so no face column reaches it and it stays one thick cell between the cut
    // stacks. With a single seed layer, such a cell becomes a column anchored on its wall
    // points: its edges leaving them are cut at the same graded fractions, which carries
    // the neighbouring fans through the corner. Columns 0..walls.size()-1 are faces, the
    // rest are these cells, stored as the lowest cell and its wall points.
    DynamicList<label> pointColumnCells;
    DynamicList<labelList> pointColumnBases;
    if (seed == 1)
    {
        boolList wallPoint(mesh.nPoints(), false);
        boolList wallCell(mesh.nCells(), false);
        for (const label wall : walls)
        {
            wallCell[mesh.faceOwner()[wall]] = true;
            for (const label pointi : mesh.faces()[wall])
                wallPoint[pointi] = true;
        }
        // A wall edge may lie on a processor boundary with its faces on the other rank.
        syncTools::syncPointList(mesh, wallPoint, orEqOp<bool>(), false);
        forAll(wallCell, celli)
        {
            if (wallCell[celli])
                continue;
            DynamicList<label> base;
            for (const label pointi : mesh.cellPoints(celli))
                if (wallPoint[pointi])
                    base.append(pointi);
            if (base.empty() || !columnCell(mesh, celli, base, -1))
                continue;
            // The wall points must be connected through cell edges, so the cut forms one loop.
            labelList front(1, base[0]);
            labelHashSet reached(front);
            while (front.size())
            {
                DynamicList<label> next;
                for (const label pointi : front)
                {
                    for (const label edgei : mesh.pointEdges()[pointi])
                    {
                        const label other = mesh.edges()[edgei].otherVertex(pointi);
                        if (base.found(other) && mesh.cellEdges(celli).found(edgei) && reached.insert(other))
                            next.append(other);
                    }
                }
                front.transfer(next);
            }
            if (reached.size() != base.size())
                continue;
            pointColumnCells.append(celli);
            pointColumnBases.append(labelList(base));
        }
    }
    const label nWalls = walls.size();
    const label nColumns = nWalls + pointColumnCells.size();
    // Wall faces retain their order. Edge/point columns can change order when
    // opening the seed, so recover their learned depths by original cell ID.
    if (!state.repair)
        state.originalPointCells = pointColumnCells;
    boolList seedNeighbourhood;
    if (rebuiltSeed)
    {
        passLimit.setSize(nWalls, nPasses);
        // Changed cap polygons affect neighbouring side faces and cell centres.
        // Revisit that neighbourhood even if a neighbouring seed did not open.
        // An identical cap on a later seed reload keeps its learned depths.
        Map<pointField> currentCaps;
        boolList touched(mesh.nPoints(), false);
        forAllConstIters(capWall, iter)
        {
            const label w = iter.val();
            const face& cap = mesh.faces()[iter.key()];
            pointField coordinates(cap.points(mesh.points()));
            const auto previous = state.previousCaps.cfind(w);
            if (!previous.good() || previous() != coordinates)
            {
                for (const label p : cap)
                    touched[p] = true;
                for (const label p : mesh.faces()[walls[w]])
                    touched[p] = true;
            }
            currentCaps.insert(w, std::move(coordinates));
        }
        forAllConstIters(state.previousCaps, iter) if (!currentCaps.found(iter.key())) for (const label p : mesh.faces()[walls[iter.key()]]) touched[p] = true;
        state.previousCaps.transfer(currentCaps);
        syncTools::syncPointList(mesh, touched, orEqOp<bool>(), false);
        seedNeighbourhood = touched;
        forAll(touched, p) if (touched[p]) for (const label c : mesh.pointCells()[p]) for (const label q : mesh.cellPoints()[c]) seedNeighbourhood[q] = true;
        syncTools::syncPointList(mesh, seedNeighbourhood, orEqOp<bool>(), false);
        forAll(walls, w) for (const label p : mesh.faces()[walls[w]]) if (seedNeighbourhood[p])
        {
            passLimit[w] = nPasses;
            break;
        }
    }
    passLimit.setSize(nColumns, nPasses);
    if (rebuiltSeed)
    {
        state.originalPointCells.setSize(pointColumnCells.size());
        forAll(pointColumnCells, k)
        {
            const label c = pointColumnCells[k];
            const label original = originalCells.empty() ? c : originalCells[c];
            state.originalPointCells[k] = original;
            passLimit[nWalls + k] = state.pointPassLimits.lookup(original, nPasses);
            for (const label p : mesh.cellPoints()[c])
                if (seedNeighbourhood[p])
                {
                    passLimit[nWalls + k] = nPasses;
                    break;
                }
        }
    }
    boolList eligible(nColumns, true);
    labelList origin(mesh.nCells(), -1);
    // Keep the repaired cap's seed-side identity even for a single uncut layer.
    forAllConstIters(capWall, iter)
        origin[mesh.faceOwner()[walls[iter.val()]]] = iter.val();
    label pass = 0;
    while (segments.size() < target)
    {
        const label depth = segments.size();
        labelList cells(depth), bottoms(depth);
        bitSet cutCells(mesh.nCells());
        Map<scalar> weights;
        for (label w = 0; w < nColumns; ++w)
        {
            const bool faceColumn = w < nWalls;
            // The lowest cell of a wall-point column starts on its wall points, not a face.
            const labelUList& wallBase = faceColumn ? labelUList() : pointColumnBases[w - nWalls];
            auto baseOf = [&](label level) -> labelUList {
                return bottoms[level] >= 0 ? labelUList(mesh.faces()[bottoms[level]]) : wallBase;
            };
            if (passLimit[w] <= 0 || !eligible[w]
                || (faceColumn && !(fullSeed[w] || (unextruded[w] && seed == 1)))
                || (!faceColumn && pointColumnCells[w - nWalls] < 0))
            {
                eligible[w] = false;
                continue;
            }
            // A column whose limit is reached keeps its cells; only active columns are traced.
            if (pass >= passLimit[w])
                continue;
            const bool traced = faceColumn
                ? trace(mesh, walls[w], cells, bottoms)
                : trace(mesh, pointColumnCells[w - nWalls], -1, wallBase, cells, bottoms);
            if (!traced)
            {
                eligible[w] = false;
                continue;
            }
            if (depth == seed)
            {
                forAll(cells, i)
                {
                    // Never continue a truncated column into a hexahedral core cell.
                    if (faceColumn && fullSeed[w] && !layerCell[cells[i]])
                        eligible[w] = false;
                    const labelUList base = baseOf(i);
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
                    const labelUList base = baseOf(level);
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
        const autoPtr<cellCuts> localCuts = makePrismCuts([&] {
            return autoPtr<cellCuts>::New(mesh, cutCells.toc(), labelList(), edges, fractions, false);
        });
        const cellCuts& cuts = localCuts();
        meshCutter cutter(mesh);
        polyTopoChange changes(mesh);
        if (Pstream::parRun())
            setParallelCuts(mesh, cuts, cutter, changes);
        else
            cutter.setRefinement(cuts, changes);
        autoPtr<mapPolyMesh> map = changes.changeMesh(mesh, false);
        if (!capWall.empty())
        {
            // A neighbouring cut may divide a cap into multiple internal faces.
            Map<label> mappedCaps;
            const labelList& oldFaces = map().faceMap();
            forAll(oldFaces, fi)
            {
                const auto iter = capWall.cfind(oldFaces[fi]);
                if (iter.good())
                    mappedCaps.insert(fi, iter.val());
            }
            capWall.transfer(mappedCaps);
        }
        labelList newOrigin(mesh.nCells(), -1);
        forAll(newOrigin, c) if (map().cellMap()[c] >= 0) newOrigin[c] = origin[map().cellMap()[c]];
        origin.transfer(newOrigin);
        mesh.updateMesh(map());
        if (map().hasMotionPoints())
            mesh.movePoints(map().preMotionPoints());
        for (label& wall : walls)
            wall = map().reverseFaceMap()[wall];
        // A cut wall-point column continues from the piece of its old lowest cell that
        // still holds all its wall points; wall points themselves are never removed.
        forAll(pointColumnCells, k)
        {
            const label old = pointColumnCells[k];
            if (old < 0)
                continue;
            labelList& base = pointColumnBases[k];
            for (label& pointi : base)
                pointi = map().reversePointMap()[pointi];
            label lowest = -1;
            for (const label c : mesh.pointCells()[base[0]])
            {
                bool holdsBase = map().cellMap()[c] == old;
                for (const label pointi : base)
                    holdsBase = holdsBase && mesh.cellPoints(c).found(pointi);
                if (holdsBase)
                    lowest = c;
            }
            pointColumnCells[k] = lowest;
        }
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
    }

    // Retry from the untouched seed when a cut violates the case quality limits.
    // Columns touching a bad face lose one bisection pass instead of the whole stack,
    // so a difficult column still gets as many graded layers as the limits allow.
    labelHashSet badFaces;
    motionSmoother::checkMesh(false, mesh, quality, badFaces);
    // Once only a handful of faces fail, retry only for hard violations.
    // Keep all volume and other dictionary limits, including stricter user angles.
    const label nReported = returnReduce(badFaces.size(), sumOp<label>());
    const bool fewFailures = nReported > 0 && nReported <= maxMildFaces;
    bool restoreSkewColumns = false;
    if (!finalAttempt && fewFailures)
    {
        dictionary mild(quality);
        for (const word& key : {word("maxInternalSkewness"), word("maxBoundarySkewness")})
        {
            const scalar skew = quality.get<scalar>(key, keyType::REGEX_RECURSIVE);
            if (skew >= 4 && skew < 4.5)
                mild.set(key, 4.5);
        }
        const scalar angle = quality.get<scalar>("maxNonOrtho", keyType::REGEX_RECURSIVE);
        if (angle >= 70 && angle < 75)
            mild.set("maxNonOrtho", 75.0);
        const labelList reported(badFaces.toc());
        badFaces.clear();
        motionSmoother::checkMesh(false, mesh, mild, reported, badFaces);
        label hard = returnReduce(badFaces.size(), sumOp<label>());
        // Try retaining one cut, then the seed, near isolated skew faces.
        // Bound this cleanup to two trials before accepting mild outliers.
        if (!hard && state.mildSkewCorrections < 2)
        {
            dictionary nominalSkew(quality);
            nominalSkew.set("maxNonOrtho", mild.get<scalar>("maxNonOrtho", keyType::REGEX_RECURSIVE));
            motionSmoother::checkMesh(false, mesh, nominalSkew, reported, badFaces);
            hard = returnReduce(badFaces.size(), sumOp<label>());
            if (hard)
                restoreSkewColumns = ++state.mildSkewCorrections == 2;
        }
        const label tolerated = nReported - hard;
        if (tolerated > 0)
            Info << "Tolerating " << tolerated << " mild quality face reports (budget "
                 << maxMildFaces << ")" << endl;
    }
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
    // Coarsen the smaller neighbour. Coarsening the larger cell increases
    // the jump when a core-side column also received cuts.
    bitSet volumeLimited(nColumns);
    scalar worstJump = 0;
    bool restoreSeed = false;
    forAllConstIters(capWall, iter)
    {
        const label fi = iter.key(), w = iter.val();
        if (!mesh.isInternalFace(fi))
            continue;
        const label own = mesh.faceOwner()[fi], nei = mesh.faceNeighbour()[fi];
        if ((origin[own] == w) == (origin[nei] == w))
            continue;
        const label inner = origin[own] == w ? own : nei;
        const label outer = inner == own ? nei : own;
        // Inverted trial cells are handled by the geometric quality check.
        if (mesh.cellVolumes()[inner] <= 0 || mesh.cellVolumes()[outer] <= 0)
            continue;
        const scalar jump = max(mesh.cellVolumes()[outer], mesh.cellVolumes()[inner])
            / min(mesh.cellVolumes()[outer], mesh.cellVolumes()[inner]);
        worstJump = max(worstJump, jump);
        if (jump <= maxVolumeJump)
            continue;
        const label smallerColumn = mesh.cellVolumes()[inner] <= mesh.cellVolumes()[outer] ? w : origin[outer];
        if (smallerColumn >= 0 && passLimit[smallerColumn] > 0)
            volumeLimited.set(smallerColumn);
        else
        {
            for (const label p : originalBase[w])
                state.openingReductions[p] = 4;
            restoreSeed = true;
        }
    }
    // Keep what this trial learned elsewhere before reopening a local seed.
    const bool rebuild = returnReduce(restoreSeed, orOp<bool>());
    if (rebuild)
        state.seedReady = false;
    const label badCount = returnReduce(badFaces.size(), sumOp<label>());
    bool needsRetry = false;
    if (badCount || returnReduce(volumeLimited.any(), orOp<bool>()))
    {
        // Blame the columns on either side of a bad face. When neither side can lose a
        // pass (a core cell or an already uncut column), the face was disturbed by cuts
        // in nearby columns, which split its edges and shift the cell centres, so blame
        // the columns around its points instead.
        // After maxRetries, every column that can change a severe face loses all passes,
        // so the next attempt restores the seed geometry there instead of keeping the face.
        bitSet implicated(volumeLimited);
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
            if (!finalAttempt && !fewFailures && (own >= 0 || nei >= 0 || remote))
                continue;
            const face& f = mesh.faces()[facei];
            bool nearCut = false;
            for (const label pointi : f)
                nearCut = nearCut || cutPoint[pointi];
            if (nearCut && !finalAttempt && !fewFailures)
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
                // Near convergence, keep a first cut where possible instead of
                // replaying every intermediate depth for a few hard failures.
                --passLimit[w];
                if (finalAttempt || (restoreSkewColumns && !volumeLimited[w]))
                    passLimit[w] = 0;
                else if (fewFailures && !volumeLimited[w])
                    passLimit[w] = min(passLimit[w], label(1));
                if (w >= nWalls)
                {
                    const label original = state.originalPointCells[w - nWalls];
                    if (original >= 0)
                        state.pointPassLimits.set(original, passLimit[w]);
                }
                ++lowered;
            }
        }
        reduce(lowered, sumOp<label>());
        if (lowered)
        {
            // Once an original wall column has exhausted its cuts, a new seed
            // is necessary there. Finish quality convergence on that seed.
            if (seed != 1 || state.repair)
                return false;
            bool exhaustedWall = false;
            for (const label w : implicated)
                exhaustedWall |= w < nWalls && unextruded[w] && passLimit[w] == 0;
            if (!returnReduce(exhaustedWall, orOp<bool>()))
                return false;
            needsRetry = true;
        }
        else
        {
            // No cut column can change these faces, so they already fail in the seed mesh.
            WarningInFunction << "No cut column affects the " << badCount
                              << " bad faces; keeping them from the seed mesh" << endl;
        }
    }

    if (rebuild)
        return false;

    // Seed extrusion already counts as a layer. For an originally unextruded
    // face, verify an actual internal cut with both daughters from its column.
    boolList gaps(walls.size(), false);
    labelList pair(2), bases(2);
    label zeroLayers = 0;
    forAll(walls, w) if (unextruded[w] && !hasSeed[w])
    {
        gaps[w] = (needsRetry && passLimit[w] == 0)
            || !trace(mesh, walls[w], pair, bases)
            || origin[pair[0]] != w || origin[pair[1]] != w;
        zeroLayers += gaps[w];
    }
    reduce(zeroLayers, sumOp<label>());
    if (seed == 1 && !state.repair && zeroLayers)
    {
        state.gaps.transfer(gaps);
        // The next trial starts seed repair with a fresh mesh.
        timing.finishStage("Prism subdivision");
        timing.startStage();
        state.repair = true;
        state.mildSkewCorrections = 0;
        state.seedReady = false;
        return false;
    }

    // An unaccepted trial must never reach the write or final gap-repair path.
    if (needsRetry)
        return false;

    reduce(worstJump, maxOp<scalar>());
    if (worstJump > 0)
        Info << "Largest adjacent volume ratio at a repaired cap: " << worstJump << endl;
    Info << "Originally unextruded wall faces still without a layer: " << zeroLayers << endl;

    // Verify the new cap-to-cap connectivity before writing the final mesh.
    labelList cells(target), bottoms(target);
    boolList completeWall(walls.size(), false);
    label finalFaceCount = 0;
    forAll(parameters.numLayers(), patchi) if (parameters.numLayers()[patchi] > 0)
        finalFaceCount += mesh.boundaryMesh()[patchi].size();
    if (finalFaceCount != walls.size())
        FatalErrorInFunction << "Wall face count changed" << exit(FatalError);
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
        completeWall[w] = fullWallColumn(mesh, wall, w, origin, cells, bottoms);
        if (completeWall[w])
            unextrudedComplete += unextruded[w];
    }
    reduce(partialCounts, sumOp<labelList>());
    Info << "Unextruded wall faces whose wall cell received the full stack: "
         << returnReduce(unextrudedComplete, sumOp<label>()) << '/' << returnReduce(unextrudedTotal, sumOp<label>()) << nl;
    // Cells touching the wall only along edges or at points, cut from their wall points.
    label pointComplete = 0;
    forAll(pointColumnCells, k)
    {
        const label w = nWalls + k;
        if (!eligible[w] || passLimit[w] < nPasses || pointColumnCells[k] < 0
            || !trace(mesh, pointColumnCells[k], -1, pointColumnBases[k], cells, bottoms))
            continue;
        bool ownColumn = true;
        for (const label c : cells)
            ownColumn = ownColumn && origin[c] == w;
        pointComplete += ownColumn;
    }
    Info << "Cells touching the wall only at edges or points that received the full stack: "
         << returnReduce(pointComplete, sumOp<label>()) << '/' << returnReduce(pointColumnCells.size(), sumOp<label>()) << nl;
    for (label p = 1; p < nPasses; ++p)
        Info << "Partially subdivided columns with " << layersAfter[p] << " layers: " << partialCounts[p] << nl;
    const bool runGapRepair = seed == 1 && gapRepair;
    if (runGapRepair)
        Info << "Wall statistics before final gap repair" << endl;
    const scalar coverage = reportWallStatistics(mesh, walls, completeWall, parameters, target, totalWalls);
    if (coverage <= minimumCoverage)
        WarningInFunction << "Prism coverage " << coverage << " does not exceed minimumCoverage "
                          << minimumCoverage << endl;
    timing.finishStage(state.repair ? "Prism seed repair" : "Prism subdivision");
    // Only the final gap-filling pass is optional.
    if (runGapRepair)
    {
        timing.startStage();
        reportPrismVolumeJump(mesh, "before final gap repair");
        repairPrismGaps(workingMesh, walls, origin, nColumns, quality, maxVolumeJump, gapRepairMaxIter);
        reportPrismVolumeJump(workingMesh(), "after final gap repair");
        // A repaired column can reach the target independently of its original pass limit.
        const fvMesh& finalMesh = workingMesh();
        forAll(walls, w)
            completeWall[w] = fullWallColumn(finalMesh, walls[w], w, origin, cells, bottoms);
        Info << "Wall statistics after final gap repair" << endl;
        reportWallStatistics(finalMesh, walls, completeWall, parameters, target, totalWalls);
        timing.finishStage("Final gap repair");
    }
    else
    {
        if (!gapRepair)
            Info << "Final prism gap repair disabled" << endl;
        reportPrismVolumeJump(mesh, "after subdivision");
    }
    workingMesh().setInstance(instance);
    if (!workingMesh().write())
        FatalErrorInFunction << "Mesh write failed" << exit(FatalError);
    return true;
}
