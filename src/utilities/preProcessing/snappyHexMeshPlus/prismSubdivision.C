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
    Cut one thick prism per wall face into thin layers. See
    prismSubdivision.H for inputs.

\*---------------------------------------------------------------------------*/

#include "prismSubdivision.H"
#include "prismQuality.H"
#include "syncTools.H"
#include "polyTopoChange.H"
#include "mapPolyMesh.H"
#include "ListListOps.H"
#include "Map.H"
#include "volFields.H"
#include <cstdint>

using namespace Foam;

namespace
{
bool columnCell(const fvMesh& mesh, label celli, label bottom)
{
    /*
        Description:
            Check that a cell of a column continues from its bottom face: every
            side face crosses between the bottom points and the rest at most
            twice.

        Input:
            mesh: the mesh
            celli: the cell
            bottom: its face towards the wall

        Output:
            return: true if it does
    */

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

label oppositeCap(const fvMesh& mesh, label celli, label bottom)
{
    /*
        Description:
            Find the face of a column cell that shares no point with its bottom
            face.

        Input:
            mesh: the mesh
            celli: the cell
            bottom: its face towards the wall

        Output:
            return: the face, or -1 if there is not exactly one
    */

    label cap = -1;
    for (const label facei : mesh.cells()[celli])
    {
        bool shared = false;
        for (const label pointi : mesh.faces()[facei])
            shared = shared || mesh.faces()[bottom].found(pointi);
        if (!shared)
        {
            if (cap != -1)
                return -1;
            cap = facei;
        }
    }
    return cap;
}

bool fullWallColumn(const fvMesh& mesh, label wall, const labelList& origin, label n)
{
    /*
        Description:
            Check that all layers are stacked on a wall face.

        Input:
            mesh: the mesh
            wall: the wall face
            origin: thick prism that each cell was cut from
            n: number of layers

        Output:
            return: true if n cells of the same prism are stacked
    */

    label bottom = wall, celli = mesh.faceOwner()[wall];
    const label seed = origin[celli];
    for (label i = 0; i < n; ++i)
    {
        if (origin[celli] != seed || !columnCell(mesh, celli, bottom))
            return false;
        if (i + 1 == n)
            break;
        bottom = oppositeCap(mesh, celli, bottom);
        if (bottom < 0 || !mesh.isInternalFace(bottom))
            return false;
        celli = mesh.faceOwner()[bottom] == celli ? mesh.faceNeighbour()[bottom] : mesh.faceOwner()[bottom];
    }
    return true;
}

scalarField sortedDistances(const scalarField& local)
{
    /*
        Description:
            Collect the values of all ranks and sort them. A rank may have none.

        Input:
            local: values of this rank

        Output:
            return: sorted values of all ranks, on every rank
    */

    List<scalarField> gathered(Pstream::nProcs());
    gathered[Pstream::myProcNo()] = local;
    Pstream::allGatherList(gathered);
    scalarField all(ListListOps::combine<scalarField>(gathered, accessOp<scalarField>()));
    Foam::sort(all);
    return all;
}

void reportFinalMesh(const fvMesh& mesh, const labelUList& walls, const boolList& complete, label target)
{
    /*
        Description:
            Print the layer coverage, the distance of the first cell centers
            from the wall and the quality of the final mesh. Split polygons
            change the face count but not the area, so both are printed.

        Input:
            mesh: the mesh
            walls: the wall faces
            complete: true for each wall face with all layers
            target: number of layers
    */

    scalarField local(walls.size());
    label full = 0;
    scalar area = 0, coveredArea = 0;
    forAll(walls, w)
    {
        const scalar a = mag(mesh.faceAreas()[walls[w]]);
        area += a;
        if (complete[w])
        {
            ++full;
            coveredArea += a;
        }
        // Normal distance from the wall face to the centre of the first cell.
        const vector& normal = mesh.faceAreas()[walls[w]];
        local[w] = mag((mesh.cellCentres()[mesh.faceOwner()[walls[w]]] - mesh.faceCentres()[walls[w]]) & normal) / max(a, VSMALL);
    }
    const auto all = sortedDistances(local);
    if (all.empty())
        return;
    reduce(full, sumOp<label>());
    reduce(area, sumOp<scalar>());
    reduce(coveredArea, sumOp<scalar>());
    Info << nl << "Verified " << target << "-prism columns:" << nl
         << "    full columns    " << full << '/' << all.size()
         << " (" << 100.0 * full / all.size() << "%)" << nl << "    wall area       "
         << 100 * coveredArea / max(area, VSMALL) << "%" << nl;

    const label n = all.size();
    Info << nl << "Wall-normal cell centre distance (m):" << nl
         << "    min       " << all.first() << nl
         << "    mean      " << average(all) << nl
         << "    median    " << 0.5 * (all[(n - 1) / 2] + all[n / 2]) << nl
         << "    p99       " << all[label(0.99 * (n - 1))] << nl
         << "    max       " << all.last() << nl;
    reportMeshStatistics(mesh, "on final mesh");
}

// A bit denotes a planned interface, counted outwards from the wall.
// The same bit on a shared edge always denotes the same physical point.
using CutMask = uint64_t;

labelList sectionLoop(const fvMesh& mesh, label c, const boolList& surface)
{
    /*
        Description:
            Order the edges of a prism between the wall and its top, using the
            winding of the side faces.

        Input:
            mesh: the mesh
            c: the prism
            surface: true for the wall points

        Output:
            return: the edges in order; empty if they do not form one closed loop
    */

    Map<label> links;
    for (label fi : mesh.cells()[c])
    {
        const face& f = mesh.faces()[fi];
        label out = -1, in = -1;
        forAll(f, i)
        {
            if (surface[f[i]] == surface[f.nextLabel(i)])
                continue;
            label& slot = surface[f[i]] ? out : in;
            if (slot >= 0)
                return {};
            slot = mesh.faceEdges()[fi][i];
        }
        if (out < 0)
            continue;
        if (mesh.faceOwner()[fi] != c)
            Foam::Swap(out, in);
        if (!links.insert(in, out))
            return {};
    }
    if (links.size() < 3)
        return {};
    labelList loop(links.size());
    label e = links.begin().key();
    forAll(loop, i)
    {
        if (!links.found(e) || (i && e == loop[0]))
            return {};
        loop[i] = e;
        e = links[e];
    }
    if (e != loop[0])
        return {};
    return loop;
}

scalar stackFactor(label n, scalar ratio)
{
    /*
        Description:
            Compute the height of a stack of layers relative to its first layer.
            A direct sum also works for ratios near one.

        Input:
            n: number of layers
            ratio: growth ratio of the layers

        Output:
            return: stack height / first height
    */

    scalar factor = 1;
    for (label i = 1; i < n; ++i)
        factor = 1 + ratio * factor;
    return factor;
}

autoPtr<mapPolyMesh> buildColumns(const fvMesh& mesh, const boolList& surface, const labelListList& loops, const List<scalarField>& positions, const List<CutMask>& cuts, label n, autoPtr<fvMesh>& trial)
{
    /*
        Description:
            Cut all prisms in one change of the topology. Neighbour prisms may
            have different cuts: their shared side then gets the cuts of both.

        Input:
            mesh: the mesh with uncut prisms
            surface: true for the wall points
            loops: ordered edges of each prism, from sectionLoop
            positions: places of the cuts along each edge, 0 at the wall and 1 at
                the top
            cuts: bit k is set if the prism has cut k
            n: number of layers

        Output:
            trial: the new mesh
            return: map from the new to the old mesh
    */

    polyTopoChange change(mesh);
    List<CutMask> edgeCuts(mesh.nEdges(), Zero), side(mesh.nFaces(), Zero);
    forAll(cuts, c) if (cuts[c])
    {
        for (label e : loops[c])
            edgeCuts[e] |= cuts[c];
        for (label f : mesh.cells()[c])
            side[f] |= cuts[c];
    }
    syncTools::syncFaceList(mesh, side, bitOrEqOp<CutMask>());
    syncTools::syncEdgeList(mesh, edgeCuts, bitOrEqOp<CutMask>(), CutMask(0));
    labelListList points(mesh.nEdges()), layers(mesh.nCells());
    forAll(edgeCuts, e) if (edgeCuts[e])
    {
        const edge& rail = mesh.edges()[e];
        const label a = surface[rail.start()] ? rail.start() : rail.end();
        const label b = rail.otherVertex(a);
        auto& ids = points[e];
        ids.setSize(n + 1, -1);
        ids[0] = a;
        ids[n] = b;
        for (label k = 1; k < n; ++k)
            if (edgeCuts[e] & (CutMask(1) << k))
                ids[k] = change.addPoint(mesh.points()[a] + positions[e][k] * (mesh.points()[b] - mesh.points()[a]), a, -1, true);
    }
    // The original cell remains next to the wall. Each cut creates one cell
    // farther out and one internal cap with an outward normal.
    forAll(cuts, c) if (cuts[c])
    {
        DynamicList<label> zones;
        change.cellZones(c, zones);
        labelList& stack = layers[c];
        stack.setSize(n);
        stack[0] = c;
        for (label k = 1; k < n; ++k)
        {
            stack[k] = stack[k - 1];
            if (!(cuts[c] & (CutMask(1) << k)))
                continue;
            stack[k] = change.addCell(-1, -1, -1, c, zones);
            face cap(loops[c].size());
            forAll(cap, i) cap[i] = points[loops[c][i]][k];
            change.addFace(cap, stack[k - 1], stack[k], -1, -1, -1, false, -1, -1, false);
        }
    }

    // Reuse the first polygon and inherit boundary and zone data for each strip.
    const auto master = syncTools::getMasterFaces(mesh);
    forAll(mesh.faces(), fi)
    {
        const face& f = mesh.faces()[fi];
        const label own = mesh.faceOwner()[fi], nei = mesh.isInternalFace(fi) ? mesh.faceNeighbour()[fi] : -1;
        const auto& edges = mesh.faceEdges()[fi];
        bool split = false;
        for (label e : edges)
            split |= bool(edgeCuts[e]);
        if (!split && (!side[fi] || surface[f[0]]))
            continue;
        const label patch = nei < 0 ? mesh.boundaryMesh().whichPatch(fi) : -1;
        DynamicList<label> zones;
        DynamicList<bool> flips;
        change.faceZones(fi, zones, flips);
        auto emit = [&](face poly, label k, bool add) {
            label a = cuts[own] ? layers[own][k] : own;
            label b = nei >= 0 && cuts[nei] ? layers[nei][k] : nei;
            const bool reverse = b >= 0 && b < a;
            if (reverse)
            {
                Foam::Swap(a, b);
                poly.flip();
                for (bool& flip : flips)
                    flip = !flip;
            }
            if (add)
                change.addFace(poly, a, b, -1, -1, fi, reverse, patch, zones, flips);
            else
                change.modifyFace(poly, fi, a, b, reverse, patch, zones, flips);
            if (reverse)
                for (bool& flip : flips)
                    flip = !flip;
        };
        if (!split)
        {
            emit(f, n - 1, false);
            continue;
        }
        // A passive neighbour needs the extra edge points but no new faces.
        if (!side[fi])
        {
            DynamicList<label> polygon;
            forAll(f, i)
            {
                polygon.append(f[i]);
                const auto& ids = points[edges[i]];
                if (ids.empty())
                    continue;
                for (label k = 1; k < n; ++k)
                {
                    const label p = ids[surface[f[i]] ? k : n - k];
                    if (p >= 0)
                        polygon.append(p);
                }
            }
            emit(face(polygon), 0, false);
            continue;
        }
        label ia = -1, ib = -1;
        forAll(f, i) if (edgeCuts[edges[i]])(surface[f[i]] ? ia : ib) = i;
        const auto& a = points[edges[ia]];
        const auto& b = points[edges[ib]];
        label low = 0;
        for (label high = 1; high <= n; ++high)
        {
            if (high < n && !(side[fi] & (CutMask(1) << high)))
                continue;
            DynamicList<label> polygon;
            for (label k = low; k <= high; ++k)
                if (a[k] >= 0)
                    polygon.append(a[k]);
            const label startA = polygon.size() - 1;
            if (high == n)
                for (label j = f.fcIndex(ia); j != ib; j = f.fcIndex(j))
                    polygon.append(f[f.fcIndex(j)]);
            const label startB = polygon.size() - (high == n);
            for (label k = high - (high == n); k >= low; --k)
                if (b[k] >= 0)
                    polygon.append(b[k]);
            if (!low)
                for (label j = f.fcIndex(ib); j != ia; j = f.fcIndex(j))
                    polygon.append(f[f.fcIndex(j)]);
            if (polygon.last() == polygon.first())
                polygon.remove();
            // Coupled copies must start at the same vertex and wind oppositely.
            if (nei < 0)
            {
                const label start = master[fi] ? startA : startB;
                std::rotate(polygon.begin(), polygon.begin() + start, polygon.end());
            }
            emit(face(polygon), low, low > 0);
            low = high;
        }
    }
    const IOobject io(mesh.name(), mesh.time().timeName(), mesh.time(), IOobject::NO_READ, IOobject::NO_WRITE, false);
    return change.makeMesh(trial, io, mesh);
}

}

Foam::autoPtr<Foam::fvMesh> Foam::cutLayers(const fvMesh& seed, const labelList& core, const labelList& patches, label n, scalar first, scalar maxGrowth, labelList& origin)
{
    /*
        Description:
            Cut every wall prism into the same number of layers.

        Input:
            seed: the mesh with uncut prisms on all wall faces
            core: point on top of the prism for each wall point, or -1
            patches: the wall patches
            n: number of layers
            first: height of the first layer [m]
            maxGrowth: largest growth ratio of the layers

        Output:
            origin: cell of seed that each new cell comes from
            return: the mesh with layers
    */

    if (n < 2 || n > 64 || first <= 0 || maxGrowth < 1)
        FatalErrorInFunction << "Expected 2 to 64 layers, a positive first height and a growth ratio of at least 1" << exit(FatalError);
    boolList surface(seed.nPoints(), false);
    forAll(core, p) surface[p] = core[p] >= 0;
    labelListList loops(seed.nCells());
    List<CutMask> cuts(seed.nCells(), Zero);
    boolList columns(seed.nCells(), false);
    // Mean cosine between each rail and the wall normals around it.
    scalarField cosine(seed.nPoints(), Zero), count(seed.nPoints(), Zero);
    for (label k : patches)
    {
        const auto& patch = seed.boundaryMesh()[k];
        forAll(patch, i)
        {
            const label c = patch.faceCells()[i];
            columns[c] = true;
            const vector normal = normalised(patch[i].areaNormal(seed.points()));
            for (label p : patch[i])
            {
                cosine[p] += normal & vector(normalised(seed.points()[p] - seed.points()[core[p]]));
                count[p] += 1;
            }
        }
    }
    syncTools::syncPointList(seed, cosine, plusEqOp<scalar>(), scalar(0));
    syncTools::syncPointList(seed, count, plusEqOp<scalar>(), scalar(0));

    // The first height is the same on every rail. Its growth ratio follows
    // from the rail length. Long rails use the largest ratio instead. Short
    // rails use 1.1 and a lower first height, as in addWallLayers.
    List<scalarField> positions(seed.nEdges());
    forAll(seed.edges(), e)
    {
        const edge& rail = seed.edges()[e];
        if (surface[rail.start()] == surface[rail.end()])
            continue;
        const label a = surface[rail.start()] ? rail.start() : rail.end();
        const scalar length = rail.mag(seed.points());
        const scalar height = first / clamp(cosine[a] / max(count[a], scalar(1)), scalar(0.35), scalar(1));
        scalar lo = min(scalar(1.1), maxGrowth), hi = maxGrowth;
        for (label k = 0; k < 40; ++k)
        {
            const scalar r = 0.5 * (lo + hi);
            (height * stackFactor(n, r) < length ? lo : hi) = r;
        }
        auto& x = positions[e];
        x.setSize(n + 1, Zero);
        scalar step = 1 / stackFactor(n, lo);
        for (label k = 1; k < n; ++k, step *= lo)
            x[k] = x[k - 1] + step;
        x[n] = 1;
    }
    forAll(columns, c) if (columns[c])
    {
        loops[c] = sectionLoop(seed, c, surface);
        if (loops[c].empty())
            FatalErrorInFunction << "Seed prism at " << seed.cellCentres()[c] << " has no closed section" << exit(FatalError);
        for (label k = 1; k < n; ++k)
            cuts[c] |= CutMask(1) << k;
    }

    autoPtr<fvMesh> next;
    const auto map = buildColumns(seed, surface, loops, positions, cuts, n, next);
    origin = map().cellMap();
    return next;
}

void Foam::writeLayers(fvMesh& mesh, const labelList& patches, const labelList& origin, label n, const word& instance)
{
    /*
        Description:
            Print the coverage and the quality of the final mesh and write it.

        Input:
            mesh: the mesh with layers
            patches: the wall patches
            origin: uncut prism that each cell comes from
            n: number of layers
            instance: folder to write to, such as constant
    */

    // Count complete stacks on the final topology.
    DynamicList<label> walls;
    for (label k : patches)
        forAll(mesh.boundaryMesh()[k], i) walls.append(mesh.boundaryMesh()[k].start() + i);
    boolList full(walls.size(), false);
    forAll(walls, w) full[w] = fullWallColumn(mesh, walls[w], origin, n);
    reportFinalMesh(mesh, walls, full, n);
    mesh.setInstance(instance);
    if (!mesh.write())
        FatalErrorInFunction << "Mesh write failed" << exit(FatalError);
}
