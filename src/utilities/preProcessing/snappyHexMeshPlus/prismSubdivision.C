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
    keeping the same surface mesh. See prismSubdivision.H for inputs.

\*---------------------------------------------------------------------------*/

#include "prismSubdivision.H"
#include "syncTools.H"
#include "polyTopoChange.H"
#include "mapPolyMesh.H"
#include "motionSmoother.H"
#include "primitiveMeshTools.H"
#include "unitConversion.H"
#include "ListListOps.H"
#include "Map.H"
#include "volFields.H"
#include <cstdint>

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

// Gather once per distribution, including ranks without any local patch faces.
scalarField sortedDistances(const scalarField& local)
{
    List<scalarField> gathered(Pstream::nProcs());
    gathered[Pstream::myProcNo()] = local;
    Pstream::allGatherList(gathered);
    scalarField all(ListListOps::combine<scalarField>(gathered, accessOp<scalarField>()));
    Foam::sort(all);
    return all;
}

// Redistribute volume only at residual excessive jumps. An uncut seed
// cannot grow by removing any more layer interfaces. Hold all boundary
// vertices fixed and evaluate candidate moves on the incident cells only.
void balanceVolumes(fvMesh& m, const dictionary& quality, const scalar limit)
{
    if (limit >= GREAT)
        return;
    const auto small = smallNeighbours(m, limit);
    if (!returnReduce(small.found(true), orOp<bool>()))
        return;
    const scalar minCos = Foam::cos(degToRad(quality.get<scalar>("maxNonOrtho")));
    const scalar minPyr = max(3 * quality.get<scalar>("minVol"), VSMALL);
    const scalar skew = quality.get<scalar>("maxInternalSkewness");
    const scalar bSkew = quality.get<scalar>("maxBoundarySkewness");
    const auto& faces = m.faces();
    const auto& own = m.faceOwner();
    const auto& nei = m.faceNeighbour();
    pointField x(m.points()), fc(m.faceCentres()), cc(m.cellCentres());
    vectorField area(m.faceAreas());
    scalarField vol(m.cellVolumes());
    const auto remote = syncTools::swapBoundaryCellList(m, vol);
    const auto remoteCentres = syncTools::swapBoundaryCellList(m, cc);
    boolList active(m.nPoints(), false);
    for (label f = 0; f < m.nInternalFaces(); ++f)
    {
        const label a = own[f], b = nei[f];
        if (max(vol[a], vol[b]) > limit * min(vol[a], vol[b]))
            for (label c : {a, b})
                for (label p : m.cellPoints()[c])
                    active[p] = true;
    }
    // Include the local cell on each side of a processor interface.
    for (const auto& patch : m.boundaryMesh())
        if (patch.coupled())
            forAll(patch, j)
            {
                const label f = patch.start() + j, a = own[f];
                const scalar v = remote[f - m.nInternalFaces()];
                if (max(vol[a], v) > limit * min(vol[a], v))
                    for (label p : m.cellPoints()[a])
                        active[p] = true;
            }
    for (const auto& patch : m.boundaryMesh())
        for (label p : patch.meshPoints())
            active[p] = false;
    DynamicList<label> points;
    forAll(active, p) if (active[p]) points.append(p);
    Info << "Volume repair points " << returnReduce(points.size(), sumOp<label>()) << endl;
    // Search in the 26 Cartesian neighbour directions. Each sweep updates
    // only points in the original offending pairs. Stop once no point helps.
    for (label sweep = 0; sweep < 60; ++sweep)
    {
        label moves = 0;
        for (label p : points)
        {
            labelHashSet local;
            for (label c : m.pointCells()[p])
                for (label f : m.cells()[c])
                    local.insert(f);
            // Recompute signed face-pyramid volumes and centres using the
            // same integration as primitiveMesh. Reject inverted candidates.
            auto cost = [&](const point& q) {
                x[p] = q;
                for (label f : m.pointFaces()[p])
                {
                    fc[f] = faces[f].centre(x);
                    area[f] = faces[f].areaNormal(x);
                }
                for (label c : m.pointCells()[p])
                {
                    const auto& fs = m.cells()[c];
                    point mid(Zero), sum(Zero);
                    for (label f : fs)
                        mid += fc[f];
                    mid /= fs.size();
                    scalar v = 0;
                    for (label f : fs)
                    {
                        scalar w = (own[f] == c ? 1 : -1) * (area[f] & (fc[f] - mid));
                        v += w;
                        sum += w * (0.75 * fc[f] + 0.25 * mid);
                    }
                    if (v <= VSMALL)
                        return scalar(GREAT);
                    vol[c] = v / 3;
                    cc[c] = sum / v;
                }
                scalar value = 0;
                for (label f : local)
                {
                    const label a = own[f];
                    if (((fc[f] - cc[a]) & area[f]) < minPyr)
                        return scalar(GREAT);
                    if (!m.isInternalFace(f) && !m.boundaryMesh()[m.boundaryMesh().whichPatch(f)].coupled())
                    {
                        if (primitiveMeshTools::boundaryFaceSkewness(faces, x, fc, area, f, cc[a]) > bSkew)
                            return scalar(GREAT);
                        continue;
                    }
                    const bool internal = m.isInternalFace(f);
                    const label b = internal ? nei[f] : f - m.nInternalFaces();
                    const point& other = internal ? cc[b] : remoteCentres[b];
                    const scalar v = internal ? vol[b] : remote[b];
                    if (((other - fc[f]) & area[f]) < minPyr || primitiveMeshTools::faceOrthogonality(cc[a], other, area[f]) < minCos || primitiveMeshTools::faceSkewness(faces, x, fc, area, f, cc[a], other) > skew)
                        return scalar(GREAT);
                    const scalar ratio = max(vol[a], v) / min(vol[a], v);
                    value += sqr(max(0.0, ratio / (limit * 0.9999) - 1));
                }
                return value;
            };
            const point start = x[p];
            point best = start;
            scalar score = cost(start);
            if (score <= 0)
                continue;
            scalar radius = GREAT;
            for (label e : m.pointEdges()[p])
                radius = min(radius, m.edges()[e].mag(x));
            for (scalar step = 0.3; step >= 0.0001 && score > 0; step *= 0.35)
            {
                for (label i = 0; i < 27; ++i)
                {
                    if (i == 13)
                        continue;
                    const vector d(i % 3 - 1, (i / 3) % 3 - 1, i / 9 - 1);
                    const point q = start + (step * radius) * d;
                    const scalar trial = cost(q);
                    if (trial < score)
                    {
                        score = trial;
                        best = q;
                    }
                }
                if (best != start)
                    break;
            }
            // Restore the cached geometry after the last trial direction.
            cost(best);
            moves += best != start;
        }
        if (!moves)
            break;
    }
    // Recheck the assembled mesh, including simultaneous processor moves.
    // The final report checks the global peak before allowing a write.
    m.movePoints(x);
    m.moving(false);
    labelHashSet bad;
    motionSmoother::checkMesh(false, m, quality, bad);
    const label failures = returnReduce(bad.size(), sumOp<label>());
    if (failures)
        FatalErrorInFunction << failures << " invalid faces after volume correction. Subdivided mesh not written."
                             << exit(FatalError);
}

// Report all selected wall faces once. Coverage is diagnostic only.
// Keep face samples and area fractions separate when polygons are split.
void reportFinalMesh(const fvMesh& mesh, const labelUList& walls, const boolList& complete, label target, const prismLimits& limits)
{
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
        local[w] = wallDistance(mesh, walls[w]);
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
    const scalar peak = reportMeshStatistics(mesh, "on final mesh", false, limits.volumeRatio);
    limits.report(mesh, walls, peak);
    // The reported maximum includes coupled faces on all ranks. Never
    // overwrite the seed with a subdivision that violates an explicit limit.
    if (limits.volumeRatio < GREAT && peak > limits.volumeRatio)
        FatalErrorInFunction << "Adjacent cell volume ratio " << peak
                             << " exceeds maxAdjacentVolumeRatio " << limits.volumeRatio
                             << ". Subdivided mesh not written." << exit(FatalError);
}

// A bit denotes a planned interface, counted outwards from the wall.
// The same bit on a shared edge always denotes the same physical point.
using CutMask = uint64_t;

// Order a single closed cross-section using the winding of the side faces.
// A disconnected contact cannot be divided by one plane of interfaces.
labelList sectionLoop(const fvMesh& mesh, label c, const boolList& surface)
{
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

// Sum the geometric series directly to handle ratios near one.
scalar stackFactor(label n, scalar ratio)
{
    scalar factor = 1;
    for (label i = 1; i < n; ++i)
        factor = 1 + ratio * factor;
    return factor;
}

// Use a global median so the reference is independent of MPI partitioning.
scalar medianThickness(const DynamicList<scalar>& samples)
{
    const auto all = sortedDistances(scalarField(samples));
    if (all.empty())
        FatalErrorInFunction << "No positive seed layer thicknesses on selected patches" << exit(FatalError);
    return 0.5 * (all[(all.size() - 1) / 2] + all[all.size() / 2]);
}

// Adjust the progression on each rail to fit the common first height.
scalarField interfacePositions(scalar length, scalar height, scalar growth, label n)
{
    scalarField x(n + 1, Zero);
    scalar ratio = growth;
    const scalar nominal = length / stackFactor(n, growth);
    const scalar first = clamp(nominal, 0.98 * height, 1.02 * height);
    if (first != nominal)
    {
        scalar lo = growth < 1 ? 0 : 1, hi = max(scalar(1), std::pow(length / first, 1.0 / (n - 1)));
        for (label k = 0; k < 24; ++k)
        {
            const scalar r = (lo + hi) / 2;
            if (first * stackFactor(n, r) < length)
                lo = r;
            else
                hi = r;
        }
        ratio = (lo + hi) / 2;
    }
    scalar step = 1 / stackFactor(n, ratio);
    for (label i = 1; i < n; ++i)
    {
        x[i] = x[i - 1] + step;
        step *= ratio;
    }
    x[n] = 1;
    return x;
}

// Build the complete trial in one topology change. Adjacent columns may omit
// different interfaces: the shared side uses their union, with extra vertices
// on its edges whenever a third column needs them.
autoPtr<mapPolyMesh> buildColumns(const fvMesh& mesh, const boolList& surface, const labelListList& loops, const List<scalarField>& positions, const List<CutMask>& cuts, label n, autoPtr<fvMesh>& trial)
{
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

// Limit the number of neighbour interfaces ending inside each planned
// interval. Work on the seed graph before allocating any new mesh entities.
void balanceColumns(const fvMesh& mesh, List<CutMask>& cuts, const labelList& kind, const boolList& surface, const prismLimits& limits, label n)
{
    if (limits.faces == labelMax)
        return;
    DynamicList<label> sides;
    forAll(mesh.faces(), f)
    {
        bool mixed = false;
        for (label p : mesh.faces()[f])
            mixed |= surface[p] != surface[mesh.faces()[f][0]];
        if (mixed)
            sides.append(f);
    }
    bool changed;
    do
    {
        List<CutMask> both(mesh.nFaces(), Zero), veto(mesh.nFaces(), Zero);
        for (label f : sides)
        {
            both[f] = cuts[mesh.faceOwner()[f]];
            if (mesh.isInternalFace(f))
                both[f] |= cuts[mesh.faceNeighbour()[f]];
        }
        syncTools::syncFaceList(mesh, both, bitOrEqOp<CutMask>());
        forAll(kind, c) if (kind[c] >= 0)
        {
            CutMask others = 0;
            const cell& faces = mesh.cells()[c];
            for (label f : faces)
                others |= both[f];
            others &= ~cuts[c];
            if (!others)
                continue;
            label low = 0;
            for (label high = 1; high <= n; ++high)
            {
                if (high < n && !(cuts[c] & (CutMask(1) << high)))
                    continue;
                const CutMask interval = (high == 64 ? ~CutMask(0) : (CutMask(1) << high) - 1) & ~((CutMask(1) << low) - 1);
                const CutMask hanging = others & interval;
                low = high;
                if (!hanging)
                    continue;
                label count = 0;
                for (label f : faces)
                    count += __builtin_popcountll(both[f] & hanging);
                // An end cell gains a cap unless it already has a base.
                label base = faces.size();
                if (cuts[c])
                {
                    label sides = 0;
                    for (label f : faces)
                        sides += bool(both[f]);
                    base = max(base, sides + 2);
                }
                const label budget = max(label(0), limits.faces - base);
                // Drop alternate interfaces together, keeping common
                // levels on every side of the same transition cell.
                for (label step = 1; count > budget && step < n; step *= 2)
                {
                    CutMask drop = 0;
                    for (label k = step; k < n; k += 2 * step)
                        drop |= CutMask(1) << k;
                    for (label f : faces)
                    {
                        const CutMask removed = both[f] & hanging & drop;
                        veto[f] |= removed;
                        count -= __builtin_popcountll(removed);
                    }
                }
            }
        }
        syncTools::syncFaceList(mesh, veto, bitOrEqOp<CutMask>());
        changed = false;
        for (label f : sides)
            if (veto[f])
            {
                const label a = mesh.faceOwner()[f], b = mesh.isInternalFace(f) ? mesh.faceNeighbour()[f] : a;
                changed |= bool((cuts[a] | cuts[b]) & veto[f]);
                cuts[a] &= ~veto[f];
                cuts[b] &= ~veto[f];
            }
    } while (returnReduce(changed, orOp<bool>()));
}

}

// Before extrusion, approximate the requested seed height per snapped face.
scalar Foam::estimateFirstLayer(const fvMesh& mesh, const layerParameters& params, const labelList& levels, scalar baseSize, const prismLimits& limits)
{
    if (limits.firstLayerThickness > 0)
        return limits.firstLayerThickness;
    DynamicList<scalar> samples;
    forAll(params.numLayers(), p)
    {
        if (params.numLayers()[p] <= 0)
            continue;
        const scalar depth = layerParameters::layerThickness(
            params.layerModels()[p], 1, params.firstLayerThickness()[p], params.finalLayerThickness()[p], params.thickness()[p], params.expansionRatio()[p]);
        for (label c : mesh.boundaryMesh()[p].faceCells())
        {
            const scalar h = params.relativeSizes()[p] ? depth * std::ldexp(baseSize, -levels[c]) : depth;
            if (h > 0)
                samples.append(h);
        }
    }
    return medianThickness(samples) / stackFactor(limits.target, limits.growth);
}

void Foam::subdividePrisms(autoPtr<fvMesh>& working, const layerParameters& params, const dictionary& quality, prismLimits limits)
{
    const label target = limits.target;
    const scalar growth = limits.growth;
    const auto& seed = working();
    const word instance = seed.facesInstance();
    // Include all selected wall faces, even where extrusion terminated.
    DynamicList<label> walls;
    forAll(params.numLayers(), patchi)
    {
        const label depth = params.numLayers()[patchi];
        if (depth <= 0)
            continue;
        if (depth != 1)
            FatalErrorInFunction << "Subdivision requires one seed layer per selected patch" << exit(FatalError);
        const auto& patch = seed.boundaryMesh()[patchi];
        forAll(patch, i) walls.append(patch.start() + i);
    }
    const label totalWalls = returnReduce(walls.size(), sumOp<label>());
    if (!totalWalls)
        FatalErrorInFunction << "No wall faces selected for subdivision" << exit(FatalError);

    // Read actual extrusion depths once. Zero marks a missing seed and
    // must not pull the global reference towards zero.
    DynamicList<scalar> depths;
    {
        const volScalarField thickness(IOobject("thickness", seed.time().timeName(), seed, IOobject::MUST_READ, IOobject::NO_WRITE, IOobject::NO_REGISTER), seed);
        forAll(params.numLayers(), p) if (params.numLayers()[p] > 0) for (scalar h : thickness.boundaryField()[p]) if (h > 0) depths.append(h);
    }
    const scalar median = medianThickness(depths);
    const scalar automatic = median / stackFactor(target, growth);
    const bool manual = limits.firstLayerThickness > 0;
    const scalar height = manual ? limits.firstLayerThickness : automatic;
    // Require a feasible stack with a growth rate within a factor of two
    // of the request. Outward-growing layers must not need to shrink.
    const scalar low = max(0.2 * automatic, median / stackFactor(target, 2 * growth));
    const scalar high = min(5 * automatic, median / stackFactor(target, growth >= 1 ? max(1.0, 0.5 * growth) : 0.5 * growth));
    if (!(automatic > 0 && std::isfinite(automatic)) || (manual && (height < low || height > high)))
        FatalErrorInFunction << "Invalid firstLayerThickness " << height << " m for " << target
                             << " layers at growthRatio " << growth << ". Expected [" << low << ", " << high
                             << "] m or a negative value for automatic sizing (" << automatic << " m)." << exit(FatalError);
    limits.reference = 0.5 * height;
    Info << nl << "Prism subdivision:" << nl
         << "    target layers                " << target << nl
         << "    growth ratio                 " << growth << nl
         << "    first layer mode             " << (manual ? "manual" : "automatic") << nl
         << "    median seed thickness (m)    " << median << nl
         << "    first layer thickness (m)    " << height << endl;

    // Identify contacts from the point set, including points owned by another
    // rank. Track parent cells independently of the number of wall polygons.
    boolList surface(seed.nPoints(), false);
    labelList kind(seed.nCells(), -1), parent(seed.nCells(), -1);
    for (label f : walls)
    {
        kind[seed.faceOwner()[f]] = 2;
        for (label p : seed.faces()[f])
            surface[p] = true;
    }
    syncTools::syncPointList(seed, surface, orEqOp<bool>(), false);
    forAll(surface, p) if (surface[p]) for (label c : seed.pointCells()[p])
    {
        parent[c] = c;
        if (kind[c] >= 1)
            continue;
        kind[c] = 0;
        for (label e : seed.cellEdges()[c])
            if (surface[seed.edges()[e].start()] && surface[seed.edges()[e].end()])
            {
                kind[c] = 1;
                break;
            }
    }

    // Plan each rail once on the seed. A corner has no wall polygon, so use
    // fewer outer cuts there to avoid tiny wedge and tetrahedron volumes.
    const label n = target;
    List<scalarField> positions(seed.nEdges());
    forAll(seed.edges(), e)
    {
        const edge& rail = seed.edges()[e];
        if (surface[rail.start()] != surface[rail.end()])
            positions[e] = interfacePositions(rail.mag(seed.points()), height, growth, n);
    }
    labelListList loops(seed.nCells());
    List<CutMask> cuts(seed.nCells(), Zero);
    forAll(kind, c) if (kind[c] >= 0)
    {
        loops[c] = sectionLoop(seed, c, surface);
        if (loops[c].empty())
            continue;
        if (kind[c] < 2)
            cuts[c] = CutMask(1) << max(label(1), kind[c] == 0 ? n * 9 / 10 : n * 4 / 5);
        else
            for (label k = 1; k < n; ++k)
                cuts[c] |= CutMask(1) << k;
    }
    // Validate completed stacks, never intermediate thin cuts against a
    // temporary uncut remainder. Coarsen only the offending neighbourhood.
    labelList newWalls(walls.size());
    for (label attempt = 0;; ++attempt)
    {
        balanceColumns(seed, cuts, kind, surface, limits, n);
        autoPtr<fvMesh> next;
        const auto map = buildColumns(seed, surface, loops, positions, cuts, n, next);
        const fvMesh& t = next();
        const auto& old = map().cellMap();
        labelHashSet bad;
        // The first quality check precedes the configured retries.
        Info << nl << "Subdivision iteration: " << attempt + 1
             << '/' << limits.maxBatchRetries + 1 << endl;
        motionSmoother::checkMesh(false, t, quality, bad);
        const auto small = smallNeighbours(t, limits.volumeRatio);
        boolList hard(seed.nCells(), false), invalid(t.nCells(), false);
        boolList touched(seed.nPoints(), false);
        for (label f : bad)
        {
            const label a = old[t.faceOwner()[f]];
            const label b = t.isInternalFace(f) ? old[t.faceNeighbour()[f]] : a;
            hard[a] = hard[b] = true;
            invalid[t.faceOwner()[f]] = true;
            if (t.isInternalFace(f))
                invalid[t.faceNeighbour()[f]] = true;
            if (!cuts[a] && !cuts[b])
            {
                for (label p : seed.cellPoints()[a])
                    touched[p] = true;
                for (label p : seed.cellPoints()[b])
                    touched[p] = true;
            }
        }
        // Remove just the interface beside an undersized daughter. Appended
        // children of each seed follow their insertion order from wall to core.
        List<CutMask> remaining(cuts), remove(seed.nCells(), Zero);
        boolList ratioRepair(seed.nCells(), false);
        forAll(old, c)
        {
            const label src = old[c];
            const CutMask top = remaining[src] & -remaining[src];
            remaining[src] ^= top;
            if (invalid[c] && top)
                remove[src] |= top;
            // Apply the limit to every daughter on every retry. The last
            // daughter has only a lower interface, the highest set bit.
            if (small[c] && cuts[src])
            {
                CutMask cut = top ? top : cuts[src];
                while (cut & (cut - 1))
                    cut &= cut - 1;
                remove[src] |= cut;
                ratioRepair[src] = true;
            }
        }
        forAll(walls, w)
        {
            const label f = map().reverseFaceMap()[walls[w]];
            newWalls[w] = f;
            const label c = old[t.faceOwner()[f]];
            if (wallDistance(t, f) < limits.minimum())
                remove[c] |= cuts[c] & -cuts[c];
        }
        syncTools::syncPointList(seed, touched, orEqOp<bool>(), false);
        label changed = 0;
        forAll(cuts, c) if (cuts[c])
        {
            bool adjacent = false;
            for (label p : seed.cellPoints()[c])
                adjacent |= touched[p];
            if (!adjacent && !hard[c] && !remove[c])
                continue;
            const CutMask before = cuts[c];
            if (adjacent || (hard[c] && (attempt >= 2 || !remove[c])))
            {
                CutMask keep = 0;
                label j = 0;
                if (attempt < 4)
                    for (CutMask m = cuts[c]; m; m &= m - 1)
                        if (++j % 2 == 0)
                            keep |= m & -m;
                cuts[c] = keep;
            }
            else
                cuts[c] &= ~remove[c];
            // Try a single shared interface before abandoning a contact.
            // Keep it farther from the vertex on tapered contacts.
            if (!cuts[c] && attempt < 4 && !ratioRepair[c])
            {
                const label k = kind[c] == 2 && attempt < 2 ? (n + 1) / 2 : n * 3 / 4;
                const CutMask single = CutMask(1) << k;
                if (before != single)
                    cuts[c] = single;
            }
            ++changed;
        }
        reduce(changed, sumOp<label>());
        const label failures = returnReduce(bad.size(), sumOp<label>());
        if (changed && attempt < limits.maxBatchRetries)
            continue;
        if (failures)
            FatalErrorInFunction << failures << " invalid faces remain after subdivision" << exit(FatalError);
        parent = old;
        forAll(parent, c) if (kind[parent[c]] < 0) parent[c] = -1;
        forAll(walls, w) walls[w] = newWalls[w];
        working = std::move(next);
        break;
    }

    Info << nl << "Final mesh statistics" << nl << "---------------------" << nl;
    // Count actual child cells, including seeds for which no loop was possible.
    labelList descendants(kind.size(), Zero);
    for (label c : parent)
        if (c >= 0)
            ++descendants[c];
    Info << "Uncut wall contacts:" << nl;
    for (label k = 2; k >= 0; --k)
    {
        label total = 0, uncut = 0;
        forAll(kind, c) if (kind[c] == k)
        {
            ++total;
            uncut += descendants[c] < 2;
        }
        reduce(total, sumOp<label>());
        reduce(uncut, sumOp<label>());
        Info << (k == 2 ? "    face     " : k == 1 ? "    edge     "
                                                   : "    point    ")
             << uncut << '/' << total << endl;
    }
    fvMesh& result = working();
    balanceVolumes(result, quality, limits.volumeRatio);
    label actualWalls = 0;
    for (label i = 0; i < result.boundaryMesh().nNonProcessor(); ++i)
        if (params.numLayers()[i] > 0)
            actualWalls += result.boundaryMesh()[i].size();
    if (returnReduce(actualWalls, sumOp<label>()) != totalWalls)
        FatalErrorInFunction << "Wall polygon count changed" << exit(FatalError);
    boolList full(walls.size(), false);
    labelList cells(target), bottoms(target);
    // Measure expansion from successive cap centres on verified stacks.
    DynamicList<scalar> ratios;
    const auto& centres = result.faceCentres();
    forAll(walls, w)
    {
        full[w] = fullWallColumn(result, walls[w], parent[result.faceOwner()[walls[w]]], parent, cells, bottoms);
        if (!full[w])
            continue;
        scalar last = 0;
        forAll(cells, i)
        {
            const label base = bottoms[i];
            const label cap = i + 1 < target ? bottoms[i + 1] : oppositeCap(result, cells[i], result.faces()[base], base);
            if (cap < 0)
                break;
            const scalar h = mag(centres[cap] - centres[base]);
            if (last > VSMALL)
                ratios.append(h / last);
            last = h;
        }
    }
    const auto allRatios = sortedDistances(scalarField(ratios));
    const label nr = allRatios.size();
    if (nr)
        Info << nl << "Measured growth on full stacks (cap centre spacing):" << nl
             << "    p05        " << allRatios[nr / 20] << nl
             << "    median     " << allRatios[nr / 2] << nl
             << "    p95        " << allRatios[nr - 1 - nr / 20] << nl
             << "    samples    " << nr << endl;
    reportFinalMesh(result, walls, full, target, limits);
    result.setInstance(instance);
    if (!result.write())
        FatalErrorInFunction << "Mesh write failed" << exit(FatalError);
}
