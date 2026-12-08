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
    Repair near-wall prism gaps and check the quality of proposed cuts.

\*---------------------------------------------------------------------------*/

#include "prismGapRepair.H"
#include "cellCuts.H"
#include "OSspecific.H"
#include <cstdlib>
#include "meshCutter.H"
#include "polyTopoChange.H"
#include "mapPolyMesh.H"
#include "motionSmoother.H"
#include "syncTools.H"
#include "globalIndex.H"
#include "processorPolyPatch.H"
#include <algorithm>

namespace Foam
{
autoPtr<cellCuts> makePrismCuts(const std::function<autoPtr<cellCuts>()>& construct)
{
    // cellCuts warns and dumps three OBJ files for every cell whose anchors look
    // geometrically inconsistent, even with verbosity disabled, and still cuts it.
    // Keep OpenFOAM's intermediate diagnostics out of the case directory.
    const fileName previousDir(cwd());
    char scratch[] = "/tmp/snappyHexMeshPlus-XXXXXX";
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
    autoPtr<cellCuts> cuts = construct();
    Pout.stdStream().rdbuf(poutBuffer);
    messageStream::level = messageLevel;
    if (!chDir(previousDir) || !rmDir(scratch))
        FatalErrorInFunction << "Cannot clean diagnostic directory " << scratch << exit(FatalError);
    return cuts;
}

namespace
{
struct Ring
{
    labelList points;
    scalarField weights;
    scalar score;
};

struct Gap
{
    label cell;
    labelList base;
    bool first;
    label nextChoice;
};

// Follow the straight longitudinal edges left by the preceding cutter. A
// point on such an edge is a possible endpoint of a neighbouring layer.
List<labelList> rails(const fvMesh& mesh, const Gap& gap)
{
    DynamicList<labelList> lines;
    const labelList& edges = mesh.cellEdges()[gap.cell];
    for (const label p : gap.base)
        for (const label ei : mesh.pointEdges()[p])
        {
            if (!edges.found(ei))
                continue;
            label q = mesh.edges()[ei].otherVertex(p);
            if (gap.base.found(q))
                continue;
            const vector dir = normalised(mesh.points()[q] - mesh.points()[p]);
            DynamicList<label> line;
            line.append(p);
            for (;;)
            {
                line.append(q);
                label next = -1;
                for (const label e : mesh.pointEdges()[q])
                {
                    if (!edges.found(e))
                        continue;
                    const label v = mesh.edges()[e].otherVertex(q);
                    if ((vector(normalised(mesh.points()[v] - mesh.points()[q])) & dir) > 1 - 1e-7)
                    {
                        next = v;
                        break;
                    }
                }
                if (next < 0 || gap.base.found(next))
                    break;
                q = next;
            }
            lines.append(labelList(line));
        }
    return lines;
}

// Order the chosen vertices into one closed loop using the cell's side
// polygons. Each chord must lie on a single face, including across ranks.
bool orderRing(const fvMesh& mesh, label celli, const labelList& verts, labelList& loop)
{
    List<DynamicList<label>> adj(verts.size());
    for (const label f : mesh.cells()[celli])
    {
        label a = -1, b = -1;
        forAll(verts, i)
        {
            const label token = verts[i];
            const bool onFace = token < mesh.nPoints()
                ? mesh.faces()[f].found(token)
                : mesh.faceEdges()[f].found(token - mesh.nPoints());
            if (!onFace)
                continue;
            if (b >= 0)
                return false;
            if (a < 0)
                a = i;
            else
                b = i;
        }
        if (b >= 0 && !adj[a].found(b))
        {
            adj[a].append(b);
            adj[b].append(a);
        }
    }
    for (const auto& list : adj)
        if (list.size() != 2)
            return false;
    loop.setSize(verts.size());
    label prev = -1, i = 0;
    forAll(loop, j)
    {
        if (j && i == 0)
            return false;
        loop[j] = verts[i];
        const label next = adj[i][0] == prev ? adj[i][1] : adj[i][0];
        prev = i;
        i = next;
    }
    return i == 0;
}

// Use existing side-interface heights, independent of targetLayers. Rank
// plausible cuts by estimated volume jumps; actual volumes decide acceptance.
DynamicList<Ring> choices(const fvMesh& mesh, const Gap& gap, const boolList& originalPoints, const scalar limit, bool& hanging)
{
    DynamicList<Ring> result;
    const auto lines = rails(mesh, gap);
    // Only endpoints present when the pass started can propose a new level.
    // Interpolated rail points cannot start a cascade of artificial levels.
    label longest = -1, most = 0;
    forAll(lines, i)
    {
        label count = 0;
        for (label j = 1; j + 1 < lines[i].size(); ++j)
            count += originalPoints[lines[i][j]];
        if (count > most)
        {
            most = count;
            longest = i;
        }
    }
    hanging = most > 0;
    if (!hanging || lines.size() < 3)
        return result;
    List<scalarField> heights(lines.size());
    forAll(lines, i)
    {
        const auto& l = lines[i];
        auto& h = heights[i];
        h.setSize(l.size());
        const point& start = mesh.points()[l.first()];
        const scalar length = mag(mesh.points()[l.last()] - start);
        forAll(l, j)
            h[j] = mag(mesh.points()[l[j]] - start) / length;
    }
    const scalar volume = mesh.cellVolumes()[gap.cell];
    scalar outer = 0;
    for (const label f : mesh.cells()[gap.cell])
    {
        if (!mesh.isInternalFace(f))
            continue;
        bool top = true;
        for (const label p : mesh.faces()[f])
        {
            bool endpoint = false;
            for (const auto& line : lines)
                endpoint |= line.last() == p;
            top &= endpoint;
        }
        if (top)
        {
            const label own = mesh.faceOwner()[f], nei = mesh.faceNeighbour()[f];
            outer = max(outer, mesh.cellVolumes()[own == gap.cell ? nei : own] / volume);
        }
    }
    // Even the entire unsplit cell is too small for this fixed neighbour.
    // Cutting it can only reduce the volume left against the outer cap.
    if (outer > limit)
        return result;
    for (label j = 1; j + 1 < heights[longest].size(); ++j)
    {
        if (!originalPoints[lines[longest][j]])
            continue;
        const scalar t = heights[longest][j];
        DynamicList<label> verts;
        DynamicList<scalar> weights;
        forAll(lines, i)
        {
            const auto& h = heights[i];
            const auto& l = lines[i];
            label k = 1;
            while (k + 1 < h.size() && h[k] < t)
                ++k;
            label snap = mag(h[k] - t) < mag(h[k - 1] - t) ? k : k - 1;
            label token;
            scalar weight = -GREAT;
            if (snap > 0 && snap + 1 < l.size() && mag(h[snap] - t) < 0.04)
                token = l[snap];
            else
            {
                // Carry a neighbouring interface through a coarse side face.
                // A missing endpoint becomes a conforming cut on its rail.
                label edgei = -1;
                for (const label e : mesh.pointEdges()[l[k]])
                    if (mesh.edges()[e].otherVertex(l[k]) == l[k - 1])
                    {
                        edgei = e;
                        break;
                    }
                if (edgei < 0 || h[k] <= h[k - 1])
                    break;
                weight = (t - h[k - 1]) / (h[k] - h[k - 1]);
                if (mesh.edges()[edgei].start() != l[k - 1])
                    weight = 1 - weight;
                token = mesh.nPoints() + edgei;
            }
            if (verts.found(token))
                break;
            verts.append(token);
            weights.append(weight);
        }
        labelList loop;
        if (verts.size() != lines.size() || !orderRing(mesh, gap.cell, verts, loop))
            continue;
        scalarField ordered(loop.size());
        forAll(loop, k)
            ordered[k] = weights[verts.find(loop[k])];
        const scalar score = max(max(t / (1 - t), (1 - t) / t), outer / (1 - t));
        result.append(Ring {std::move(loop), std::move(ordered), score});
    }
    std::stable_sort(result.begin(), result.end(), [](const Ring& a, const Ring& b) {
        return a.score < b.score;
    });
    return result;
}

// Build a mesh change from disjoint rings. The explicit-loop constructor
// synchronises vertex-to-vertex diagonals on both sides of processor patches.
void cutRings(const fvMesh& mesh, const labelList& cells, const labelListList& loops, const List<scalarField>& weights, polyTopoChange& change)
{
    const autoPtr<cellCuts> localCuts = makePrismCuts([&] {
        return autoPtr<cellCuts>::New(mesh, cells, loops, weights, false);
    });
    const cellCuts& cuts = localCuts();
    meshCutter cutter(mesh);
    // Edge orientation can reverse across a processor boundary. Transfer
    // signed offsets from the midpoint in the receiving edge's orientation.
    scalarField offsets(mesh.nEdges(), Zero);
    forAll(loops, i)
        forAll(loops[i], j) if (loops[i][j] >= mesh.nPoints())
            offsets[loops[i][j] - mesh.nPoints()] = weights[i][j] - 0.5;
    syncTools::syncEdgeList(mesh, offsets, maxMagSqrEqOp<scalar>(), scalar(0), mapDistribute::transform(), flipOp());
    forAll(offsets, i)
        offsets[i] += 0.5;
    cellCuts synced(mesh, cuts.pointIsCut(), cuts.edgeIsCut(), offsets, cuts.faceSplitCut(), cuts.cellLoops(), cuts.nLoops(), cuts.cellAnchorPoints(), false);
    cutter.setRefinement(synced, change);
}

// Remote cell volumes for coupled faces; physical boundaries have no neighbour.
scalarField outsideVolumes(const fvMesh& mesh)
{
    scalarField v(mesh.nBoundaryFaces());
    forAll(v, b)
        v[b] = mesh.cellVolumes()[mesh.faceOwner()[mesh.nInternalFaces() + b]];
    syncTools::swapBoundaryFaceList(mesh, v);
    return v;
}

// Around a new cap, every pair of faces must meet in a single contiguous
// edge chain. A complete face embedded in another polygon is a duplicate.
bool conformingCap(const fvMesh& mesh, label cap)
{
    labelHashSet touched;
    for (const label p : mesh.faces()[cap])
        for (const label f : mesh.pointFaces()[p])
            touched.insert(f);
    for (const label f : touched)
    {
        Map<label> sharedPoints, sharedEdges;
        for (const label p : mesh.faces()[f])
            for (const label g : mesh.pointFaces()[p])
                if (g != f)
                    ++sharedPoints(g, 0);
        for (const label e : mesh.faceEdges()[f])
            for (const label g : mesh.edgeFaces()[e])
                if (g != f)
                    ++sharedEdges(g, 0);
        forAllConstIters(sharedPoints, it)
        {
            const label n = it.val(), g = it.key();
            if (n > 1 && (n == min(mesh.faces()[f].size(), mesh.faces()[g].size()) || sharedEdges(g, 0) != n - 1))
                return false;
        }
    }
    return true;
}

scalar ratio(scalar a, scalar b)
{
    return min(a, b) > VSMALL ? max(a, b) / min(a, b) : GREAT;
}
}

void reportPrismVolumeJump(const fvMesh& mesh, const char* stage)
{
    const auto remote = outsideVolumes(mesh);
    scalar peak = 0;
    point where(Zero);
    forAll(mesh.faces(), f)
    {
        scalar other;
        if (mesh.isInternalFace(f))
            other = mesh.cellVolumes()[mesh.faceNeighbour()[f]];
        else if (mesh.boundaryMesh()[mesh.boundaryMesh().whichPatch(f)].coupled())
            other = remote[f - mesh.nInternalFaces()];
        else
            continue;
        const scalar jump = ratio(mesh.cellVolumes()[mesh.faceOwner()[f]], other);
        if (jump > peak)
        {
            peak = jump;
            where = mesh.faceCentres()[f];
        }
    }
    const scalar global = returnReduce(peak, maxOp<scalar>());
    const label rank = returnReduce(peak == global ? Pstream::myProcNo() : labelMax, minOp<label>());
    if (Pstream::myProcNo() != rank)
        where = Zero;
    reduce(where, sumOp<vector>());
    Info << "Maximum adjacent cell volume ratio " << stage << ": " << global << " at " << where << endl;
}

void repairPrismGaps(autoPtr<fvMesh>& workingMesh, labelUList& walls, labelList& origin, const label nColumns, const dictionary& quality, const scalar limit, const label maxIter)
{
    const fvMesh& initialMesh = workingMesh();
    labelList descendants(nColumns, Zero);
    for (const label w : origin)
        if (w >= 0)
            ++descendants[w];
    boolList surface(initialMesh.nPoints(), false);
    for (const label f : walls)
    {
        for (const label p : initialMesh.faces()[f])
            surface[p] = true;
    }
    syncTools::syncPointList(initialMesh, surface, orEqOp<bool>(), false);
    DynamicList<Gap> pending;
    forAll(origin, c)
    {
        if (origin[c] >= 0 && descendants[origin[c]] > 1)
            continue;
        DynamicList<label> base;
        for (const label p : initialMesh.cellPoints()[c])
            if (surface[p])
                base.append(p);
        if (!base.empty())
            pending.append(Gap {c, labelList(base), true, 0});
    }

    // An unassigned wall cell can start a new column when it has one wall base.
    // Establish reporting ancestry after selecting the repair candidates.
    {
        labelList baseWall(initialMesh.nCells(), -1);
        forAll(walls, w)
        {
            const label c = initialMesh.faceOwner()[walls[w]];
            baseWall[c] = baseWall[c] == -1 ? w : -2;
        }
        forAll(origin, c) if (origin[c] < 0 && baseWall[c] >= 0) origin[c] = baseWall[c];
    }

    label initial = 0, fixed = 0, added = 0;
    scalar worst = 0;
    point worstAt(Zero);
    bool initialScan = true;
    boolList originalPoints(initialMesh.nPoints(), true);
    // Count outer repair sweeps; candidate batches within a sweep share its number.
    label iteration = 0;
    while (returnReduce(pending.size(), sumOp<label>()))
    {
        const fvMesh& mesh = workingMesh();
        if (iteration == maxIter)
        {
            Info << "Reached gapRepairMaxIter " << maxIter << endl;
            break;
        }
        Info << nl << "Prism gap repair iteration " << ++iteration;
        if (maxIter > 0)
            Info << " (max " << maxIter << ")";
        Info << nl << "-----------------------------------" << endl;
        label trialNumber = 0;
        List<DynamicList<Ring>> options(pending.size());
        labelList choice(pending.size(), Zero);
        forAll(pending, i)
        {
            choice[i] = pending[i].nextChoice;
            bool hanging;
            options[i] = choices(mesh, pending[i], originalPoints, limit, hanging);
            if (initialScan && hanging)
                ++initial;
        }
        initialScan = false;
        DynamicList<Gap> next;
        autoPtr<fvMesh> accepted;
        // Revalidate the successful subset on its own before changing the mesh.
        // A difficult cell must not hold the whole batch while it tries every ring.
        boolList survivors(pending.size(), true);
        globalIndex ids(mesh.nCells());
        for (;;)
        {
            // Two trial cuts sharing points could propose conflicting diagonals.
            // Select a global independent set; defer the others to the next round.
            labelList priority(mesh.nPoints(), labelMax);
            DynamicList<label> localBatch;
            // Reserve first cuts before extra layers on each shared point.
            // A first cut on another part of the aircraft need not stall this batch.
            for (const bool first : {true, false})
            {
                forAll(pending, i)
                {
                    if (!survivors[i] || choice[i] >= options[i].size() || pending[i].first != first)
                        continue;
                    const label c = pending[i].cell;
                    const auto& points = mesh.cellPoints()[c];
                    bool available = true;
                    for (const label p : points)
                        available &= priority[p] == labelMax;
                    if (!available)
                        continue;
                    localBatch.append(i);
                    for (const label p : points)
                        priority[p] = ids.toGlobal(c);
                }
                syncTools::syncPointList(mesh, priority, minEqOp<label>(), labelMax);
            }
            DynamicList<label> selected, cells;
            DynamicList<labelList> loops;
            DynamicList<scalarField> weights;
            for (const label i : localBatch)
            {
                const label c = pending[i].cell;
                bool free = true;
                for (const label p : mesh.cellPoints()[c])
                    free &= priority[p] == ids.toGlobal(c);
                if (!free)
                    continue;
                selected.append(i);
                cells.append(c);
                loops.append(options[i][choice[i]].points);
                weights.append(options[i][choice[i]].weights);
            }
            if (!returnReduce(cells.size(), sumOp<label>()))
                break;
            autoPtr<fvMesh> trial;
            polyTopoChange candidate(mesh);
            cutRings(mesh, cells, loops, weights, candidate);
            const IOobject io(mesh.name(), mesh.time().timeName(), mesh.time(), IOobject::NO_READ, IOobject::NO_WRITE, false);
            autoPtr<mapPolyMesh> mapping = candidate.makeMesh(trial, io, mesh);
            const auto& t = trial();
            labelHashSet bad;
            Info << "Gap repair quality trial " << ++trialNumber << endl;
            motionSmoother::checkMesh(false, t, quality, bad);
            boolList badPoint(t.nPoints(), false);
            for (const label f : bad)
            {
                // A split side face also changes the neighbouring cell centre.
                for (const label p : t.cellPoints()[t.faceOwner()[f]])
                    badPoint[p] = true;
                if (t.isInternalFace(f))
                    for (const label p : t.cellPoints()[t.faceNeighbour()[f]])
                        badPoint[p] = true;
            }
            // Mesh-quality dictionaries do not test closed cell shells. A
            // geometrically plausible chord can disconnect a compound side.
            labelHashSet openCells;
            t.checkClosedCells(false, &openCells);
            for (const label c : openCells)
                for (const label p : t.cellPoints()[c])
                    badPoint[p] = true;
            // A processor face becomes one internal face on reconstruction.
            // Both copies must represent the same polygon after a face split.
            pointField peer(t.nBoundaryFaces());
            forAll(peer, b)
                peer[b] = t.faceCentres()[t.nInternalFaces() + b];
            syncTools::swapBoundaryFacePositions(t, peer);
            for (const polyPatch& patch : t.boundaryMesh())
                if (isA<processorPolyPatch>(patch))
                    forAll(patch, j)
                    {
                        const label f = patch.start() + j;
                        if (mag(t.faceCentres()[f] - peer[f - t.nInternalFaces()])
                            > 1e-7 * Foam::sqrt(mag(t.faceAreas()[f])))
                            for (const label p : t.faces()[f])
                                badPoint[p] = true;
                    }
            syncTools::syncPointList(t, badPoint, orEqOp<bool>(), false);
            labelList index(mesh.nCells(), -1);
            forAll(cells, k)
                index[cells[k]] = k;
            labelList caps(cells.size(), -1);
            const auto& parent = mapping().cellMap();
            for (label f = 0; f < t.nInternalFaces(); ++f)
            {
                const label a = parent[t.faceOwner()[f]], b = parent[t.faceNeighbour()[f]];
                if (a >= 0 && a == b && index[a] >= 0)
                    caps[index[a]] = f;
            }
            const auto remote = outsideVolumes(t);
            // Only commit a batch that passed together. Replacing a rejected
            // neighbour can shift a shared face centre, so recheck the retained cuts.
            List<scalar> jump(cells.size(), 0);
            boolList validCuts(pending.size(), false);
            label success = 0;
            forAll(cells, k)
            {
                const label f = caps[k], i = selected[k];
                bool valid = f >= 0;
                if (valid)
                {
                    labelHashSet tips;
                    const auto lines = rails(mesh, pending[i]);
                    for (const auto& line : lines)
                        tips.insert(line.last());
                    labelHashSet ends;
                    for (const label old : mesh.cells()[cells[k]])
                    {
                        bool top = true, base = true;
                        for (const label p : mesh.faces()[old])
                        {
                            top &= tips.found(p);
                            base &= pending[i].base.found(p);
                        }
                        if (top || base)
                            ends.insert(old);
                    }
                    const label a = t.faceOwner()[f], b = t.faceNeighbour()[f];
                    jump[k] = ratio(t.cellVolumes()[a], t.cellVolumes()[b]);
                    for (const label c : {a, b})
                    {
                        for (const label p : t.cellPoints()[c])
                            valid &= !badPoint[p];
                        // Inspect both ends of the stack. Lateral neighbours
                        // have a shared longitudinal edge with the inserted cap.
                        for (const label g : t.cells()[c])
                        {
                            if (!ends.found(mapping().faceMap()[g]))
                                continue;
                            if (t.isInternalFace(g))
                            {
                                const label n = t.faceOwner()[g] == c ? t.faceNeighbour()[g] : t.faceOwner()[g];
                                jump[k] = max(jump[k], ratio(t.cellVolumes()[c], t.cellVolumes()[n]));
                            }
                            else if (t.boundaryMesh()[t.boundaryMesh().whichPatch(g)].coupled())
                                jump[k] = max(jump[k], ratio(t.cellVolumes()[c], remote[g - t.nInternalFaces()]));
                        }
                    }
                    valid &= jump[k] <= limit;
                    valid = valid && conformingCap(t, f);
                }
                if (valid)
                {
                    validCuts[i] = true;
                    ++success;
                }
                else
                    ++choice[i];
            }
            if (returnReduce(success != cells.size(), orOp<bool>()))
            {
                if (returnReduce(success, sumOp<label>()))
                    survivors.transfer(validCuts);
                else
                    survivors = true;
                continue;
            }
            forAll(cells, k) if (jump[k] > worst)
            {
                worst = jump[k];
                worstAt = t.faceCentres()[caps[k]];
            }
            // The trial already owns the checked points, patches, zones and cell
            // addressing. Keep that mesh instead of executing the same cuts twice.
            boolList mappedPoints(t.nPoints(), false);
            forAll(originalPoints, p) if (originalPoints[p])
                mappedPoints[mapping().reversePointMap()[p]] = true;
            originalPoints.transfer(mappedPoints);
            forAll(pending, i)
            {
                Gap g = pending[i];
                if (choice[i] >= options[i].size())
                    continue;
                g.nextChoice = choice[i];
                const label slot = index[g.cell];
                const label f = slot >= 0 ? caps[slot] : -1;
                for (label& p : g.base)
                    p = mapping().reversePointMap()[p];
                if (f < 0)
                    g.cell = mapping().reverseCellMap()[g.cell];
                else
                {
                    const label a = t.faceOwner()[f], b = t.faceNeighbour()[f];
                    const bool aLower = t.cellPoints()[a].found(g.base.first());
                    next.append(Gap {aLower ? b : a, t.faces()[f], false, 0});
                    g.cell = aLower ? a : b;
                    fixed += g.first;
                    g.first = false;
                    g.nextChoice = 0;
                    ++added;
                }
                next.append(std::move(g));
            }
            // Carry wall bases and column ancestry onto the accepted topology.
            for (label& wall : walls)
                wall = mapping().reverseFaceMap()[wall];
            labelList newOrigin(parent.size(), -1);
            forAll(parent, c) if (parent[c] >= 0) newOrigin[c] = origin[parent[c]];
            origin.transfer(newOrigin);
            accepted = std::move(trial);
            break;
        }
        if (!accepted)
            break;
        workingMesh = std::move(accepted);
        pending.transfer(next);
    }
    reduce(initial, sumOp<label>());
    reduce(fixed, sumOp<label>());
    reduce(added, sumOp<label>());
    const scalar peak = returnReduce(worst, maxOp<scalar>());
    const label winner = returnReduce(worst == peak ? Pstream::myProcNo() : labelMax, minOp<label>());
    if (Pstream::myProcNo() != winner)
        worstAt = Zero;
    reduce(worstAt, sumOp<vector>());
    Info << "Single near-wall cells with terminating layer edges: " << initial << " before repair, "
         << initial - fixed << " remaining; " << added << " internal layer cuts added" << nl;
    if (added)
        Info << "Worst accepted gap-repair axial volume ratio: " << peak << " at " << worstAt << endl;
}
}
