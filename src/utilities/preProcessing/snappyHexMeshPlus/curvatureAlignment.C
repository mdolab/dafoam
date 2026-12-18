// Align snapped wall edges using the local change in STL normals.
#include "curvatureAlignment.H"
#include "IOmanip.H"
#include "motionSmoother.H"
#include "syncTools.H"
#include "triSurfaceMesh.H"
#include "globalIndex.H"
#include "refinementSurfaces.H"
#include "polyTopoChange.H"
#include "mapPolyMesh.H"
#include "wallPolyPatch.H"
#include <map>
#include <set>
#include <queue>
#include <vector>

namespace Foam
{
namespace
{
// Fit the symmetric shape operator in the tangent plane. The direction
// with smaller absolute curvature follows the local ridge, if one exists.
vector slowDirection(const face& f, const pointField& p, const vectorField& normals, const scalar minTurn, const scalar ratio, scalar& turn)
{
    const vector n = normalised(f.areaNormal(p));
    const vector u = normalised(n ^ (p[f[1]] - p[f[0]])), v = n ^ u;
    scalar xx = 0, xy = 0, yy = 0, ux = 0, uy = 0, vx = 0, vy = 0;
    forAll(f, i)
    {
        const label a = f[i], b = f[f.fcIndex(i)];
        if (magSqr(normals[a]) < 0.5 || magSqr(normals[b]) < 0.5 || (normals[a] & normals[b]) < (minTurn > 0 ? 0.5 : -0.5))
            return Zero;
        const vector d = p[b] - p[a], dn = normals[b] - normals[a];
        const scalar x = d & u, y = d & v;
        xx += x * x;
        xy += x * y;
        yy += y * y;
        ux += x * (dn & u);
        uy += y * (dn & u);
        vx += x * (dn & v);
        vy += y * (dn & v);
    }
    const scalar det = xx * yy - xy * xy;
    if (det <= SMALL * sqr(xx + yy))
        return Zero;
    const scalar a = (ux * yy - uy * xy) / det, b = (vy * xx - vx * xy) / det;
    const scalar c = (uy * xx - ux * xy + vx * yy - vy * xy) / (2 * det);
    const scalar gap = std::hypot(a - b, 2 * c);
    const scalar high = 0.5 * (mag(a + b) + gap), low = mag(high - gap);
    // Ignore flat and nearly isotropic regions at the current mesh scale.
    if (high <= ratio * low || high * std::sqrt((xx + yy) / f.size()) < minTurn)
        return Zero;
    turn = high * std::sqrt((xx + yy) / f.size());
    const scalar theta = 0.5 * std::atan2(2 * c, a - b);
    return (a + b >= 0) ? std::cos(theta) * v - std::sin(theta) * u : std::cos(theta) * u + std::sin(theta) * v;
}

// Graph vertices are shared across processor boundaries. Strong turning
// makes a vertex a cheaper route along a ridge than its flatter neighbours.
struct ChainVertex
{
    point position = Zero;
    scalar turn = 0;
    std::vector<label> neighbours;
    scalar distance = GREAT;
    label previous = -1;
    bool taken = false;
    vector shift = Zero;
    bool onChain = false;
};

// Two graph sweeps locate the ends of a connected strip. The last sweep
// traces a continuous path through the strongest part of the curved band.
label traceStrip(std::map<label, ChainVertex>& graph, label seed, bool weighted, std::vector<label>& visited)
{
    using Item = std::pair<scalar, label>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pending;
    graph.at(seed).distance = 0;
    graph.at(seed).previous = -1;
    pending.emplace(0, seed);
    label far = seed;
    visited.clear();
    while (!pending.empty())
    {
        const Item top = pending.top();
        pending.pop();
        const auto& a = graph.at(top.second);
        if (top.first > a.distance)
            continue;
        visited.push_back(top.second);
        far = top.second;
        for (label j : a.neighbours)
        {
            auto& b = graph.at(j);
            if (b.taken)
                continue;
            const scalar h = mag(b.position - a.position);
            const scalar cost = a.distance + h / (weighted ? sqr(0.1 + a.turn + b.turn) : 1);
            if (cost >= b.distance)
                continue;
            b.distance = cost;
            b.previous = top.second;
            pending.emplace(cost, j);
        }
    }
    for (label j : visited)
        graph.at(j).distance = GREAT;
    return far;
}

// Align complete mesh paths before relaxing the surrounding rows. The
// graph contains only active wall edges, never the volume connectivity.
void chainTargets(const fvMesh& mesh, const DynamicList<label>& faces, const DynamicList<scalar>& turns, const scalarField& length, const boolList& movable, pointField& targets, boolList& anchor, const DynamicList<vector>& axes, List<labelPair>& splits, bool reconstruct)
{
    globalIndex global(mesh.nPoints());
    labelList id(mesh.nPoints());
    forAll(id, i) id[i] = global.toGlobal(i);
    syncTools::syncPointList(mesh, id, minEqOp<label>(), labelMax);
    DynamicList<edge> localEdges;
    DynamicList<point> localPoints;
    DynamicList<scalar> localTurn;
    // Offer one diagonal per convex quad. The graph may use it only if
    // its direction follows the shallow principal curvature.
    DynamicList<edge> shortcuts;
    forAll(faces, j)
    {
        const face& f = mesh.faces()[faces[j]];
        if (reconstruct && f.size() == 4)
        {
            const auto& p = mesh.points();
            const vector area = f.areaNormal(p);
            scalar best = 0.96;
            for (label i = 0; i < 2; ++i)
            {
                if (!movable[f[i]] || !movable[f[i + 2]])
                    continue;
                const vector d = p[f[i + 2]] - p[f[i]];
                const scalar score = mag(axes[j] & vector(normalised(d)));
                const vector half = 0.5 * ((p[f[i + 1]] - p[f[i]]) ^ d);
                const scalar fraction = (area & half) / (magSqr(area) + VSMALL);
                if (score > best && fraction > 0.34 && fraction < 0.66)
                {
                    splits[j] = labelPair(i, i + 2);
                    best = score;
                }
            }
            if (splits[j].first() >= 0)
                shortcuts.append(edge(id[f[splits[j].first()]], id[f[splits[j].second()]]));
        }
        forAll(f, i)
        {
            const label a = f[i], b = f[f.fcIndex(i)];
            if (!movable[a] || !movable[b])
                continue;
            localEdges.append(edge(id[a], id[b]));
            localPoints.append(mesh.points()[a]);
            localPoints.append(mesh.points()[b]);
            localTurn.append(turns[j]);
        }
    }
    List<edgeList> edges(Pstream::nProcs());
    List<pointField> points(Pstream::nProcs());
    List<scalarField> scores(Pstream::nProcs());
    edges[Pstream::myProcNo()] = localEdges;
    points[Pstream::myProcNo()] = localPoints;
    scores[Pstream::myProcNo()] = localTurn;
    Pstream::allGatherList(edges);
    Pstream::allGatherList(points);
    Pstream::allGatherList(scores);
    std::map<label, ChainVertex> graph;
    forAll(edges, r) forAll(edges[r], i)
    {
        const edge& e = edges[r][i];
        auto& a = graph[e.start()];
        auto& b = graph[e.end()];
        a.position = points[r][2 * i];
        b.position = points[r][2 * i + 1];
        b.turn += scores[r][i];
        a.turn += scores[r][i];
        a.neighbours.push_back(e.end());
        b.neighbours.push_back(e.start());
    }
    for (auto& item : graph)
        item.second.turn /= item.second.neighbours.size();
    List<edgeList> candidates(Pstream::nProcs());
    candidates[Pstream::myProcNo()] = shortcuts;
    Pstream::allGatherList(candidates);
    std::set<std::pair<label, label>> used;
    label paths = 0, count = 0, longest = 0;
    std::vector<label> component, path;
    // Peel off each accepted path. Subsequent passes on the remaining
    // components find disjoint neighbouring rows on either side.
    for (label layer = 0; layer < (reconstruct ? 3 : 1); ++layer)
    {
        if (layer == 1)
            for (const auto& pool : candidates)
                for (const edge& e : pool)
                {
                    if (!graph.count(e.start()) || !graph.count(e.end()))
                        continue;
                    graph.at(e.start()).neighbours.push_back(e.end());
                    graph.at(e.end()).neighbours.push_back(e.start());
                }
        for (auto& item : graph)
            item.second.taken = item.second.onChain;
        for (auto& item : graph)
        {
            if (item.second.taken)
                continue;
            const label first = traceStrip(graph, item.first, false, component);
            const label last = traceStrip(graph, first, false, component);
            traceStrip(graph, first, true, component);
            for (label j : component)
                graph.at(j).taken = true;
            path.clear();
            for (label j = last; j >= 0; j = graph.at(j).previous)
                path.push_back(j);
            const label size = path.size();
            if (size < 10)
                continue;
            scalar total = 0;
            for (label j : path)
                total += graph.at(j).turn;
            if (total < (layer ? 0.15 : 0.22) * size)
                continue;
            // Additional rows must border an accepted path. Avoid creating
            // isolated diagonals on unrelated weakly curved components.
            if (layer)
            {
                label near = 0;
                for (label j : path)
                    for (label other : graph.at(j).neighbours)
                        if (graph.at(other).onChain)
                        {
                            ++near;
                            break;
                        }
                if (near * 4 < size)
                    continue;
            }
            for (label i = 0; i < size; ++i)
            {
                graph.at(path[i]).onChain = true;

                if (i)
                    used.emplace(min(path[i - 1], path[i]), max(path[i - 1], path[i]));
            }
            ++paths;
            count += size;
            longest = max(longest, size);
            // Fit a local line to the connected chain. Remove the displacement
            // along its tangent except for gentle spacing at staircase corners.
            for (label k = 1; k < size - 1; ++k)
            {
                auto& p = graph.at(path[k]);
                const label radius = min(label(layer ? 12 : 18), min(k, size - 1 - k));
                point centre = Zero;
                for (label m = k - radius; m <= k + radius; ++m)
                    centre += (radius + 1 - mag(k - m)) * graph.at(path[m]).position;
                centre /= sqr(scalar(radius + 1));
                const vector tangent = normalised(graph.at(path[k + radius]).position - graph.at(path[k - radius]).position);
                const point mid = 0.5 * (graph.at(path[k - 1]).position + graph.at(path[k + 1]).position);
                p.shift = centre - p.position + (((0.5 * (mid + p.position) - centre) & tangent) * tangent);
            }
        }
    }
    forAll(splits, j) if (splits[j].first() >= 0)
    {
        const face& f = mesh.faces()[faces[j]];
        const label a = id[f[splits[j].first()]], b = id[f[splits[j].second()]];
        if (!used.count({min(a, b), max(a, b)}))
            splits[j] = labelPair(-1, -1);
    }
    // Taper the same displacement through the next two graph rings so that
    // crossing a short edge does not pinch the neighbouring prism columns.
    for (label row = 1; row <= 2; ++row)
    {
        std::map<label, vector> shifts;
        for (const auto& pair : graph)
        {
            if (pair.second.onChain || mag(pair.second.shift) > SMALL)
                continue;
            vector d = Zero;
            label n = 0;
            for (label j : pair.second.neighbours)
            {
                const vector v = graph.at(j).shift;
                if (mag(v) < SMALL)
                    continue;
                d += v;
                ++n;
            }
            if (n)
                shifts[pair.first] = 0.6 * d / n;
        }
        for (const auto& pair : shifts)
            graph.at(pair.first).shift = pair.second;
    }
    forAll(movable, i) if (movable[i])
    {
        const auto it = graph.find(id[i]);
        if (it == graph.end() || mag(it->second.shift) < SMALL)
            continue;
        const vector d = it->second.shift;
        targets[i] += min(scalar(1), 0.60 * length[i] / mag(d)) * d;
        anchor[i] = it->second.onChain;
    }
    Info << "Curvature chains:" << nl
         << "    paths       " << paths << nl
         << "    vertices    " << count << nl
         << "    longest     " << longest << endl;
}

// Project only active vertices to their own surface. The search radius
// prevents a missed or distant projection from pulling a point across a gap.
void project(const searchableSurfaces& geometry, const List<DynamicList<label>>& groups, const scalarField& length, const pointField& start, pointField& trial)
{
    forAll(groups, s)
    {
        const auto& ids = groups[s];
        if (ids.empty())
            continue;
        pointField samples(ids.size());
        scalarField radius(ids.size());
        forAll(ids, j)
        {
            samples[j] = trial[ids[j]];
            radius[j] = sqr(0.5 * length[ids[j]]);
        }
        List<pointIndexHit> hits;
        geometry[s].findNearest(samples, radius, hits);
        forAll(ids, j)
        {
            const label i = ids[j];
            if (!hits[j].hit() || mag(hits[j].hitPoint() - start[i]) > 0.81 * length[i])
                trial[i] = start[i];
            else
                trial[i] = hits[j].hitPoint();
        }
    }
}
// A wall polygon links the two edges crossed by the same curvature line.
struct RowCut
{
    label faceId, a, b;
    bool seed;
};

// Join crossings globally, even across processor boundaries. Rebuild the
// components after quality vetoes so isolated fragments are never committed.
bool selectRows(const fvMesh& mesh, const DynamicList<RowCut>& plan, const boolList& veto, boolList& active)
{
    globalIndex numbering(mesh.nEdges());
    labelList ids(mesh.nEdges());
    forAll(ids, i) ids[i] = numbering.toGlobal(i);
    syncTools::syncEdgeList(mesh, ids, minEqOp<label>(), labelMax);
    List<DynamicList<label>> parts(Pstream::nProcs());
    auto& local = parts[Pstream::myProcNo()];
    forAll(plan, i) if (!veto[i])
    {
        local.append(ids[plan[i].a]);
        local.append(ids[plan[i].b]);
        local.append(plan[i].seed);
    }
    Pstream::allGatherList(parts);
    std::map<label, label> parent, count;
    std::map<label, label> seeds;
    auto root = [&](label x) {
        while (parent.at(x) != x)
        {
            parent[x] = parent.at(parent.at(x));
            x = parent.at(x);
        }
        return x;
    };
    for (const auto& part : parts)
        for (label i = 0; i < part.size(); i += 3)
        {
            const label a = part[i], b = part[i + 1];
            parent.emplace(a, a);
            parent.emplace(b, b);
            parent[root(a)] = root(b);
        }
    for (const auto& part : parts)
        for (label i = 0; i < part.size(); i += 3)
        {
            const label r = root(part[i]);
            ++count[r];
            seeds[r] += part[i + 2];
        }
    // Keep connected strips only when at least half the faces need refinement.
    bool selected = false;
    forAll(plan, i) if (!veto[i])
    {
        const label r = root(ids[plan[i].a]);
        active[i] = 2 * seeds[r] >= count[r] && count[r] >= 8;
        selected |= active[i];
    }
    return returnReduceOr(selected);
}

// Insert one shared midpoint per crossed edge. Split the wall into two
// polygons and carry the new points through all incident volume faces.
// The outer cell remains a polyhedral transition into the unrefined mesh.
void splitRows(const fvMesh& mesh, const DynamicList<RowCut>& plan, const boolList& active, polyTopoChange& change)
{
    boolList cut(mesh.nEdges(), false);
    labelList idx(mesh.nFaces(), -1), mid(mesh.nEdges(), -1);
    forAll(plan, i) if (active[i])
    {
        cut[plan[i].a] = cut[plan[i].b] = true;
        idx[plan[i].faceId] = i;
    }
    syncTools::syncEdgeList(mesh, cut, orEqOp<bool>(), false);
    forAll(cut, e) if (cut[e])
    {
        const edge& pair = mesh.edges()[e];
        mid[e] = change.addPoint(pair.centre(mesh.points()), pair.start(), -1, true);
    }
    forAll(mesh.faces(), fi)
    {
        const auto& edges = mesh.faceEdges()[fi];
        bool touched = false;
        for (label e : edges)
            touched |= cut[e];
        if (!touched)
            continue;
        const face& f = mesh.faces()[fi];
        DynamicList<label> left, right;
        bool inside = false;
        forAll(f, j)
        {
            (inside ? right : left).append(f[j]);
            const label e = edges[j];
            if (!cut[e])
                continue;
            (inside ? right : left).append(mid[e]);
            if (idx[fi] >= 0 && (plan[idx[fi]].a == e || plan[idx[fi]].b == e))
            {
                inside = !inside;
                (inside ? right : left).append(mid[e]);
            }
        }
        const label own = mesh.faceOwner()[fi], nei = mesh.isInternalFace(fi) ? mesh.faceNeighbour()[fi] : -1;
        const label patch = nei < 0 ? mesh.boundaryMesh().whichPatch(fi) : -1;
        DynamicList<label> zones;
        DynamicList<bool> flips;
        change.faceZones(fi, zones, flips);
        change.modifyFace(face(left), fi, own, nei, false, patch, zones, flips);
        if (!right.empty())
            change.addFace(face(right), own, -1, -1, -1, fi, false, patch, zones, flips);
    }
}
// Reproject only inserted boundary points. Existing points keep their
// aligned positions. The trial and committed meshes use the same operation.
void projectCuts(fvMesh& mesh, const mapPolyMesh& map, const searchableSurfaces& geometry, const labelList& mapping)
{
    boolList added(mesh.nPoints(), true);
    for (label i = 0; i < map.nOldPoints(); ++i)
        added[map.reversePointMap()[i]] = false;
    pointField pos(mesh.points());
    forAll(mapping, k) if (mapping[k] >= 0)
    {
        DynamicList<label> ids;
        DynamicList<point> pts;
        for (label p : mesh.boundaryMesh()[k].meshPoints())
            if (added[p])
            {
                ids.append(p);
                pts.append(pos[p]);
            }
        List<pointIndexHit> hits;
        geometry[mapping[k]].findNearest(pointField(pts), scalarField(pts.size(), GREAT), hits);
        forAll(ids, i) if (hits[i].hit()) pos[ids[i]] = hits[i].hitPoint();
    }
    mesh.movePoints(pos);
    mesh.moving(false);
    mesh.clearOut();
}

// Refit the local curvature directions after each pass. Rebuild strips
// from eligible polygons so fully resolved rows stop receiving cuts.
void refineRows(meshRefinement& refiner, const searchableSurfaces& geometry, const labelList& mapping, scalar ratio, label passes, const dictionary& quality)
{
    fvMesh& mesh = refiner.mesh();
    const auto& surfaces = refiner.surfaces();
    labelList target(mapping.size(), 0);
    forAll(surfaces.surfaces(), si)
    {
        const auto& names = geometry.regionNames()[surfaces.surfaces()[si]];
        forAll(names, r)
        {
            const label k = mesh.boundaryMesh().findPatchID(names[r]);
            if (k >= 0 && mapping[k] >= 0)
                target[k] = surfaces.extendedCurvatureLevel()[surfaces.globalRegion(si, r)][0];
        }
    }
    for (label pass = 0; pass < passes; ++pass)
    {
        DynamicList<RowCut> plan;
        // Keep boundary intersections pinned and avoid projection across regions.
        labelList lo(mesh.nPoints(), labelMax), hi(mesh.nPoints(), -1);
        forAll(mesh.boundaryMesh(), k) if (!mesh.boundaryMesh()[k].coupled()) for (label p : mesh.boundaryMesh()[k].meshPoints())
        {
            lo[p] = min(lo[p], k);
            hi[p] = max(hi[p], k);
        }
        syncTools::syncPointList(mesh, lo, minEqOp<label>(), labelMax);
        syncTools::syncPointList(mesh, hi, maxEqOp<label>(), label(-1));
        boolList allowed(mesh.nEdges(), false);
        forAll(allowed, e)
        {
            const edge& pair = mesh.edges()[e];
            allowed[e] = lo[pair.start()] == hi[pair.start()] && lo[pair.end()] == hi[pair.end()];
        }
        vectorField normals(mesh.nPoints(), Zero);
        forAll(target, k) if (target[k] > 0)
        {
            const auto& patch = mesh.boundaryMesh()[k];
            const auto& surf = refCast<const triSurfaceMesh>(geometry[mapping[k]]);
            List<pointIndexHit> hits;
            surf.findNearest(patch.localPoints(), scalarField(patch.nPoints(), GREAT), hits);
            // Interpolate vertex normals to avoid repeatedly splitting an
            // edge just because it straddles an STL facet boundary.
            const auto& n = surf.pointNormals();
            const auto& x = surf.localPoints();
            for (label p : patch.meshPoints())
                normals[p] = Zero;
            forAll(hits, i) if (hits[i].hit())
            {
                const auto& tri = surf.localFaces()[hits[i].index()];
                // Discontinuous normals at a sharp feature are not smooth curvature.
                // Exclude the one-ring whose interpolant mixes both sides.
                const vector fn = surf.faceNormals()[hits[i].index()];
                if ((fn & n[tri[0]]) < 0.8660254 || (fn & n[tri[1]]) < 0.8660254 || (fn & n[tri[2]]) < 0.8660254)
                    continue;
                const point q = hits[i].hitPoint();
                vector val = Zero;
                for (label j = 0; j < 3; ++j)
                    val += mag((x[tri[(j + 1) % 3]] - q) ^ (x[tri[(j + 2) % 3]] - q)) * n[tri[j]];
                normals[patch.meshPoints()[i]] = normalised(val);
            }
            forAll(patch, i)
            {
                const label fi = patch.start() + i;
                const face& f = patch[i];
                scalar score = 0;
                const vector axis = slowDirection(f, mesh.points(), normals, 0, ratio, score);
                if (magSqr(axis) < 0.5)
                    continue;
                // Choose the pair whose connecting segment best follows
                // the slow direction while crossing the polygon interior.
                const auto& edges = mesh.faceEdges()[fi];
                scalar best = 0;
                label a = -1, b = -1;
                forAll(f, j) for (label l = j + 1; l < f.size(); ++l)
                {
                    const vector d = mesh.edges()[edges[j]].centre(mesh.points()) - mesh.edges()[edges[l]].centre(mesh.points());
                    const scalar align = mag(d & axis) / (mag(d) + VSMALL);
                    const scalar span = mag(d & axis);
                    const scalar value = align * align * span;
                    if (align > 0.70 && value > best && allowed[edges[j]] && allowed[edges[l]])
                    {
                        a = edges[j];
                        b = edges[l];
                        best = value;
                    }
                }
                if (a < 0)
                    continue;
                scalar turn = 0;
                for (label e : {a, b})
                {
                    const edge& pair = mesh.edges()[e];
                    turn = max(turn, Foam::acos(min(scalar(1), max(scalar(-1), normals[pair.start()] & normals[pair.end()]))));
                }
                if (turn * target[k] < 0.55)
                    continue;
                plan.append(RowCut {fi, a, b, turn * target[k] > 1});
            }
        }
        if (!returnReduce(plan.size(), sumOp<label>()))
            break;
        boolList veto(plan.size(), false);
        bool committed = false;
        for (label attempt = 0; attempt < 5; ++attempt)
        {
            boolList active(plan.size(), false);
            if (!selectRows(mesh, plan, veto, active))
                break;
            polyTopoChange candidate(mesh);
            splitRows(mesh, plan, active, candidate);
            autoPtr<fvMesh> trial;
            const IOobject io(mesh.name(), mesh.time().timeName(), mesh.time(), IOobject::NO_READ, IOobject::NO_WRITE, false);
            auto map = candidate.makeMesh(trial, io, mesh);
            projectCuts(trial(), map(), geometry, mapping);
            labelHashSet bad;
            motionSmoother::checkMesh(false, trial(), quality, bad);
            boolList stop(trial().nPoints(), false);
            for (label fi : bad)
            {
                for (label p : trial().faces()[fi])
                    stop[p] = true;
            }
            syncTools::syncPointList(trial(), stop, orEqOp<bool>(), false);
            label removed = 0;
            forAll(plan, i) if (active[i]) for (label p : mesh.faces()[plan[i].faceId]) if (stop[map().reversePointMap()[p]])
            {
                veto[i] = true;
                ++removed;
                break;
            }
            reduce(removed, sumOp<label>());
            if (removed)
                continue;
            // Reapply the checked cuts with the mesh refinement bookkeeping.
            polyTopoChange change(mesh);
            splitRows(mesh, plan, active, change);
            const label old = mesh.nFaces();
            mesh.clearOut();
            mesh.moving(false);
            auto update = change.changeMesh(mesh, false);
            mesh.updateMesh(update());
            projectCuts(mesh, update(), geometry, mapping);
            mesh.setInstance(refiner.timeName());
            refiner.updateMesh(update(), identity(mesh.nFaces()));
            Info << "Directional faces added " << returnReduce(mesh.nFaces() - old, sumOp<label>()) << endl;
            committed = true;
            break;
        }
        if (!committed)
            break;
    }
}

// Maximum vertex offset from the least-squares plane through the vertices.
scalar faceWarp(const face& f, const pointField& p)
{
    point centre = Zero;
    for (label v : f)
        centre += p[v];
    centre /= f.size();
    symmTensor covariance = Zero;
    for (label v : f)
        covariance += sqr(p[v] - centre);
    // Scale out the face size before OpenFOAM's absolute eigenvalue tolerances.
    covariance /= max(tr(covariance), scalar(VSMALL));
    const vector normal = eigenVectors(covariance).x();
    scalar warp = 0;
    for (label v : f)
        warp = max(warp, mag((p[v] - centre) & normal));
    return warp;
}

// Find the lowest-cost triangulation without moving the aligned outline.
// Positive projected areas enforce winding, including on concave polygons.
// Prefer small normal deviations, well-shaped triangles and ridge diagonals.
faceList warpTriangles(const fvMesh& mesh, const label fi, const vector& axis)
{
    const face& f = mesh.faces()[fi];
    const auto& p = mesh.points();
    const label n = f.size();
    const vector faceArea = f.areaNormal(p);
    const vector normal = normalised(faceArea);
    scalarField cost(n * n, GREAT);
    labelList split(n * n, -1);
    for (label i = 0; i < n - 1; ++i)
        cost[i * n + i + 1] = 0;
    for (label width = 2; width < n; ++width)
        for (label i = 0; i + width < n; ++i)
        {
            const label j = i + width;
            const vector d = p[f[j]] - p[f[i]];
            // An existing mesh edge cannot be inserted again as a diagonal.
            if (width < n - 1 && mesh.pointPoints()[f[i]].found(f[j]))
                continue;
            for (label k = i + 1; k < j; ++k)
            {
                const vector u = p[f[k]] - p[f[i]], area = u ^ d;
                const scalar length = mag(area);
                // Reject small projected bases and steep folds that would
                // become abrupt changes in the extruded prism columns.
                if (length < VSMALL || (normal & area) < max(0.80 * length, 0.24 * mag(faceArea)))
                    continue;
                const scalar shape = 2 * Foam::sqrt(3.0) * length / (magSqr(u) + magSqr(d) + magSqr(u - d));
                if (shape < 0.4)
                    continue;
                const scalar angle = 1 - (normal & area) / length;
                const scalar alignment = width == n - 1 ? 0 : 1 - sqr(axis & vector(normalised(d)));
                const scalar value = cost[i * n + k] + cost[k * n + j] + angle + 0.005 / shape + 0.01 * alignment;
                if (value < cost[i * n + j])
                {
                    cost[i * n + j] = value;
                    split[i * n + j] = k;
                }
            }
        }
    if (split[n - 1] < 0)
        return {};
    DynamicList<labelPair> stack;
    stack.append(labelPair(0, n - 1));
    faceList triangles(n - 2);
    label next = 0;
    while (!stack.empty())
    {
        const labelPair ij = stack.remove();
        const label i = ij.first(), j = ij.second(), k = split[i * n + j];
        triangles[next++] = face({f[i], f[k], f[j]});
        if (k > i + 1)
            stack.append(labelPair(i, k));
        if (j > k + 1)
            stack.append(labelPair(k, j));
    }
    return triangles;
}

// Replace warped wall faces before extrusion. Test the complete batch and
// remove affected owners on either side of a failed volume quality check.
void triangulateWalls(meshRefinement& refiner, const searchableSurfaces& geometry, const labelList& mapping, const dictionary& quality, scalar thickness, label maxFaces, scalar ratio)
{
    fvMesh& mesh = refiner.mesh();
    vectorField normals(mesh.nPoints(), Zero);
    labelList added(mesh.nCells(), 0);
    DynamicList<label> ids;
    DynamicList<faceList> plans;
    // Group polygons with eight or more vertices in the last row.
    labelList warped(9, Zero), split(9, Zero);
    forAll(mapping, k) if (mapping[k] >= 0 && isA<wallPolyPatch>(mesh.boundaryMesh()[k]))
    {
        const auto& patch = mesh.boundaryMesh()[k];
        const auto& surface = geometry[mapping[k]];
        List<pointIndexHit> hits;
        surface.findNearest(patch.localPoints(), scalarField(patch.nPoints(), GREAT), hits);
        vectorField local;
        surface.getNormal(hits, local);
        forAll(local, i) normals[patch.meshPoints()[i]] = local[i];
        forAll(patch, i)
        {
            const face& f = patch[i];
            if (f.size() < 4)
                continue;
            const label fi = patch.start() + i, c = mesh.faceOwner()[fi];
            if (faceWarp(f, mesh.points()) <= thickness)
                continue;
            ++warped[min(f.size(), label(8))];
            if (mesh.cells()[c].size() + added[c] + f.size() - 3 > maxFaces)
                continue;
            scalar turn = 0;
            const vector axis = slowDirection(f, mesh.points(), normals, 0, ratio, turn);
            faceList tris = warpTriangles(mesh, fi, axis);
            if (tris.empty())
                continue;
            added[c] += tris.size() - 1;
            ids.append(fi);
            plans.append(std::move(tris));
        }
    }
    // Count original polygons once, excluding all rejected trial splits.
    auto report = [&](label accepted, label extra)
    {
        Pstream::listCombineReduce(warped, plusEqOp<label>());
        if (accepted)
            Pstream::listCombineReduce(split, plusEqOp<label>());
        else
            split = 0;

        Info << "Warped wall polygons:" << nl
             << "    Vertices    Warped    Triangulated" << nl;
        forAll(warped, n)
            if (warped[n])
                Info << "    " << setw(12) << (n == 8 ? word("8+") : Foam::name(n))
                     << setw(10) << warped[n] << split[n] << nl;
        Info << "    Total       " << setw(10) << sum(warped) << accepted << nl
             << "    Triangles created: " << accepted + extra << endl;
    };
    boolList veto(mesh.nCells(), false);
    // Preserve the original patch, zones and face addressing on every child.
    auto apply = [&](polyTopoChange& change) {
        split = 0;
        forAll(ids, i)
        {
            const label fi = ids[i], c = mesh.faceOwner()[fi], patch = mesh.boundaryMesh().whichPatch(fi);
            if (veto[c])
                continue;
            ++split[min(mesh.faces()[fi].size(), label(8))];
            DynamicList<label> zones;
            DynamicList<bool> flips;
            change.faceZones(fi, zones, flips);
            change.modifyFace(plans[i][0], fi, c, -1, false, patch, zones, flips);
            for (label j = 1; j < plans[i].size(); ++j)
                change.addFace(plans[i][j], c, -1, -1, -1, fi, false, patch, zones, flips);
        }
        return returnReduce(sum(split), sumOp<label>());
    };
    for (label attempt = 0; attempt < 4; ++attempt)
    {
        polyTopoChange candidate(mesh);
        const label count = apply(candidate);
        if (!count)
        {
            report(0, 0);
            return;
        }
        autoPtr<fvMesh> trial;
        const IOobject io(mesh.name(), mesh.time().timeName(), mesh.time(), IOobject::NO_READ, IOobject::NO_WRITE, false);
        auto map = candidate.makeMesh(trial, io, mesh);
        labelHashSet bad;
        motionSmoother::checkMesh(false, trial(), quality, bad);
        label rejected = 0;
        auto reject = [&](label cell) {
            const label c = map().cellMap()[cell];
            if (added[c] && !veto[c])
            {
                veto[c] = true;
                ++rejected;
            }
        };
        for (label fi : bad)
        {
            reject(trial().faceOwner()[fi]);
            if (trial().isInternalFace(fi))
                reject(trial().faceNeighbour()[fi]);
        }
        if (returnReduce(rejected, sumOp<label>()))
            continue;
        polyTopoChange change(mesh);
        apply(change);
        const label old = mesh.nFaces();
        mesh.clearOut();
        mesh.moving(false);
        auto update = change.changeMesh(mesh, false);
        mesh.updateMesh(update());
        mesh.setInstance(refiner.timeName());
        refiner.updateMesh(update(), identity(mesh.nFaces()));
        report(count, returnReduce(mesh.nFaces() - old, sumOp<label>()));
        return;
    }
    report(0, 0);
    WarningInFunction << "Skipped warped face batch after quality retries" << endl;
}
}

void alignCurvature(meshRefinement& refiner, const searchableSurfaces& geometry, const dictionary& cfg, const dictionary& quality, scalar thickness, label maxFaces)
{
    fvMesh& mesh = refiner.mesh();
    const pointField start(mesh.points());
    const label np = mesh.nPoints();
    const scalar turn = cfg.getOrDefault<scalar>("minTurn", 5) * constant::mathematical::pi / 180;
    const scalar ratio = cfg.getOrDefault<scalar>("curvatureRatio", 3);
    const label iterations = cfg.getOrDefault<label>("iterations", 8);
    if (turn < 0 || ratio < 1 || iterations < 1)
        FatalIOErrorInFunction(cfg) << "Invalid curvature alignment controls" << exit(FatalIOError);

    // Match all STL regions, including multi-region surfaces. Pin vertices
    // shared by physical patches, even when the junction lies on an MPI seam.
    const auto& boundary = mesh.boundaryMesh();
    labelList mapping(boundary.size(), -1), lo(np, labelMax), hi(np, -1);
    forAll(geometry, s) if (isA<triSurfaceMesh>(geometry[s])) for (const word& name : geometry.regionNames()[s])
    {
        const label patch = boundary.findPatchID(name);
        if (patch >= 0)
            mapping[patch] = s;
    }
    forAll(boundary, k) if (!boundary[k].coupled()) for (label i : boundary[k].meshPoints())
    {
        lo[i] = min(lo[i], k);
        hi[i] = max(hi[i], k);
    }
    syncTools::syncPointList(mesh, lo, minEqOp<label>(), labelMax);
    syncTools::syncPointList(mesh, hi, maxEqOp<label>(), label(-1));

    vectorField normals(np, Zero);
    scalarField length(np, GREAT);
    DynamicList<label> faces;
    DynamicList<vector> axes;
    DynamicList<scalar> turns;
    forAll(mapping, k) if (mapping[k] >= 0)
    {
        const auto& patch = boundary[k];
        const auto& surface = geometry[mapping[k]];
        const auto& ids = patch.meshPoints();
        List<pointIndexHit> hits;
        surface.findNearest(patch.localPoints(), scalarField(ids.size(), GREAT), hits);
        vectorField local;
        surface.getNormal(hits, local);
        forAll(ids, i) normals[ids[i]] = local[i];
        forAll(patch, j)
        {
            const face& f = patch[j];
            forAll(f, i)
            {
                const label a = f[i], b = f[f.fcIndex(i)];
                const scalar h = mag(start[a] - start[b]);
                length[a] = min(length[a], h);
                length[b] = min(length[b], h);
            }
            scalar score = 0;
            const vector axis = slowDirection(f, start, normals, turn, ratio, score);
            if (magSqr(axis) < 0.5)
                continue;
            faces.append(patch.start() + j);
            axes.append(axis);
            turns.append(score);
        }
    }
    syncTools::syncPointList(mesh, length, minEqOp<scalar>(), GREAT);
    // Use the requested first prism thickness, not the centre distance.
    const scalar limit = cfg.getOrDefault<scalar>("maxWarpToFirstLayerRatio", 0);
    if (!std::isfinite(limit) || limit < 0)
        FatalIOErrorInFunction(cfg) << "Warp limit must be finite and non-negative" << exit(FatalIOError);
    if (limit > 0)
    {
        if (!(thickness > 0))
            FatalIOErrorInFunction(cfg) << "maxWarpToFirstLayerRatio requires prismSubdivision" << exit(FatalIOError);
        thickness *= limit;
        Info << "Warp threshold:" << nl
             << "    distance (m)             " << thickness << nl
             << "    ratio to first layer     " << limit << endl;
    }
    if (!returnReduce(faces.size(), sumOp<label>()))
    {
        if (limit > 0)
            triangulateWalls(refiner, geometry, mapping, quality, thickness, maxFaces, ratio);
        return;
    }
    // Minimise cross-ridge offsets along the best oriented edges of each face.
    // Hold the original coordinates weakly to avoid shrinking short edges.
    pointField trial(start);
    boolList movable(np, false), anchor(np, false);
    forAll(movable, i) movable[i] = lo[i] == hi[i] && hi[i] >= 0 && mapping[lo[i]] >= 0;
    const bool reconstruct = cfg.getOrDefault<bool>("reconstruct", false);
    // Keep a complete ring of cells at physical patch junctions unchanged.
    if (reconstruct)
    {
        boolList fixed(np, false);
        for (label fi : faces)
        {
            const face& f = mesh.faces()[fi];
            bool junction = false;
            for (label p : f)
                junction |= lo[p] != hi[p];
            if (junction)
                for (label p : f)
                    fixed[p] = true;
        }
        syncTools::syncPointList(mesh, fixed, orEqOp<bool>(), false);
        forAll(fixed, p) if (fixed[p]) movable[p] = false;
    }
    List<labelPair> splits(faces.size(), labelPair(-1, -1));
    chainTargets(mesh, faces, turns, length, movable, trial, anchor, axes, splits, reconstruct);
    const pointField reference(trial);
    List<DynamicList<label>> groups(geometry.size());
    for (label pass = 0; pass < iterations; ++pass)
    {
        vectorField sum(np, Zero);
        scalarField weights(np, Zero);
        forAll(faces, j)
        {
            const face& f = mesh.faces()[faces[j]];
            const vector axis = axes[j];
            const vector across = normalised(f.areaNormal(start) ^ axis);
            auto attract = [&](label a, label b) {
                const scalar cosine = mag(vector(normalised(start[b] - start[a])) & axis);
                if (cosine < 0.67)
                    return;
                const scalar w = sqr(cosine);
                const vector delta = w * ((trial[b] - trial[a]) & across) * across;
                sum[a] += delta;
                sum[b] -= delta;
                weights[a] += w;
                weights[b] += w;
            };
            forAll(f, i) attract(f[i], f[f.fcIndex(i)]);
        }
        syncTools::syncPointList(mesh, sum, plusEqOp<vector>(), vector(Zero));
        syncTools::syncPointList(mesh, weights, plusEqOp<scalar>(), scalar(0));
        forAll(weights, i) if (movable[i] && (weights[i] > 0 || mag(reference[i] - start[i]) > SMALL))
        {
            if (!pass)
                groups[mapping[lo[i]]].append(i);
            if (anchor[i] || !weights[i])
                continue;
            const vector delta = 0.94 * (trial[i] - start[i]) + 0.06 * (reference[i] - start[i]) + 0.48 * sum[i] / weights[i];
            trial[i] = start[i] + delta * min(scalar(1), 0.44 * length[i] / (mag(delta) + VSMALL));
        }
    }
    project(geometry, groups, length, start, trial);
    // Local rollback protects volume cells and retains the original snap at
    // junctions. Reject the entire move if the affected neighbourhood grows.
    labelHashSet initial;
    motionSmoother::checkMesh(false, mesh, quality, initial);
    const word instance(mesh.facesInstance());
    for (label attempt = 0; attempt < 5; ++attempt)
    {
        mesh.movePoints(trial);
        labelHashSet bad;
        motionSmoother::checkMesh(false, mesh, quality, bad);
        boolList stop(np, false);
        label errors = 0;
        for (label f : bad)
            if (!initial.found(f))
            {
                ++errors;
                for (label p : mesh.cellPoints()[mesh.faceOwner()[f]])
                    stop[p] = true;
                if (mesh.isInternalFace(f))
                    for (label p : mesh.cellPoints()[mesh.faceNeighbour()[f]])
                        stop[p] = true;
            }
        reduce(errors, sumOp<label>());
        if (!errors)
            break;
        syncTools::syncPointList(mesh, stop, orEqOp<bool>(), false);
        forAll(stop, p) if (stop[p]) trial[p] = start[p];
        if (attempt == 4)
        {
            mesh.movePoints(start);
            WarningInFunction << "Restored original snap" << endl;
        }
    }
    mesh.clearOut();
    mesh.setInstance(instance);
    mesh.moving(false);
    refiner.updateIntersections(identity(mesh.nFaces()));

    // Apply the selected change to each wall face and its volume owner.
    // The native splitter checks the resulting cells and undoes bad cuts.
    DynamicList<label> selected;
    DynamicList<labelPair> cuts, patches;
    forAll(splits, j) if (splits[j].first() >= 0)
    {
        selected.append(faces[j]);
        cuts.append(splits[j]);
        patches.append(labelPair(-1, -1));
    }
    if (returnReduce(selected.size(), sumOp<label>()))
    {
        labelList duplicate(mesh.nFaces(), -1);
        List<labelPair> baffles;
        refiner.splitFacesUndo(selected, cuts, patches, quality, duplicate, baffles);
    }
    const label passes = cfg.getOrDefault<label>("directionalPasses", 0);
    if (passes > 0)
        refineRows(refiner, geometry, mapping, ratio, passes, quality);
    if (limit > 0)
        triangulateWalls(refiner, geometry, mapping, quality, thickness, maxFaces, ratio);
}
}
