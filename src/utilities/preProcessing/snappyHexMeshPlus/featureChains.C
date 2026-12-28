/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Chains of wall edges along feature lines. See featureChains.H.

\*---------------------------------------------------------------------------*/

#include "featureChains.H"
#include "globalMeshData.H"
#include "globalIndex.H"
#include "syncTools.H"
#include "ListListOps.H"
#include "addPatchCellLayer.H"
#include "meshRefinement.H"
#include "unitConversion.H"
#include <queue>
#include <vector>

using namespace Foam;

namespace
{

// Polyline between two corners, given by their index (equal for a closed line).
struct featureLine
{
    pointField x;
    label from, to;
    scalar length = 0;
};

void clip(const featureLine& whole, const boundBox& domain, DynamicList<featureLine>& lines, DynamicList<point>& corners)
{
    /*
        Description:
            Keep the parts of a feature line inside the domain. A new corner
            marks the place where the line crosses the boundary.

        Input:
            whole: the line to cut
            domain: bounding box of the domain

        Output:
            lines: the parts inside are appended
            corners: the new corners are appended
    */

    DynamicList<point> path;
    label from = whole.from;
    auto finish = [&](label to) {
        if (path.size() > 1)
        {
            featureLine l;
            l.from = from;
            l.to = to;
            for (label i = 1; i < path.size(); ++i)
                l.length += mag(path[i] - path[i - 1]);
            l.x = path;
            lines.append(l);
        }
        path.clear();
    };
    auto crossing = [&](point in, point out) {
        for (label i = 0; i < 50; ++i)
        {
            const point middle(0.5 * (in + out));
            (domain.contains(middle) ? in : out) = middle;
        }
        corners.append(in);
        path.append(in);
        return corners.size() - 1;
    };
    forAll(whole.x, i)
    {
        const bool in = domain.contains(whole.x[i]);
        if (i && in != domain.contains(whole.x[i - 1]))
        {
            const label c = in ? crossing(whole.x[i], whole.x[i - 1]) : crossing(whole.x[i - 1], whole.x[i]);
            if (in)
                from = c;
            else
                finish(c);
        }
        if (in)
            path.append(whole.x[i]);
    }
    finish(whole.to);
}

void collectLines(const refinementFeatures& features, const boundBox& domain, DynamicList<featureLine>& lines, DynamicList<point>& corners)
{
    /*
        Description:
            Split the feature edges into lines, at points where they meet, end
            or turn sharply.

        Input:
            features: feature edges of all surfaces
            domain: bounding box of the domain

        Output:
            lines: the lines inside the domain
            corners: the end points of the lines
    */

    for (const extendedFeatureEdgeMesh& f : features)
    {
        const pointField& x = f.points();
        const edgeList& edges = f.edges();
        const labelListList& pointEdges = f.pointEdges();
        labelList corner(x.size(), -1);
        forAll(x, p)
        {
            const labelList& e = pointEdges[p];
            bool split = e.size() != 2;
            if (e.size() == 2)
            {
                const vector a = x[edges[e[0]].otherVertex(p)] - x[p];
                const vector b = x[edges[e[1]].otherVertex(p)] - x[p];
                split = (a & b) > -Foam::cos(degToRad(30.0)) * mag(a) * mag(b);
            }
            if (split && e.size())
            {
                corner[p] = corners.size();
                corners.append(x[p]);
            }
        }
        boolList used(edges.size(), false);
        // Open lines first. What remains are closed lines without corners.
        for (const bool closed : {false, true})
            forAll(x, p) if (closed || corner[p] >= 0) for (label e : pointEdges[p])
            {
                if (used[e])
                    continue;
                if (corner[p] < 0)
                {
                    corner[p] = corners.size();
                    corners.append(x[p]);
                }
                DynamicList<point> path;
                path.append(x[p]);
                featureLine l;
                l.from = corner[p];
                label q = p;
                while (e >= 0)
                {
                    used[e] = true;
                    q = edges[e].otherVertex(q);
                    path.append(x[q]);
                    e = -1;
                    if (corner[q] < 0)
                        for (label next : pointEdges[q])
                            if (!used[next])
                                e = next;
                }
                l.to = corner[q];
                l.x.transfer(path);
                clip(l, domain, lines, corners);
            }
    }
}

Tuple2<scalar, scalar> nearest(const featureLine& l, const point& p)
{
    /*
        Description:
            Find the place on a line that is nearest to a point.

        Input:
            l: the line
            p: the point

        Output:
            return: distance to the line, and arc length of the place from its start
    */

    scalar best = GREAT, at = 0, start = 0;
    for (label i = 1; i < l.x.size(); ++i)
    {
        const vector d = l.x[i] - l.x[i - 1];
        const scalar t = clamp(((p - l.x[i - 1]) & d) / (magSqr(d) + VSMALL), scalar(0), scalar(1));
        const scalar r = magSqr(p - l.x[i - 1] - t * d);
        if (r < best)
        {
            best = r;
            at = start + t * mag(d);
        }
        start += mag(d);
    }
    return {Foam::sqrt(best), at};
}

point locate(const featureLine& l, scalar s)
{
    /*
        Description:
            Find the point at an arc length of a line. A closed line continues
            past its end.

        Input:
            l: the line
            s: arc length from its start

        Output:
            return: the point
    */

    if (s > l.length)
        s = l.from == l.to ? s - l.length : l.length;
    for (label i = 1; i < l.x.size(); ++i)
    {
        const scalar d = mag(l.x[i] - l.x[i - 1]);
        if (s <= d)
            return l.x[i - 1] + s / (d + VSMALL) * (l.x[i] - l.x[i - 1]);
        s -= d;
    }
    return l.x.last();
}

featureLine part(const featureLine& l, scalar from, scalar to)
{
    /*
        Description:
            Cut a part out of an open line.

        Input:
            l: the line
            from, to: arc lengths of the two ends of the part

        Output:
            return: the part
    */

    featureLine cut(l);
    DynamicList<point> path;
    path.append(locate(l, from));
    scalar s = 0;
    for (label i = 1; i < l.x.size(); ++i)
    {
        s += mag(l.x[i] - l.x[i - 1]);
        if (s > from && s < to)
            path.append(l.x[i]);
    }
    path.append(locate(l, to));
    cut.x.transfer(path);
    cut.length = to - from;
    return cut;
}

}

Foam::List<Foam::labelList> Foam::facesBeyond(const fvMesh& mesh, const labelList& patches)
{
    /*
        Description:
            Find the wall face across each edge of each wall face.

        Input:
            mesh: the mesh
            patches: the wall patches

        Output:
            return: global face label per edge, or -1; the faces are in the order of
                the patches
    */

    const auto ppPtr = meshRefinement::makePatch(mesh, patches);
    const auto& pp = ppPtr();
    const globalIndex globalFaces(mesh.nFaces());
    const labelListList edgeFaces(addPatchCellLayer::globalEdgeFaces(mesh, globalFaces, pp));
    List<labelList> beyond(pp.size());
    forAll(pp, i)
    {
        beyond[i].setSize(pp[i].size(), -1);
        forAll(pp[i], k) for (label g : edgeFaces[pp.faceEdges()[i][k]]) if (g != globalFaces.toGlobal(pp.addressing()[i]))
            beyond[i][k] = g;
    }
    return beyond;
}

bool Foam::separable(const labelList& beyond, label a, label b)
{
    /*
        Description:
            Check if a polygon may be cut in two. Each piece needs two
            neighbours besides the other piece to be the base of a prism.

        Input:
            beyond: face across each edge of the polygon, from facesBeyond
            a, b: indices of the two points to cut between

        Output:
            return: true if the cut is possible
    */

    auto varied = [&](label from, label to) {
        for (label i = from; i != to; i = beyond.fcIndex(i))
            if (beyond[i] != beyond[from])
                return true;
        return false;
    };
    return varied(a, b) && varied(b, a);
}

Foam::point Foam::nearestOnLine(const pointField& line, const point& p, vector& tangent)
{
    /*
        Description:
            Find the place on a line that is nearest to a point.

        Input:
            line: vertices of the line
            p: the point

        Output:
            tangent: direction of the line at this place
            return: the place
    */

    scalar best = GREAT;
    point place(p);
    for (label i = 1; i < line.size(); ++i)
    {
        const vector d = line[i] - line[i - 1];
        const point q = line[i - 1] + clamp(((p - line[i - 1]) & d) / (magSqr(d) + VSMALL), scalar(0), scalar(1)) * d;
        if (magSqr(p - q) < best)
        {
            best = magSqr(p - q);
            place = q;
            tangent = normalised(d);
        }
    }
    return place;
}

Foam::scalar Foam::smallerPiece(const face& f, label a, label b, const pointField& x)
{
    /*
        Description:
            Compute the relative area of the smaller piece of a polygon cut in
            two. It is zero behind a hanging point.

        Input:
            f: the polygon
            a, b: indices of the two points to cut between, a < b
            x: mesh points

        Output:
            return: area of the smaller piece / area of the polygon
    */

    face one(b - a + 1), two(f.size() - (b - a) + 1);
    forAll(one, i) one[i] = f[a + i];
    forAll(two, i) two[i] = f[(b + i) % f.size()];
    return min(one.mag(x), two.mag(x)) / (f.mag(x) + VSMALL);
}

Foam::featureChains Foam::findFeatureChains(const fvMesh& mesh, const labelList& patches, const refinementFeatures& features, const scalarField& size, const labelList& planes, const pointField& octree, const std::function<boolList(const pointField&, const vectorField&)>& folds, pointField& x)
{
    /*
        Description:
            Follow every feature line by a connected chain of wall edges and
            polygon diagonals.

        Input:
            mesh: the mesh
            patches: the wall patches
            features: feature edges of all surfaces
            size: wall cell size at each point
            planes: number of boundary planes at each point
            octree: mesh points before snapping
            folds: function that tells if the surface folds at places of a line with
                given directions
            x: snapped points

        Output:
            x: the points that represent a line are moved onto it
            return: the points on the lines, the line of each, the corners and the
                polygon cuts needed
    */

    // Wall points within a cell of a line, and the edges and diagonals between.
    boolList isWall(mesh.nPoints(), false);
    for (label k : patches)
        for (const face& f : mesh.boundaryMesh()[k])
            for (label p : f)
                isWall[p] = true;
    labelList wall(findIndices(isWall, true)), which;
    List<pointIndexHit> hits;
    vectorField tangents;
    features.findNearestEdge(pointField(x, wall), sqr(scalarField(size, wall)), which, hits, tangents);
    boolList close(mesh.nPoints(), false);
    pointField place(x);
    forAll(wall, i) if (hits[i].hit())
    {
        close[wall[i]] = true;
        place[wall[i]] = hits[i].point();
    }
    syncTools::syncPointList(mesh, close, orEqOp<bool>(), false);

    labelList global, unique;
    mesh.globalData().mergePoints(global, unique);
    DynamicList<label> ids, flat;
    DynamicList<point> places;
    DynamicList<scalar> sizes;
    for (label p : unique)
        if (close[p])
        {
            ids.append(global[p]);
            places.append(x[p]);
            sizes.append(size[p]);
            flat.append(planes[p]);
        }
    // A diagonal must leave two good pieces, both in the undeformed mesh and
    // with its ends on the line. A third corner beside the line would leave a
    // piece without area, so the line must then go through that corner.
    pointField moved(x);
    auto leavesArea = [&](const face& f, label a, label b) {
        moved[f[a]] = place[f[a]];
        moved[f[b]] = place[f[b]];
        const scalar share = smallerPiece(f, a, b, moved);
        moved[f[a]] = x[f[a]];
        moved[f[b]] = x[f[b]];
        return share >= 0.1 && smallerPiece(f, a, b, octree) >= 0.2;
    };
    DynamicList<edge> sides, diagonals;
    const List<labelList> beyond(facesBeyond(mesh, patches));
    label at = 0;
    for (label k : patches)
        for (const face& f : mesh.boundaryMesh()[k])
        {
            const labelList& across = beyond[at++];
            for (label a = 0; a < f.size(); ++a)
                for (label b = a + 1; b < f.size(); ++b)
                    if (close[f[a]] && close[f[b]])
                    {
                        const edge e(global[f[a]], global[f[b]]);
                        if (b == a + 1 || b - a == f.size() - 1)
                            sides.append(e);
                        else if (separable(across, a, b) && leavesArea(f, a, b))
                            diagonals.append(e);
                    }
        }

    auto collect = [](auto& list) {
        typedef typename std::remove_reference<decltype(list)>::type::value_type T;
        List<List<T>> all(Pstream::nProcs());
        all[Pstream::myProcNo()] = list;
        Pstream::gatherList(all);
        return ListListOps::combine<List<T>>(all, accessOp<List<T>>());
    };
    const labelList allIds(collect(ids)), allFlat(collect(flat));
    const pointField allPlaces(collect(places));
    const scalarField allSizes(collect(sizes));
    const List<edge> allSides(collect(sides)), allDiagonals(collect(diagonals));

    // Results in global point numbers.
    labelList chain, pins, chainLine;
    List<pointField> followed;
    pointField targets;
    List<edge> cuts;
    // Snapping may have moved points through a boundary plane.
    const boundBox outer(octree);
    boundBox domain(outer);
    domain.grow(1e-6 * domain.mag());
    DynamicList<featureLine> lines;
    DynamicList<point> corners;
    collectLines(features, domain, lines, corners);
    // Feature extraction can return triangle edges inside a flat face. Keep
    // the lines where the surface folds.
    label kept = 0;
    forAll(lines, l)
    {
        const label n = 40;
        pointField middle(n);
        vectorField along(n);
        forAll(middle, i)
        {
            middle[i] = locate(lines[l], (i + 0.5) / n * lines[l].length);
            along[i] = normalised(locate(lines[l], (i + 1.0) / n * lines[l].length) - locate(lines[l], scalar(i) / n * lines[l].length));
        }
        label folded = 0;
        for (bool fold : folds(middle, along))
            folded += fold;
        if (2 * folded >= n)
            lines[kept++] = lines[l];
    }
    lines.resize(kept);
    if (Pstream::master())
    {
        const label n = allIds.size();
        Map<label> local(2 * n);
        forAll(allIds, i) local.insert(allIds[i], i);
        struct link
        {
            label to;
            scalar factor;
        };
        std::vector<std::vector<link>> links(n);
        edgeHashSet isSide;
        for (const edge& e : allSides)
            if (isSide.insert(e))
            {
                links[local[e[0]]].push_back({local[e[1]], 1});
                links[local[e[1]]].push_back({local[e[0]], 1});
            }
        // Following a diagonal splits a polygon, so edges are preferred.
        edgeHashSet isDiagonal;
        for (const edge& e : allDiagonals)
            if (!isSide.found(e) && isDiagonal.insert(e))
            {
                links[local[e[0]]].push_back({local[e[1]], 1.3});
                links[local[e[1]]].push_back({local[e[0]], 1.3});
            }

        // A place on the domain boundary needs a point of that boundary, and
        // other places need a point that is free to leave it.
        boundBox inside(outer);
        inside.grow(-1e-7 * inside.mag());
        auto suits = [&](label i, const point& p) {
            return (allFlat[i] > 0) != inside.contains(p);
        };
        auto closest = [&](const point& p, const std::function<bool(label)>& accept) {
            label best = -1;
            scalar r = GREAT;
            for (label i = 0; i < n; ++i)
            {
                const scalar d = magSqr(allPlaces[i] - p);
                if (d < r && accept(i))
                {
                    r = d;
                    best = i;
                }
            }
            return best;
        };
        auto cell = [&](const point& p) {
            const label i = closest(p, [](label) {
                return true;
            });
            return i >= 0 && mag(allPlaces[i] - p) < 2 * allSizes[i] ? allSizes[i] : scalar(0);
        };

        DynamicList<scalar> cellAt(corners.size(), Zero);
        forAll(corners, c) cellAt[c] = cell(corners[c]);
        // Lines of a surface can meet without a common vertex. Split a line
        // where another one ends on it, or two chains would run side by side.
        forAll(corners, c) for (label l = 0; l < lines.size(); ++l)
        {
            const featureLine whole(lines[l]);
            const auto place = nearest(whole, corners[c]);
            const scalar s = place.second();
            if (c == whole.from || c == whole.to || place.first() >= 0.1 * cellAt[c] || s < cellAt[c] || s > whole.length - cellAt[c])
                continue;
            lines[l] = part(whole, 0, s);
            lines[l].to = c;
            lines.append(part(whole, s, whole.length));
            lines.last().from = c;
        }
        labelList byLength(identity(lines.size()));
        std::stable_sort(byLength.begin(), byLength.end(), [&](label a, label b) {
            return lines[a].length > lines[b].length;
        });

        // Merge corners that are closer than a cell can resolve.
        DynamicList<label> same(identity(corners.size()));
        auto root = [&](label c) {
            while (same[c] != c)
                c = same[c];
            return c;
        };
        forAll(corners, a) for (label b = 0; b < a; ++b) if (mag(corners[a] - corners[b]) < 0.1 * cellAt[a])
            same[root(a)] = root(b);
        for (label i = lines.size() - 1; i >= 0; --i)
        {
            // A row of short lines keeps corners that are a cell apart.
            const label a = root(lines[byLength[i]].from), b = root(lines[byLength[i]].to);
            if (max(lines[byLength[i]].length, mag(corners[a] - corners[b])) < max(cellAt[a], cellAt[b]))
                same[b] = a;
        }
        DynamicList<bool> tiny(lines.size(), false);
        forAll(lines, l) tiny[l] = root(lines[l].from) == root(lines[l].to) && lines[l].length < 4 * cellAt[root(lines[l].from)];

        // Give each corner its own point before the lines take the rest.
        labelList owner(n, -1);
        DynamicList<label> claim(corners.size(), -1);
        for (label l : byLength)
            for (label c : {lines[l].from, lines[l].to})
                if (!tiny[l] && claim[root(c)] < 0 && cellAt[c] > 0)
                {
                    const label i = closest(corners[c], [&](label k) {
                        return owner[k] < 0 && suits(k, corners[c]);
                    });
                    if (i < 0 || mag(allPlaces[i] - corners[c]) > 1.5 * allSizes[i])
                        continue;
                    claim[root(c)] = i;
                    owner[i] = labelMax;
                    pins.append(allIds[i]);
                    corners[root(c)] = corners[c];
                }

        DynamicList<label> chainPoints;
        DynamicList<point> chainTargets;
        DynamicList<label> chainLines;
        DynamicList<edge> cutEdges;
        DynamicList<label> done;
        scalar captured = 0, missed = 0, small = 0;
        auto hiddenAt = [&](const point& p) {
            scalar gap = GREAT;
            for (label other : done)
                gap = min(gap, nearest(lines[other], p).first());
            return gap < 0.5 * cell(p);
        };
        // Lines that fail are tried again at the end, first whole, then in
        // halves. One bad place then costs a few cells and not the whole line.
        DynamicList<label> order(byLength);
        DynamicList<label> tries(lines.size(), Zero);
        auto halve = [&](label l) {
            const featureLine whole(lines[l]);
            const label c = corners.size();
            const point middle(locate(whole, 0.5 * whole.length));
            corners.append(middle);
            cellAt.append(cell(middle));
            same.append(c);
            // Both halves use the same wall point in the middle.
            const label i = closest(middle, [&](label k) {
                return owner[k] < 0 && suits(k, middle);
            });
            claim.append(i >= 0 && mag(allPlaces[i] - middle) < 1.5 * allSizes[i] ? i : -1);
            if (claim[c] >= 0)
                owner[i] = labelMax;
            for (const bool second : {false, true})
            {
                featureLine half(part(whole, second ? 0.5 * whole.length : 0, second ? whole.length : 0.5 * whole.length));
                (second ? half.from : half.to) = c;
                order.append(lines.size());
                lines.append(half);
                tries.append(1);
                tiny.append(false);
            }
        };
        for (label turn = 0; turn < order.size(); ++turn)
        {
            const label l = order[turn];
            featureLine path(lines[l]);
            label a = claim[root(path.from)], b = claim[root(path.to)];
            // The line may run too close to another one near its ends, as where
            // two lines meet at a small angle. Follow the rest, and let it
            // branch off the other line.
            // The steps follow the cells, or a long line would lose many cells.
            auto stepAt = [&](const point& p) {
                const scalar c = 0.2 * cell(p);
                return c > 0 ? min(c, path.length / 400) : path.length / 400;
            };
            const scalar stepFrom = stepAt(path.x.first()), stepTo = stepAt(path.x.last());
            scalar from = 0, to = path.length;
            while (from < to && hiddenAt(locate(path, from)))
                from += stepFrom;
            while (from < to && hiddenAt(locate(path, to)))
                to -= stepTo;
            if (from >= to)
            {
                small += path.length;
                continue;
            }
            auto branch = [&](scalar s) {
                const point p(locate(path, s));
                return closest(p, [&](label k) {
                    return suits(k, p);
                });
            };
            if (from > 1.5 * cell(path.x.first()) || a < 0)
                a = branch(from);
            else
                from = 0;
            if (path.length - to > 1.5 * cell(path.x.last()) || b < 0)
                b = branch(to);
            else
                to = path.length;
            small += path.length - (to - from);
            path = part(path, from, to);
            scalarField away(n, GREAT), along(n, Zero);
            const boundBox box(path.x, false); // on this rank only
            label count = 0;
            for (label i = 0; i < n; ++i)
            {
                boundBox around(box);
                around.grow(allSizes[i]);
                if (!around.contains(allPlaces[i]))
                    continue;
                const auto place = nearest(path, allPlaces[i]);
                if (place.first() < allSizes[i])
                {
                    ++count;
                    along[i] = place.second();
                    if (suits(i, locate(path, along[i])))
                        away[i] = place.first();
                }
            }
            if (!count)
                continue; // no wall here
            // A line beside those already followed cannot be resolved either.
            bool hidden = !tiny[l];
            for (label j = 0; j <= 20 && hidden; ++j)
                hidden = hiddenAt(locate(path, j * path.length / 20));
            if (tiny[l] || hidden)
            {
                small += path.length;
                continue;
            }
            // Shortest path that stays close to the line and advances with it.
            // Otherwise it would jump between the two sides of a thin edge.
            const bool closed = a == b;
            if (a >= 0)
                along[a] = 0;
            if (b >= 0 && !closed)
                along[b] = path.length;
            DynamicList<label> route;
            auto connect = [&](const label a, const label b) {
                scalarField cost(n, GREAT);
                labelList back(n, -1);
                typedef std::pair<scalar, label> item;
                std::priority_queue<item, std::vector<item>, std::greater<item>> queue;
                cost[a] = 0;
                queue.push({0, a});
                while (!queue.empty())
                {
                    const item top = queue.top();
                    queue.pop();
                    const label i = top.second;
                    if (i == b)
                        break;
                    if (top.first > cost[i])
                        continue;
                    for (const link& e : links[i])
                    {
                        if (e.to != b && (away[e.to] == GREAT || owner[e.to] >= 0))
                            continue;
                        const scalar step = mag(allPlaces[i] - allPlaces[e.to]);
                        const scalar ahead = mag(along[i] - along[e.to]);
                        if ((closed ? min(ahead, path.length - ahead) : ahead) > 2 * (step + allSizes[i]))
                            continue;
                        const scalar gap = min(away[i], allSizes[i]) + min(away[e.to], allSizes[e.to]);
                        const scalar c = cost[i] + e.factor * step + 4 * gap + 0.1 * allSizes[i];
                        if (c < cost[e.to])
                        {
                            cost[e.to] = c;
                            back[e.to] = i;
                            queue.push({c, e.to});
                        }
                    }
                }
                if (back[b] < 0)
                    return false;
                DynamicList<label> steps;
                for (label i = b; i != a; i = back[i])
                    steps.append(i);
                for (label i = steps.size() - 1; i >= 0; --i)
                {
                    route.append(steps[i]);
                    if (owner[steps[i]] < 0)
                        owner[steps[i]] = l;
                }
                return true;
            };
            bool ok = a >= 0 && b >= 0;
            route.append(a);
            if (!closed)
                ok = ok && connect(a, b);
            else
            {
                // A closed line also passes through two more points.
                label stops[4] = {a, -1, -1, a};
                for (label j = 1; j < 3 && ok; ++j)
                {
                    scalar best = GREAT;
                    for (label k = 0; k < n; ++k)
                    {
                        const scalar c = away[k] + 0.1 * mag(along[k] - j * path.length / 3);
                        if (owner[k] < 0 && away[k] < GREAT && c < best)
                        {
                            best = c;
                            stops[j] = k;
                        }
                    }
                    ok = stops[j] >= 0;
                    if (ok)
                        owner[stops[j]] = l;
                }
                for (label j = 0; j < 3 && ok; ++j)
                    ok = connect(stops[j], stops[j + 1]);
            }
            if (!ok)
            {
                // Return the points to other lines.
                forAll(owner, i) if (owner[i] == l) owner[i] = -1;
                const scalar skipped = lines[l].length - path.length;
                if (!tries[l]++ && !closed)
                {
                    small -= skipped;
                    order.append(l);
                    continue;
                }
                const scalar width = max(cell(locate(path, 0.5 * path.length)), max(cell(path.x.first()), cell(path.x.last())));
                if (width > 0 && path.length > 8 * width)
                {
                    small -= skipped;
                    halve(l);
                    continue;
                }
                missed += path.length;
                continue;
            }
            captured += path.length;
            done.append(l);
            // Keep the points in order along the line, with room between.
            const label last = route.size() - 1;
            scalarField s(last + 1);
            forAll(route, i)
            {
                s[i] = along[route[i]];
                // Points beside the start of a closed line may be on either end.
                if (closed && mag(s[i] - scalar(i) / last * path.length) > 0.6 * path.length)
                    s[i] = 2 * i < last ? 0 : path.length;
            }
            s[0] = 0;
            s[last] = path.length;
            scalarField ahead(s);
            for (label i = 1; i <= last; ++i)
                ahead[i] = max(ahead[i], ahead[i - 1]);
            for (label i = last - 1; i >= 0; --i)
                s[i] = min(s[i], s[i + 1]);
            s = 0.5 * (s + ahead);
            for (label pass = 0; pass < 200; ++pass)
                for (label i = 1; i < last; ++i)
                {
                    const scalar room = 0.3 * min(allSizes[route[i]], path.length / last);
                    if (s[i] < s[i - 1] + room || s[i] > s[i + 1] - room)
                        s[i] = 0.5 * (s[i - 1] + s[i + 1]);
                }
            for (label i = 0; i <= last; ++i)
            {
                // A point of another line keeps its place.
                const label p = route[i], c = root(i ? path.to : path.from);
                if ((i > 0 && i < last) || owner[p] < 0 || owner[p] == l || p == claim[c])
                {
                    chainPoints.append(allIds[p]);
                    chainLines.append(done.size() - 1);
                    chainTargets.append((i == 0 || i == last) && p == claim[c] ? corners[c] : locate(path, s[i]));
                    owner[p] = max(owner[p], l);
                }
                const edge e(allIds[route[i]], allIds[route[max(i - 1, label(0))]]);
                if (i && isDiagonal.found(e))
                    cutEdges.append(e);
            }
        }
        Info << "Feature lines: length " << captured << " followed by wall edges, " << missed << " missed, " << small << " too small for the cells" << endl;
        chain.transfer(chainPoints);
        targets.transfer(chainTargets);
        cuts.transfer(cutEdges);
        chainLine.transfer(chainLines);
        followed.setSize(done.size());
        forAll(done, i) followed[i] = lines[done[i]].x;
    }
    Pstream::broadcasts(UPstream::worldComm, chain, pins, targets, cuts, chainLine, followed);

    // Back to local points.
    featureChains result;
    result.onLine.setSize(mesh.nPoints(), false);
    result.pinned.setSize(mesh.nPoints(), false);
    result.line.setSize(mesh.nPoints(), -1);
    result.lines.transfer(followed);
    Map<label> local;
    forAll(global, p) if (close[p]) local.insert(global[p], p);
    forAll(chain, i) if (local.found(chain[i]))
    {
        const label p = local[chain[i]];
        result.onLine[p] = true;
        result.line[p] = chainLine[i];
        x[p] = targets[i];
    }
    for (label g : pins)
        if (local.found(g))
            result.pinned[local[g]] = result.onLine[local[g]];
    for (const edge& e : cuts)
        if (local.found(e[0]) && local.found(e[1]))
            result.cuts.insert(edge(local[e[0]], local[e[1]]));
    return result;
}
