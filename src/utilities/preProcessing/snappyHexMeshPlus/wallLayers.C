/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Prism layers on every wall face. See wallLayers.H for the method.

\*---------------------------------------------------------------------------*/

#include "floatTensor.H"
#include <malloc.h>
#include "wallLayers.H"
#include "clockTime.H"
#include "featureChains.H"
#include "prismSubdivision.H"
#include "prismQuality.H"
#include "addPatchCellLayer.H"
#include "snappyLayerDriver.H"
#include "polyTopoChange.H"
#include "localPointRegion.H"
#include "mergePoints.H"
#include "removeCells.H"
#include "mapPolyMesh.H"
#include "syncTools.H"
#include "regionSplit.H"
#include "indexedOctree.H"
#include "treeDataPoint.H"
#include "triSurfaceMesh.H"
#include "unitConversion.H"
#include <algorithm>
#include <deque>

using namespace Foam;

namespace
{

// Directions in which a point may move.
enum motion : char
{
    FIXED,
    LINE, // along axis
    PLANE, // normal to axis
    FREE
};

// Hide what OpenFOAM prints about every mesh change while this exists.
struct silence
{
    const int level = messageStream::level;
    silence()
    {
        /*
            Description:
                Switch off the output of OpenFOAM.
        */

        messageStream::level = 0;
    }
    ~silence()
    {
        /*
            Description:
                Restore the output of OpenFOAM.
        */

        messageStream::level = level;
    }
};

inline vector allowed(const vector& v, char kind, const vector& axis)
{
    /*
        Description:
            Remove the part of a vector that a point may not follow.

        Input:
            v: the vector, such as a displacement
            kind: FIXED, LINE, PLANE or FREE
            axis: direction of the line, or normal of the plane

        Output:
            return: the allowed part
    */

    if (kind == FREE)
        return v;
    if (kind == PLANE)
        return v - (v & axis) * axis;
    return kind == LINE ? (v & axis) * axis : vector(Zero);
}

// The aircraft surface: which STL belongs to which patch, and the constraint
// that keeps each wall point on its surface or feature line.
class wallSurface
{
    const fvMesh& mesh_;
    const searchableSurfaces& geometry_;
    const refinementFeatures& features_;

public:
    labelList patches; // wall patches with an STL
    labelList stl; // geometry index per mesh patch, or -1
    labelList surfaces; // geometry indices in use; one STL can have several patches
    labelList curved; // patches on other snapped surfaces, such as a round far field
    labelList curvedSurfaces; // geometry indices of these
    labelList owner; // patch that holds each wall point, or -1
    boolList curve; // wall point that follows a feature line
    boolList pinned; // wall point at a corner of a feature line
    labelList line; // feature line of each wall point, or -1
    List<pointField> lines; // vertices of the feature lines
    boolList bridge; // wall point that closes a slot, with no surface below it
    scalarField size; // local wall cell size at wall points
    vectorField plane; // normal of other boundaries through a point
    labelList planes; // number of different boundary planes through a point

    wallSurface(const fvMesh& mesh, const searchableSurfaces& geometry, const refinementFeatures& features)
        : mesh_(mesh), geometry_(geometry), features_(features), stl(mesh.boundaryMesh().size(), -1)
    {
        /*
            Description:
                Find the STL surface of each wall patch, and the patches on other
                surfaces, such as a round far field.

            Input:
                mesh: the mesh
                geometry: all surfaces
                features: feature edges of the surfaces
        */

        forAll(geometry, s) for (const word& name : geometry.regionNames()[s])
        {
            const label k = mesh.boundaryMesh().findPatchID(name);
            if (k >= 0 && !isA<triSurfaceMesh>(geometry[s]))
            {
                curved.append(k);
                curvedSurfaces.appendUniq(s);
            }
            else if (k >= 0)
            {
                stl[k] = s;
                patches.append(k);
                surfaces.appendUniq(s);
            }
        }
    }

    void classify(const pointField& octree)
    {
        /*
            Description:
                Collect the wall patch, the cell size and the boundary planes of
                each point. The size uses the octree points, so that snapping does
                not change it.

            Input:
                octree: mesh points before snapping

            Output:
                members: size, plane, planes and owner
        */

        const label np = mesh_.nPoints();
        // Extrusion can append processor patches.
        stl.setSize(mesh_.boundaryMesh().size(), -1);
        size.setSize(np);
        size = GREAT;
        plane.setSize(np);
        plane = Zero;
        planes.setSize(np);
        planes = 0;
        const auto& pbm = mesh_.boundaryMesh();
        forAll(pbm, k)
        {
            if (stl[k] >= 0)
                for (const face& f : pbm[k])
                    forAll(f, i)
                    {
                        const scalar h = mag(octree[f[i]] - octree[f.nextLabel(i)]);
                        size[f[i]] = min(size[f[i]], h);
                        size[f.nextLabel(i)] = min(size[f.nextLabel(i)], h);
                    }
        }
        syncTools::syncPointList(mesh_, size, minEqOp<scalar>(), GREAT);
        // Points on symmetry or far field boundaries stay in that plane. Two
        // differing planes hold the point on the line between them.
        for (label k = 0; k < pbm.nNonProcessor(); ++k)
            if (stl[k] < 0 && !curved.found(k))
            {
                vectorField normal(np, Zero);
                for (const face& f : pbm[k])
                    for (label p : f)
                        normal[p] += f.areaNormal(octree);
                syncTools::syncPointList(mesh_, normal, plusEqOp<vector>(), vector(Zero));
                forAll(normal, p) if (normal[p] != vector::zero)
                {
                    normal[p].normalise();
                    if (planes[p] == 0)
                        plane[p] = normal[p];
                    else if (mag(plane[p] & normal[p]) < 0.99)
                        planes[p] = 1;
                    ++planes[p];
                }
            }
        // Points on a curved far field do not move at all.
        for (label k : curved)
            for (const face& f : pbm[k])
                for (label p : f)
                    planes[p] = 2;
        syncTools::syncPointList(mesh_, planes, maxEqOp<label>(), label(0));

        owner.setSize(np);
        owner = -1;
        // A point between components belongs to the one with most of the wall
        // around it. On another one it would only have an edge to rest on.
        scalarField most(np, Zero);
        for (label k : patches)
        {
            scalarField area(np, Zero);
            for (const face& f : pbm[k])
                for (label p : f)
                    area[p] += f.mag(octree);
            syncTools::syncPointList(mesh_, area, plusEqOp<scalar>(), scalar(0));
            forAll(area, p) if (area[p] > 1.001 * most[p])
            {
                most[p] = area[p];
                owner[p] = k;
            }
        }
        // Ranks must agree.
        syncTools::syncPointList(mesh_, owner, maxEqOp<label>(), label(-1));
    }

    edgeHashSet chooseLines(const pointField& octree, pointField& x)
    {
        /*
            Description:
                Choose the points that follow the feature lines, and move the others
                off the lines.

            Input:
                octree: mesh points before snapping
                x: snapped points

            Output:
                x: the moved points
                return: polygon cuts needed to follow the lines
        */

        featureChains chains(findFeatureChains(
            mesh_, patches, features_, size, planes, octree, [this](const pointField& p, const vectorField& along) {
                return folds(p, along, fluidSide(p));
            },
            x));
        curve.transfer(chains.onLine);
        pinned.transfer(chains.pinned);
        line.transfer(chains.line);
        lines.transfer(chains.lines);
        leaveLines(x);
        return chains.cuts;
    }

    label leaveLines(pointField& x) const
    {
        /*
            Description:
                Move points that lie on a feature line without following it towards
                their neighbours.

            Input:
                x: mesh points

            Output:
                x: the moved points
                return: number of such points
        */

        DynamicList<label> ids;
        forAll(owner, p) if (owner[p] >= 0 && !curve[p]) ids.append(p);
        labelList which;
        List<pointIndexHit> hits;
        vectorField tangents;
        features_.findNearestEdge(pointField(x, ids), sqr(0.1 * scalarField(size, ids)), which, hits, tangents);
        boolList release(mesh_.nPoints(), false);
        // Lines on a flat surface do not matter. Check only the points on a
        // line, since the check searches all surfaces several times.
        DynamicList<label> onLine;
        DynamicList<point> places;
        forAll(ids, i) if (hits[i].hit())
        {
            onLine.append(i);
            places.append(hits[i].point());
        }
        const vectorField out(intoFluid(mesh_.points()));
        const boolList fold(folds(pointField(places), vectorField(tangents, onLine), vectorField(out, labelList(ids, onLine))));
        label found = 0;
        forAll(onLine, i) if (fold[i])
        {
            release[ids[onLine[i]]] = true;
            ++found;
        }
        syncTools::syncPointList(mesh_, release, orEqOp<bool>(), false);
        vectorField sum(mesh_.nPoints(), Zero);
        scalarField weight(mesh_.nPoints(), Zero);
        for (label k : patches)
            for (const face& f : mesh_.boundaryMesh()[k])
                for (label p : f)
                    if (release[p])
                        for (label q : f)
                            if (!release[q] && !curve[q])
                            {
                                sum[p] += x[q] - x[p];
                                weight[p] += 1;
                            }
        syncTools::syncPointList(mesh_, sum, plusEqOp<vector>(), vector(Zero));
        syncTools::syncPointList(mesh_, weight, plusEqOp<scalar>(), scalar(0));
        forAll(weight, p) if (weight[p] > 0)
        {
            const vector d(0.3 / weight[p] * sum[p]);
            x[p] += planes[p] ? d - (d & plane[p]) * plane[p] : d;
        }
        return returnReduce(found, sumOp<label>());
    }

    void findBridges(const pointField& position)
    {
        /*
            Description:
                Find the points that close a slot thinner than a cell. The wall
                spans such a slot, with the surface far below it, so these points
                must follow their neighbours and not the surface. Call it again
                after moving points, since they can slide to the edge of a slot. All
                points must rest on the surface for the check, or the bridge would
                spread.

            Input:
                position: mesh points

            Output:
                bridge: member, true for these points
        */

        bridge.setSize(mesh_.nPoints(), false);
        pointField x(position);
        const labelList bridges(findIndices(bridge, true));
        scalarField best(bridges.size(), GREAT);
        for (label s : surfaces)
        {
            List<pointIndexHit> hits;
            geometry_[s].findNearest(pointField(position, bridges), sqr(best), hits);
            forAll(bridges, i) if (hits[i].hit() && mag(hits[i].point() - position[bridges[i]]) < best[i])
            {
                x[bridges[i]] = hits[i].point();
                best[i] = mag(x[bridges[i]] - position[bridges[i]]);
            }
        }
        scalarField spanning(mesh_.nPoints(), Zero), all(mesh_.nPoints(), Zero);
        for (label k : patches)
        {
            const auto& patch = mesh_.boundaryMesh()[k];
            pointField centres(patch.size());
            scalarField cell(patch.size(), GREAT);
            forAll(patch, j)
            {
                for (label p : patch[j])
                    cell[j] = min(cell[j], size[p]);
                centres[j] = patch[j].centre(x);
            }
            const scalarField d(distance(centres));
            // Few faces are far from the surface. Look below only those.
            DynamicList<label> away;
            DynamicList<point> below;
            forAll(patch, j)
            {
                const scalar area = patch[j].mag(x);
                for (label p : patch[j])
                    all[p] += area;
                if (d[j] > 0.1 * cell[j])
                {
                    away.append(j);
                    below.append(centres[j] + 0.01 * cell[j] * normalised(patch[j].areaNormal(x)));
                }
            }
            const scalarField dBelow(distance(pointField(below)));
            forAll(away, i) if (dBelow[i] < d[away[i]]) for (label p : patch[away[i]])
                spanning[p] += patch[away[i]].mag(x);
        }
        syncTools::syncPointList(mesh_, all, plusEqOp<scalar>(), scalar(0));
        syncTools::syncPointList(mesh_, spanning, plusEqOp<scalar>(), scalar(0));
        forAll(owner, p) if (owner[p] >= 0 && !curve[p] && !bridge[p] && spanning[p] > 2.0 / 3.0 * all[p])
            bridge[p] = true;
        syncTools::syncPointList(mesh_, bridge, orEqOp<bool>(), false);
    }

    void smoothBridges(pointField& x, List<char>& kind) const
    {
        /*
            Description:
                Move the points that close a slot to the mean place of the other
                points of their wall polygons.

            Input:
                x: mesh points

            Output:
                x: the moved points
                kind: FIXED for these points, so that nothing else moves them
        */

        for (label pass = 0; pass < 10; ++pass)
        {
            vectorField sum(mesh_.nPoints(), Zero);
            scalarField weight(mesh_.nPoints(), Zero);
            for (label k : patches)
                for (const face& f : mesh_.boundaryMesh()[k])
                    for (label p : f)
                        if (bridge[p])
                            for (label q : f)
                            {
                                sum[p] += x[q] - x[p];
                                weight[p] += q != p;
                            }
            syncTools::syncPointList(mesh_, sum, plusEqOp<vector>(), vector(Zero));
            syncTools::syncPointList(mesh_, weight, plusEqOp<scalar>(), scalar(0));
            forAll(weight, p) if (weight[p] > 0)
            {
                const vector d(sum[p] / weight[p]);
                x[p] += planes[p] ? d - (d & plane[p]) * plane[p] : d;
                kind[p] = FIXED;
            }
        }
    }

    void updateMesh(const labelList& pointMap)
    {
        /*
            Description:
                Update the point data after a change of the mesh topology.

            Input:
                pointMap: old point of each new point
        */

        curve = boolList(curve, pointMap);
        pinned = boolList(pinned, pointMap);
        line = labelList(line, pointMap);
        if (bridge.size())
            bridge = boolList(bridge, pointMap);
    }

    void leaveCurves(const boolList& points)
    {
        /*
            Description:
                Let points leave their feature line, so that they slide on the
                surface. The mesh then rounds the edge off there.

            Input:
                points: true for the points
        */

        forAll(points, p) if (points[p])
        {
            curve[p] = pinned[p] = false;
            line[p] = -1;
        }
    }

    void project(pointField& x, List<char>& kind, vectorField& axis)
    {
        /*
            Description:
                Move the wall points to the surface or to their feature line.

            Input:
                x: mesh points

            Output:
                x: the moved points
                kind, axis: how each wall point may move from there; see allowed
        */

        List<DynamicList<label>> groups(geometry_.size());
        DynamicList<label> onLine;
        forAll(owner, p) if (owner[p] >= 0)
        {
            if (curve[p])
                onLine.append(p);
            else if (!bridge.size() || !bridge[p])
                groups[stl[owner[p]]].append(p);
        }
        // Alternate between the surface and the symmetry plane so that points
        // on both satisfy the two constraints.
        const pointField origin(x);
        auto onPlane = [&](label p, const point& q) -> point {
            return planes[p] ? q - ((q - origin[p]) & plane[p]) * plane[p] : q;
        };
        for (label pass = 0; pass < 4; ++pass)
        {
            // The other points are in place after the first pass.
            if (pass == 1)
            {
                auto keep = [&](DynamicList<label>& ids) {
                    DynamicList<label> some;
                    for (label p : ids)
                        if (planes[p])
                            some.append(p);
                    ids.transfer(some);
                };
                keep(onLine);
                for (auto& ids : groups)
                    keep(ids);
            }
            List<pointIndexHit> hits;
            for (label p : onLine)
            {
                if (pinned[p])
                {
                    kind[p] = FIXED;
                    continue;
                }
                // Each point keeps its own line. On the nearest one, points of
                // two lines close together could end up on the same line, and
                // the wall face between them would have no area.
                vector along(Zero);
                const point place(nearestOnLine(lines[line[p]], x[p], along));
                // A point of a line in the symmetry plane, such as a sharp
                // trailing edge, slides along it. Lines that leave the plane
                // do not hold it, or it would end up at their crossing.
                if (planes[p] && (planes[p] > 1 || mag(along & plane[p]) > 0.05))
                {
                    groups[stl[owner[p]]].append(p);
                    continue;
                }
                x[p] = onPlane(p, place);
                axis[p] = along;
                kind[p] = LINE;
            }
            forAll(groups, s) if (groups[s].size())
            {
                const auto& ids = groups[s];
                geometry_[s].findNearest(pointField(x, ids), scalarField(ids.size(), GREAT), hits);
                vectorField normals;
                geometry_[s].getNormal(hits, normals);
                forAll(ids, i)
                {
                    const label p = ids[i];
                    x[p] = onPlane(p, hits[i].point());
                    kind[p] = PLANE;
                    axis[p] = normals[i];
                    if (planes[p])
                    {
                        kind[p] = planes[p] > 1 ? FIXED : LINE;
                        axis[p] = normalised(normals[i] ^ plane[p]);
                    }
                }
            }
        }
        if (bridge.size())
            smoothBridges(x, kind);
        // Copies of a point on several ranks must agree exactly.
        syncTools::syncPointList(mesh_, x, minMagSqrEqOp<point>(), point::uniform(GREAT));
    }

    vectorField intoFluid(const pointField& x) const
    {
        /*
            Description:
                Get the direction from each wall point into the fluid, from the wall
                faces around it.

            Input:
                x: mesh points

            Output:
                return: unit vector at each wall point; zero at other points
        */

        vectorField normal(mesh_.nPoints(), Zero);
        for (label k : patches)
            for (const face& f : mesh_.boundaryMesh()[k])
            {
                const vector n(normalised(f.areaNormal(x)));
                for (label p : f)
                    normal[p] -= n;
            }
        syncTools::syncPointList(mesh_, normal, plusEqOp<vector>(), vector(Zero));
        for (vector& n : normal)
            n.normalise();
        return normal;
    }

    vectorField fluidSide(const pointField& places) const
    {
        /*
            Description:
                Find the direction into the fluid at places near the wall.

            Input:
                places: the places; the same list on all ranks

            Output:
                return: direction at the nearest wall point; zero if there is none
                    within two cells
        */

        const vectorField normal(intoFluid(mesh_.points()));
        DynamicList<label> ids;
        forAll(normal, p) if (normal[p] != vector::zero) ids.append(p);
        const pointField x(mesh_.points(), ids);
        scalarField distance(places.size(), GREAT);
        vectorField out(places.size(), Zero);
        if (ids.size())
        {
            treeBoundBox box(x);
            box.grow(1e-3 * box.mag() + SMALL);
            const indexedOctree<treeDataPoint> tree(treeDataPoint(x), box, 8, 10, 3.0);
            const scalar reach = 2 * max(scalarField(size, ids));
            forAll(places, i)
            {
                const pointIndexHit hit(tree.findNearest(places[i], sqr(reach)));
                if (hit.hit() && mag(hit.point() - places[i]) < 2 * size[ids[hit.index()]])
                {
                    distance[i] = mag(hit.point() - places[i]);
                    out[i] = normal[ids[hit.index()]];
                }
            }
        }
        // Take the nearest one of all ranks. Copies of a point agree.
        scalarField nearest(distance);
        Pstream::listReduce(nearest, minOp<scalar>());
        forAll(out, i) if (distance[i] > nearest[i]) out[i] = Zero;
        Pstream::listReduce(out, sumOp<vector>());
        for (vector& n : out)
            n.normalise();
        return out;
    }

    label limitToGaps(const pointField& x, scalarField& height) const
    {
        /*
            Description:
                Lower the layers in narrow gaps, such as between a wheel and the
                floor. The layers of each side get a third of the gap, so that a
                third remains for the cells between them, but at least half a
                cell. Only a wall within 30 degrees of parallel counts. In a wider
                corner, the layers of both sides meet along its middle and need
                no lower height.

            Input:
                x: mesh points
                height: height of all layers at each wall point

            Output:
                height: the lowered values
                return: number of points where the gap limits the layers
        */

        const vectorField normal(intoFluid(x));
        DynamicList<label> ids;
        DynamicList<point> start, end;
        forAll(owner, p) if (owner[p] >= 0 && normal[p] != vector::zero)
        {
            const vector& n = normal[p];
            ids.append(p);
            // A gap in the mesh holds at least a cell. A closer surface is not
            // the other side, but a joint or an inner side of the same part.
            start.append(x[p] + size[p] * n);
            end.append(x[p] + max(3 * height[p], 1.01 * size[p]) * n);
        }
        scalarField gap(ids.size(), GREAT), facing(ids.size(), Zero);
        for (label s : surfaces)
        {
            List<pointIndexHit> hits;
            vectorField normals;
            geometry_[s].findLine(pointField(start), pointField(end), hits);
            geometry_[s].getNormal(hits, normals);
            forAll(ids, i) if (hits[i].hit() && mag(hits[i].point() - x[ids[i]]) < gap[i])
            {
                gap[i] = mag(hits[i].point() - x[ids[i]]);
                facing[i] = mag(normals[i] & vector(normalised(end[i] - start[i])));
            }
        }
        boolList limited(mesh_.nPoints(), false);
        forAll(ids, i)
        {
            const label p = ids[i];
            const scalar most = max(gap[i] / 3, 0.5 * size[p]);
            if (facing[i] > Foam::cos(degToRad(30.0)) && height[p] > most)
            {
                height[p] = most;
                limited[p] = true;
            }
        }
        syncTools::syncPointList(mesh_, height, minEqOp<scalar>(), GREAT);
        syncTools::syncPointList(mesh_, limited, orEqOp<bool>(), false);
        const bitSet master(syncTools::getMasterPoints(mesh_));
        label count = 0;
        forAll(limited, p) count += limited[p] && master[p];
        return returnReduce(count, sumOp<label>());
    }

    vectorField normals(const pointField& x) const
    {
        /*
            Description:
                Get the surface normals at the places nearest to given points.

            Input:
                x: the points

            Output:
                return: normal for each point
        */

        scalarField d(x.size(), GREAT);
        vectorField n(x.size(), Zero);
        for (label s : surfaces)
        {
            List<pointIndexHit> hits;
            vectorField found;
            geometry_[s].findNearest(x, sqr(d), hits);
            geometry_[s].getNormal(hits, found);
            forAll(x, i) if (hits[i].hit() && mag(hits[i].point() - x[i]) < d[i])
            {
                d[i] = mag(hits[i].point() - x[i]);
                n[i] = found[i];
            }
        }
        return n;
    }

    boolList folds(const pointField& x, const vectorField& along, const vectorField& out) const
    {
        /*
            Description:
                Check if the surface folds across a line, as seen from the fluid.
                Two short rays hit the surface close to either side of the line.
                Parts that meet in a flush joint do not fold, although their inner
                sides do. Without a fluid side, the normals are compared close to
                either side, above and below the surface, so that both kinds of
                corner show.

            Input:
                x: places on the line
                along: direction of the line at these places
                out: direction into the fluid at these places, or zero

            Output:
                return: true where it folds
        */

        const scalar beside = 0.03 * gMin(size);
        const vectorField up(normals(x)), side(up ^ along);
        boolList result(x.size(), false);
        for (const vector& at : {vector(1, 1, 0), vector(1, -1, 0), vector(-1, 1, 0), vector(-1, -1, 0)})
        {
            const scalarField cosine(up & normals(x + beside * (at.x() * side + at.y() * up)));
            forAll(x, i) result[i] = result[i] || cosine[i] < Foam::cos(degToRad(15.0));
        }

        // A ray that misses goes past a sharp edge.
        vectorField hitNormals[2];
        const vectorField across(out ^ along);
        for (const label k : {0, 1})
        {
            const pointField start(x + beside * (4 * out + (k ? 1 : -1) * across)), end(start - 12 * beside * out);
            scalarField distance(x.size(), GREAT);
            hitNormals[k].setSize(x.size(), Zero);
            for (label s : surfaces)
            {
                List<pointIndexHit> hits;
                vectorField found;
                geometry_[s].findLine(start, end, hits);
                geometry_[s].getNormal(hits, found);
                forAll(x, i) if (hits[i].hit() && mag(hits[i].point() - start[i]) < distance[i])
                {
                    distance[i] = mag(hits[i].point() - start[i]);
                    // The normals of the parts can point either way.
                    hitNormals[k][i] = (found[i] & out[i]) < 0 ? -found[i] : found[i];
                }
            }
        }
        // The rays need a line that is not along them.
        forAll(x, i) if (mag(across[i]) > 0.5)
            result[i] = (hitNormals[0][i] & hitNormals[1][i]) < Foam::cos(degToRad(15.0));
        return result;
    }

    void keepFarField(const pointField& x, pointField& octree) const
    {
        /*
            Description:
                Keep the snapped points of a round far field. The layers start again
                from the octree points, which would undo the snapping there.

            Input:
                x: snapped points
                octree: mesh points before snapping

            Output:
                octree: takes the snapped place of points closer to the far field than
                    to the wall
        */

        if (curved.empty())
            return;
        const scalarField toWall(distance(x));
        for (label s : curvedSurfaces)
        {
            List<pointIndexHit> hits;
            geometry_[s].findNearest(x, scalarField(x.size(), GREAT), hits);
            forAll(x, p) if (hits[p].hit() && mag(hits[p].point() - x[p]) < toWall[p]) octree[p] = x[p];
        }
    }

    scalarField distance(const pointField& x, label patch = -1) const
    {
        /*
            Description:
                Compute the distance from points to the wall surface.

            Input:
                x: the points
                patch: use only the surface of this patch; -1: all wall surfaces

            Output:
                return: distance for each point
        */

        scalarField d(x.size(), GREAT);
        for (label s : surfaces)
            if (patch < 0 || s == stl[patch])
            {
                List<pointIndexHit> hits;
                geometry_[s].findNearest(x, sqr(d), hits);
                forAll(x, i) if (hits[i].hit()) d[i] = min(d[i], mag(hits[i].point() - x[i]));
            }
        return d;
    }
};

scalar foldAngle(const face& f, const pointField& x, label i, label j)
{
    /*
        Description:
            Compute the angle between the two pieces of a polygon on either side
            of a diagonal.

        Input:
            f: the polygon
            x: mesh points
            i, j: indices of the two points of the diagonal

        Output:
            return: angle [deg]; 0 for a flat polygon
    */

    auto normal = [&](label a, label b) -> vector {
        vector n(Zero);
        for (label k = f.fcIndex(a); k != b; k = f.fcIndex(k))
            n += (x[f[k]] - x[f[a]]) ^ (x[f[f.fcIndex(k)]] - x[f[a]]);
        return normalised(n);
    };
    return radToDeg(Foam::acos(clamp(normal(i, j) & normal(j, i), scalar(-1), scalar(1))));
}

scalar cornerSine(const face& f, const pointField& x, const pointField& octree, const wallSurface& wall, const vector& whole = vector::zero)
{
    /*
        Description:
            Find the worst corner of a wall polygon. Hanging points do not
            count. A corner with both edges in a boundary plane counts as flat,
            since a prism there has no volume.

        Input:
            f: the polygon
            x: mesh points
            octree: mesh points before snapping
            wall: the aircraft surface with the constraints of its points
            whole: normal of the whole polygon if f is a piece of it, to detect a
                piece that is turned over

        Output:
            return: smallest sine of the corners; negative at a reflex corner
    */

    vector n(normalised(f.areaNormal(x)));
    if ((n & whole) < 0)
        n = -n;
    scalar worst = 1;
    forAll(f, i)
    {
        const label p = f[i], a = f.nextLabel(i), b = f.prevLabel(i);
        const vector ra = octree[a] - octree[p], rb = octree[b] - octree[p];
        if (mag(ra ^ rb) < 0.2 * mag(ra) * mag(rb))
            continue;
        if (wall.planes[p] && wall.planes[a] && wall.planes[b] && mag(wall.plane[a] & wall.plane[b]) > 0.99)
        {
            worst = min(worst, scalar(0));
            continue;
        }
        const vector u = x[a] - x[p], v = x[b] - x[p];
        worst = min(worst, ((u ^ v) & n) / (mag(u) * mag(v) + VSMALL));
    }
    return worst;
}

void applyChange(polyTopoChange& change, meshRefinement& refiner, wallSurface& wall, pointField& octree)
{
    /*
        Description:
            Change the mesh topology and update all point data.

        Input:
            change: the change to make
            refiner, wall, octree: the mesh, its aircraft surface and its points
                before snapping

        Output:
            refiner, wall, octree: updated to the new mesh
    */

    fvMesh& mesh = refiner.mesh();
    const auto map = change.changeMesh(mesh, false);
    mesh.updateMesh(map());
    mesh.clearOut();
    octree = pointField(octree, map().pointMap());
    wall.updateMesh(map().pointMap());
    refiner.updateMesh(map(), labelList());
}

label splitWalls(meshRefinement& refiner, wallSurface& wall, pointField& octree, const scalar maxFold, const edgeHashSet* cuts = nullptr)
{
    /*
        Description:
            Split wall polygons that fold across a feature line, are badly
            warped, or have a corner flattened by snapping.

        Input:
            refiner, wall, octree: the mesh, its aircraft surface and its points
                before snapping
            maxFold: split polygons folded more than this [deg]
            cuts: optional: cut only along these diagonals

        Output:
            refiner, wall, octree: updated to the new mesh
            return: number of polygons split
    */

    fvMesh& mesh = refiner.mesh();
    const pointField& x = mesh.points();
    polyTopoChange change(mesh);
    label count = 0;
    const List<labelList> across(facesBeyond(mesh, wall.patches));
    label ppFace = -1;
    for (label k : wall.patches)
    {
        const auto& patch = mesh.boundaryMesh()[k];
        forAll(patch, j)
        {
            const face& f = patch[j];
            ++ppFace;
            const labelList& beyond = across[ppFace];
            const scalar sine = cornerSine(f, x, octree, wall);
            scalar worst = 0, best = -GREAT, bestSine = -1;
            labelPair cut(-1, -1);
            bool forced = false;
            for (label a = 0; a < f.size(); ++a)
                for (label b = a + 2; b < f.size() - (a == 0); ++b)
                {
                    if (forced || !separable(beyond, a, b))
                        continue;
                    if (cuts)
                    {
                        forced = cuts->found(edge(f[a], f[b]));
                        if (forced)
                            cut = labelPair(a, b);
                        continue;
                    }
                    // Skip pieces that are slivers in the undeformed mesh, or
                    // that lie on one line and have no fold angle.
                    face one(b - a + 1), two(f.size() - (b - a) + 1);
                    for (label i = 0; i < one.size(); ++i)
                        one[i] = f[a + i];
                    for (label i = 0; i < two.size(); ++i)
                        two[i] = f[(b + i) % f.size()];
                    if (smallerPiece(f, a, b, octree) < 0.2 || smallerPiece(f, a, b, x) < 0.05)
                        continue;
                    const scalar fold = foldAngle(f, x, a, b);
                    worst = max(worst, fold);
                    const scalar pieces = min(cornerSine(one, x, octree, wall, f.areaNormal(x)), cornerSine(two, x, octree, wall, f.areaNormal(x)));
                    const scalar score = pieces + 0.3 * (fold > maxFold && pieces > 0.1 && wall.curve[f[a]] && wall.curve[f[b]]);
                    if (score > best)
                    {
                        best = score;
                        bestSine = pieces;
                        cut = labelPair(a, b);
                    }
                }
            if (!forced && (cuts || cut.first() < 0 || bestSine <= sine + (worst > maxFold ? -0.2 : 0.05) || (worst < maxFold && sine > 0.2)))
                continue;
            face one(cut.second() - cut.first() + 1), two(f.size() - one.size() + 2);
            for (label i = 0; i < one.size(); ++i)
                one[i] = f[cut.first() + i];
            for (label i = 0; i < two.size(); ++i)
                two[i] = f[(cut.second() + i) % f.size()];
            const label fi = patch.start() + j, c = mesh.faceOwner()[fi];
            change.modifyFace(one, fi, c, -1, false, k, -1, false);
            change.addFace(two, c, -1, -1, -1, fi, false, k, -1, false);
            ++count;
        }
    }
    if (!returnReduce(count, sumOp<label>()))
        return 0;
    applyChange(change, refiner, wall, octree);
    return returnReduce(count, sumOp<label>());
}

void assignPatches(meshRefinement& refiner, wallSurface& wall, pointField& octree, const pointField& x)
{
    /*
        Description:
            Give each wall face to the patch of the surface that it lies on. The
            octree gave some faces beside a junction to the wrong component, and
            they would be moved to the wrong surface.

        Input:
            refiner, wall, octree: the mesh, its aircraft surface and its points
                before snapping
            x: mesh points on the surface

        Output:
            refiner, wall, octree: updated to the new mesh
    */

    fvMesh& mesh = refiner.mesh();
    polyTopoChange change(mesh);
    for (label k : wall.patches)
    {
        const auto& patch = mesh.boundaryMesh()[k];
        pointField centres(patch.size());
        scalarField best(patch.size());
        forAll(patch, j) centres[j] = patch[j].centre(x);
        labelList nearest(patch.size(), k);
        best = wall.distance(centres, k) - 1e-3 * sqrt(patch.magFaceAreas());
        // Every rank must take part in each search. Patches of one STL are not
        // told apart by distance.
        for (label other : wall.patches)
        {
            if (wall.stl[other] == wall.stl[k])
                continue;
            const scalarField d(wall.distance(centres, other));
            forAll(d, j) if (d[j] < best[j])
            {
                best[j] = d[j];
                nearest[j] = other;
            }
        }
        forAll(patch, j) if (nearest[j] != k)
        {
            const label fi = patch.start() + j;
            change.modifyFace(patch[j], fi, mesh.faceOwner()[fi], -1, false, nearest[j], -1, false);
        }
    }
    applyChange(change, refiner, wall, octree);
}

labelList extrude(meshRefinement& refiner, wallSurface& wall, pointField& octree)
{
    /*
        Description:
            Add one prism cell on every wall face. The prisms have no height
            yet.

        Input:
            refiner, wall, octree: the mesh, its aircraft surface and its points
                before snapping

        Output:
            refiner, wall, octree: updated to the new mesh
            return: wall point of each point on top of a prism, -1 for the other
                points
    */

    fvMesh& mesh = refiner.mesh();
    const auto ppPtr = meshRefinement::makePatch(mesh, wall.patches);
    const auto& pp = ppPtr();
    const globalIndex globalFaces(mesh.nFaces());
    const labelListList edgeFaces(addPatchCellLayer::globalEdgeFaces(mesh, globalFaces, pp));
    label shared = 0;
    for (const auto& e : edgeFaces)
        shared += e.size() > 2;
    if (returnReduce(shared, sumOp<label>()))
        FatalErrorInFunction << shared << " wall edges have more than two wall faces" << exit(FatalError);
    labelList sidePatch, sideZone, inflate;
    boolList flip;
    snappyLayerDriver::determineSidePatches(refiner, globalFaces, edgeFaces, pp, sidePatch, sideZone, flip, inflate);

    // The direction is irrelevant, since all rails are placed afterwards.
    polyTopoChange change(mesh);
    addPatchCellLayer layer(mesh);
    layer.setRefinement(globalFaces, edgeFaces, scalarField(pp.nPoints(), 1), pp, bitSet(pp.size()), sidePatch, sideZone, flip, inflate, labelList(), labelList(pp.size(), 1), labelList(pp.nPoints(), 1), vectorField(pp.nPoints(), vector::one), change);
    const auto map = change.changeMesh(mesh, false);
    mesh.updateMesh(map());
    mesh.clearOut();
    layer.updateMesh(map(), identity(pp.size()), identity(pp.nPoints()));
    octree = pointField(octree, map().pointMap());
    wall.updateMesh(map().pointMap());

    labelList partner(mesh.nPoints(), -1);
    const auto& added = layer.addedPoints();
    forAll(added, i) if (added[i].size())
    {
        // The core keeps the original point. Addressing of pp is still that
        // of the old mesh, so map it to the new labels.
        const label core = map().reversePointMap()[pp.meshPoints()[i]];
        partner[core] = added[i].last();
    }
    return partner;
}

// Tetrahedra spanned by three edges at a cell corner. The deformation from
// the undeformed octree corner measures its quality.
struct corner
{
    label p[4]; // corner point and the ends of its edges
    label cell; // use the cell centroid instead of the last end, or -1
    // Single precision, since tens of millions of corners fill the memory.
    floatTensor inverse; // inverse of the ideal edge matrix (edges in columns)
    float weight; // number of final cells that share this corner
};

class optimiser
{
    const fvMesh& mesh_;
    DynamicList<corner> corners_;
    labelList cells_; // cells with centroid corners
    labelListList cellPoints_;
    bitSet master_;
    // Sideways skewness: neighbouring stacks share a side face. The solver
    // averages the two cells there, at the height where the line between their
    // centres crosses the face. That height must be the one of the face centre.
    struct sideFace
    {
        label a = -1, b = -1; // wall points of the face
        label own = -1, nei = -1; // stacks on both sides; nei -1: on another rank
        label coupled = -1; // boundary face index if nei is -1
        scalar w = 0.5, scale = 0; // weight of own; 1 / height of the last layer, or 0
        vector n = vector::zero; // wall normal
    };
    DynamicList<sideFace> sides_;
    labelList baseFaces_; // wall face of each stack
    List<scalarList> centre_; // weights of the wall points that give its centre
    labelList core_; // point on top of the stack at each wall point, or -1
    scalarField stack_; // wanted height of the layers at each wall point
    scalar skewWeight_ = 0;
    scalar eps_ = 1;
    bool square_ = false; // square the energy, so that poor corners count more

    static tensor columns(const vector& a, const vector& b, const vector& c)
    {
        /*
            Description:
                Build a matrix from its columns.

            Input:
                a, b, c: the columns

            Output:
                return: the matrix
        */

        return tensor(a.x(), b.x(), c.x(), a.y(), b.y(), c.y(), a.z(), b.z(), c.z());
    }

    // Values of several corners, so that the compiler can use vector
    // instructions. The edges and the gradient are matrices by rows.
    static constexpr label width_ = 8;
    struct batch
    {
        scalar edges[9][width_], inverse[9][width_], weight[width_];
        scalar det[width_], energy[width_], gradient[9][width_];
    };

    __attribute__((optimize("no-math-errno", "no-trapping-math"))) void compute(batch& b) const
    {
        /*
            Description:
                Compute the energy of a batch of corners and its gradient. The
                energy has a shape term |T|^2/det^(2/3) and a size term
                (det^2+1)/det. A positive function of width eps_ replaces det, so
                inverted corners have an energy too. The compiler needs the two
                options to use vector instructions.

            Input:
                b: edges, ideal edges and weights of the corners

            Output:
                b: energy, det and gradient of the corners
        */

        const scalar lambda = 0.1, share = 1 / (3 + 2 * lambda), eps2 = eps_ * eps_;
        const scalar one = square_ ? 0 : 1, two = square_ ? 1 : 0;
        for (label i = 0; i < width_; ++i)
        {
            // T = edges & inverse
            const auto& a = b.edges;
            const auto& v = b.inverse;
            const scalar xx = a[0][i] * v[0][i] + a[1][i] * v[3][i] + a[2][i] * v[6][i];
            const scalar xy = a[0][i] * v[1][i] + a[1][i] * v[4][i] + a[2][i] * v[7][i];
            const scalar xz = a[0][i] * v[2][i] + a[1][i] * v[5][i] + a[2][i] * v[8][i];
            const scalar yx = a[3][i] * v[0][i] + a[4][i] * v[3][i] + a[5][i] * v[6][i];
            const scalar yy = a[3][i] * v[1][i] + a[4][i] * v[4][i] + a[5][i] * v[7][i];
            const scalar yz = a[3][i] * v[2][i] + a[4][i] * v[5][i] + a[5][i] * v[8][i];
            const scalar zx = a[6][i] * v[0][i] + a[7][i] * v[3][i] + a[8][i] * v[6][i];
            const scalar zy = a[6][i] * v[1][i] + a[7][i] * v[4][i] + a[8][i] * v[7][i];
            const scalar zz = a[6][i] * v[2][i] + a[7][i] * v[5][i] + a[8][i] * v[8][i];
            // Cofactor matrix, the derivative of the determinant.
            const scalar cxx = yy * zz - yz * zy, cxy = yz * zx - yx * zz, cxz = yx * zy - yy * zx;
            const scalar cyx = zy * xz - zz * xy, cyy = zz * xx - zx * xz, cyz = zx * xy - zy * xx;
            const scalar czx = xy * yz - xz * yy, czy = xz * yx - xx * yz, czz = xx * yy - xy * yx;
            const scalar det = xx * cxx + xy * cxy + xz * cxz;
            const scalar frob = xx * xx + xy * xy + xz * xz + yx * yx + yy * yy + yz * yz + zx * zx + zy * zy + zz * zz;
            const scalar root = __builtin_sqrt(eps2 + det * det);
            // The second form avoids cancellation at a negative det.
            const scalar sum = root + __builtin_fabs(det);
            const scalar positive = 0.5 * sum, negative = 0.5 * eps2 / sum;
            const scalar chi = det >= 0 ? positive : negative;
            const scalar invChi = 1 / chi;
            // chi^(-1/3): a guess from the bits of the number, then Newton.
            union
            {
                float value;
                int bits;
            } guess;
            guess.value = float(chi);
            guess.bits = 0x54a2fa8c - guess.bits / 3;
            scalar c = guess.value;
            c *= (4 - chi * c * c * c) * (1.0 / 3.0);
            c *= (4 - chi * c * c * c) * (1.0 / 3.0);
            c *= (4 - chi * c * c * c) * (1.0 / 3.0);
            c *= (4 - chi * c * c * c) * (1.0 / 3.0);
            const scalar power = c * c, slope = chi / root, size = (det * det + 1) * invChi;
            // One for the ideal shape.
            const scalar e = (frob * power + lambda * size) * share;
            b.det[i] = det;
            b.energy[i] = b.weight[i] * e * (one + two * e);
            const scalar f = b.weight[i] * share * (one + 2 * two * e);
            const scalar ft = 2 * power * f;
            const scalar fc = f * (-2.0 / 3.0 * frob * power * slope + lambda * (2 * det - size * slope)) * invChi;
            // (ft T + fc cofactor) & inverse.T()
            const scalar pxx = ft * xx + fc * cxx, pxy = ft * xy + fc * cxy, pxz = ft * xz + fc * cxz;
            const scalar pyx = ft * yx + fc * cyx, pyy = ft * yy + fc * cyy, pyz = ft * yz + fc * cyz;
            const scalar pzx = ft * zx + fc * czx, pzy = ft * zy + fc * czy, pzz = ft * zz + fc * czz;
            auto& g = b.gradient;
            g[0][i] = pxx * v[0][i] + pxy * v[1][i] + pxz * v[2][i];
            g[1][i] = pxx * v[3][i] + pxy * v[4][i] + pxz * v[5][i];
            g[2][i] = pxx * v[6][i] + pxy * v[7][i] + pxz * v[8][i];
            g[3][i] = pyx * v[0][i] + pyy * v[1][i] + pyz * v[2][i];
            g[4][i] = pyx * v[3][i] + pyy * v[4][i] + pyz * v[5][i];
            g[5][i] = pyx * v[6][i] + pyy * v[7][i] + pyz * v[8][i];
            g[6][i] = pzx * v[0][i] + pzy * v[1][i] + pzz * v[2][i];
            g[7][i] = pzx * v[3][i] + pzy * v[4][i] + pzz * v[5][i];
            g[8][i] = pzx * v[6][i] + pzy * v[7][i] + pzz * v[8][i];
        }
    }

public:
    List<char> kind;
    vectorField axis;
    scalarField scale; // length used to normalise the motion of each point
    scalar worst = 0; // smallest normalised corner volume of the last call
    label inverted = 0;
    DynamicList<label> tangled; // points of the inverted corners on this rank

    explicit optimiser(const fvMesh& mesh)
        : mesh_(mesh), master_(syncTools::getMasterPoints(mesh)), kind(mesh.nPoints(), char(FIXED)), axis(mesh.nPoints(), Zero), scale(mesh.nPoints(), GREAT)
    {
        /*
            Description:
                Prepare an optimiser without corners. All points are fixed at first.

            Input:
                mesh: the mesh
        */
    }

    void add(label p, label a, label b, label c, vector ea, vector eb, const vector& ec, label cell, scalar weight = 1)
    {
        /*
            Description:
                Add a cell corner to the energy. Flat corners are skipped.

            Input:
                p: the corner point
                a, b, c: end points of its three edges
                ea, eb, ec: ideal edges, in either orientation
                cell: use the centroid of this cell as the end of the third edge; -1:
                    use c
                weight: number of final cells that share the corner
        */

        scalar det = (ea ^ eb) & ec;
        if (mag(det) < 0.2 * mag(ea) * mag(eb) * mag(ec))
            return;
        if (det < 0)
        {
            Foam::Swap(a, b);
            Foam::Swap(ea, eb);
        }
        corner k;
        k.p[0] = p;
        k.p[1] = a;
        k.p[2] = b;
        k.p[3] = c;
        k.cell = cell;
        k.weight = weight;
        const tensor inverse(inv(columns(ea, eb, ec)));
        for (direction d = 0; d < tensor::nComponents; ++d)
            k.inverse[d] = inverse[d];
        corners_.append(k);
    }

    void addSkewness(const labelList& core, const labelList& patches, const scalarField& height, const pointField& x, scalar weight)
    {
        /*
            Description:
                Add the sideways skewness of the layers to the energy.

            Input:
                core: point on top of the prism for each wall point, or -1
                patches: the wall patches
                height: height of all layers at each wall point
                x: mesh points
                weight: weight of the term; 0: leave it out
        */

        skewWeight_ = weight;
        if (weight <= 0)
            return;
        core_ = core;
        stack_ = height;
        labelList stack(mesh_.nCells(), -1);
        DynamicList<label> base;
        for (label k : patches)
        {
            const polyPatch& patch = mesh_.boundaryMesh()[k];
            forAll(patch, i)
            {
                stack[patch.faceCells()[i]] = base.size();
                base.append(patch.start() + i);
            }
        }
        baseFaces_ = base;
        const label ni = mesh_.nInternalFaces();
        labelList other(mesh_.nBoundaryFaces());
        forAll(other, i) other[i] = stack[mesh_.faceOwner()[ni + i]];
        syncTools::swapBoundaryFaceList(mesh_, other);
        sides_.clear();
        forAll(mesh_.faces(), f)
        {
            const label own = stack[mesh_.faceOwner()[f]];
            const bool internal = f < ni;
            if (own < 0 || (internal && stack[mesh_.faceNeighbour()[f]] < 0))
                continue;
            if (!internal && (!mesh_.boundaryMesh()[mesh_.boundaryMesh().whichPatch(f)].coupled() || other[f - ni] < 0))
                continue;
            sideFace side;
            label n = 0;
            for (label p : mesh_.faces()[f])
                if (core[p] >= 0)
                    (n++ ? side.b : side.a) = p;
            if (n != 2)
                continue;
            side.own = own;
            side.nei = internal ? stack[mesh_.faceNeighbour()[f]] : -1;
            side.coupled = internal ? -1 : f - ni;
            sides_.append(side);
        }
        placeSides(x);

        // Sharp edges of the wall end or meet at corners. The stacks lean in
        // several directions there, so leave out the cells around them.
        scalarField edges(mesh_.nPoints(), Zero);
        for (const sideFace& side : sides_)
            if (side.scale <= 0)
                for (label p : {side.a, side.b})
                    edges[p] += side.nei < 0 ? 0.5 : 1; // both ranks have the face
        syncTools::syncPointList(mesh_, edges, plusEqOp<scalar>(), scalar(0));
        boolList corner(mesh_.nPoints(), false);
        label corners = 0;
        forAll(edges, p) if (edges[p] > 0.25 && mag(edges[p] - 2) > 0.25)
        {
            corner[p] = true;
            corners += master_[p];
        }
        for (label ring = 0; ring < 4; ++ring)
        {
            const boolList old(corner);
            for (label i : baseFaces_)
            {
                const face& f = mesh_.faces()[i];
                bool touched = false;
                for (label p : f)
                    touched = touched || old[p];
                if (touched)
                    for (label p : f)
                        corner[p] = true;
            }
            syncTools::syncPointList(mesh_, corner, orEqOp<bool>(), false);
        }
        const label all = sides_.size();
        dropSides(corner);
        Info << "    sideways skewness left out around " << returnReduce(corners, sumOp<label>()) << " corner points: "
             << returnReduce(all - sides_.size(), sumOp<label>()) << " of " << returnReduce(all, sumOp<label>()) << " side faces" << endl;
    }

    template<class Type>
    List<Type> across(const List<Type>& value) const
    {
        /*
            Description:
                Get the values of the stacks on the other ranks.

            Input:
                value: value of each stack

            Output:
                return: value on the other side of each boundary face
        */

        List<Type> result(mesh_.nBoundaryFaces(), Zero);
        for (const sideFace& side : sides_)
            if (side.coupled >= 0)
                result[side.coupled] = value[side.own];
        syncTools::swapBoundaryFaceList(mesh_, result);
        return result;
    }

    void placeSides(const pointField& x)
    {
        /*
            Description:
                Calculate the centre weights, the interpolation weights and the
                normals of the side faces. They stay constant in minimise. Faces
                on a wall edge sharper than 30 degrees are left out.

            Input:
                x: mesh points
        */

        if (skewWeight_ <= 0)
            return;
        vectorField normal(baseFaces_.size()), middle(baseFaces_.size());
        centre_.setSize(baseFaces_.size());
        forAll(baseFaces_, i)
        {
            const face& f = mesh_.faces()[baseFaces_[i]];
            const vector area(f.areaNormal(x));
            normal[i] = -normalised(area);
            // Triangles around the average of the points, exact for a height
            // that varies linearly over the polygon.
            const point mean(f.average(x, x));
            scalarList& w = centre_[i];
            w.setSize(f.size());
            w = 0;
            scalar sum = 0, shared = 0;
            forAll(f, j)
            {
                const scalar part = max(0.5 * (((x[f[j]] - mean) ^ (x[f.nextLabel(j)] - mean)) & -normal[i]), scalar(0));
                w[j] += part / 3;
                w[f.fcIndex(j)] += part / 3;
                shared += part / 3;
                sum += part;
            }
            middle[i] = Zero;
            forAll(f, j)
            {
                w[j] = sum > VSMALL ? (w[j] + shared / f.size()) / sum : 1.0 / f.size();
                middle[i] += w[j] * x[f[j]];
            }
        }
        const List<vector> normals(across<vector>(normal)), middles(across<vector>(middle));
        for (sideFace& side : sides_)
        {
            const vector& n0 = normal[side.own];
            const vector& n1 = side.nei < 0 ? normals[side.coupled] : normal[side.nei];
            const point& c0 = middle[side.own];
            const point& c1 = side.nei < 0 ? middles[side.coupled] : middle[side.nei];
            const point m(0.5 * (x[side.a] + x[side.b]));
            side.n = normalised(n0 + n1);
            const vector out(normalised((x[side.b] - x[side.a]) ^ side.n));
            const scalar d0 = mag((m - c0) & out), d1 = mag((c1 - m) & out);
            side.w = d0 + d1 > VSMALL ? d1 / (d0 + d1) : 0.5;
            // At a growth ratio of 1.25 the last layer is 0.2 of the stack.
            const scalar last = 0.2 * 0.5 * (stack_[side.a] + stack_[side.b]);
            side.scale = (n0 & n1) > 0.866 && last > VSMALL ? 1 / last : 0;
        }
    }

    void dropSides(const boolList& bad)
    {
        /*
            Description:
                Leave out the side faces of bad cells, because valid cells are more
                important than a small skewness.

            Input:
                bad: true for the points of bad cells, the same on all ranks
        */

        DynamicList<sideFace> keep;
        for (const sideFace& side : sides_)
            if (!bad[side.a] || !bad[side.b])
                keep.append(side);
        sides_.transfer(keep);
    }

    scalar addSkewEnergy(const pointField& x, vectorField* g, scalar* largest = nullptr, scalar* square = nullptr) const
    {
        /*
            Description:
                Compute the energy of the sideways skewness and its gradient. The
                skewness is the height between the face centre and the line between
                the cell centres, divided by the height of the last layer. The
                energy is quadratic below 0.5 and linear above it, so that the
                corners decide where the mesh is tangled.

            Input:
                x: mesh points

            Output:
                g: adds the gradient, not yet summed over the ranks
                largest, square: largest skewness and sum of its squares, this rank
                return: the energy on this rank
        */

        vectorField mean(baseFaces_.size(), Zero), pull(baseFaces_.size(), Zero);
        forAll(baseFaces_, i)
        {
            const face& f = mesh_.faces()[baseFaces_[i]];
            forAll(f, j) mean[i] += centre_[i][j] * (x[core_[f[j]]] - x[f[j]]);
        }
        const List<vector> means(across<vector>(mean));
        const scalar c2 = 0.25;
        scalar sum = 0;
        for (const sideFace& side : sides_)
        {
            if (side.scale <= 0)
                continue;
            const bool internal = side.nei >= 0;
            const label a = side.a, b = side.b, ta = core_[a], tb = core_[b];
            const vector rail(0.5 * (x[ta] - x[a] + x[tb] - x[b]));
            const scalar r = side.scale * (side.n & (rail - side.w * mean[side.own] - (1 - side.w) * (internal ? mean[side.nei] : means[side.coupled])));
            const scalar root = std::sqrt(1 + r * r / c2);
            const scalar share = internal ? 1 : 0.5; // both ranks have the face
            sum += share * skewWeight_ * 2 * c2 * (root - 1);
            if (largest)
                *largest = max(*largest, mag(r));
            if (square)
                *square += share * r * r;
            if (!g)
                continue;
            const vector d(skewWeight_ * 2 * r / root * side.scale * side.n);
            const vector half(0.5 * share * d);
            (*g)[ta] += half;
            (*g)[tb] += half;
            (*g)[a] -= half;
            (*g)[b] -= half;
            pull[side.own] -= side.w * d;
            if (internal)
                pull[side.nei] -= (1 - side.w) * d;
        }
        if (g)
            forAll(baseFaces_, i)
            {
                const face& f = mesh_.faces()[baseFaces_[i]];
                forAll(f, j)
                {
                    (*g)[core_[f[j]]] += centre_[i][j] * pull[i];
                    (*g)[f[j]] -= centre_[i][j] * pull[i];
                }
            }
        return sum;
    }

    void reportSkewness(const pointField& x) const
    {
        /*
            Description:
                Print the sideways skewness of the last layer.

            Input:
                x: mesh points
        */

        if (skewWeight_ <= 0)
            return;
        scalar largest = 0, square = 0, count = 0;
        addSkewEnergy(x, nullptr, &largest, &square);
        for (const sideFace& side : sides_)
            count += side.scale > 0 ? (side.nei < 0 ? 0.5 : 1) : 0;
        reduce(largest, maxOp<scalar>());
        reduce(square, sumOp<scalar>());
        reduce(count, sumOp<scalar>());
        Info << "    sideways skewness / last layer height: rms " << std::sqrt(square / max(count, scalar(1))) << ", max " << largest << endl;
    }

    boolList movable() const
    {
        /*
            Description:
                Find the points that can move.

            Output:
                return: true for each point that is not fixed
        */

        boolList m(kind.size());
        forAll(m, p) m[p] = kind[p] != FIXED;
        return m;
    }

    void scaleHeight(const scalarField& factor)
    {
        /*
            Description:
                Change the ideal height of the prisms.

            Input:
                factor: new / old height at each point
        */

        forAll(stack_, p) stack_[p] *= factor[p];
        for (corner& k : corners_)
            if (k.weight > 1 && k.cell < 0)
            {
                const scalar f = 1 / factor[k.p[0]];
                k.inverse.zx() *= f;
                k.inverse.zy() *= f;
                k.inverse.zz() *= f;
            }
    }

    optimiser focus(boolList region, const label rings) const
    {
        /*
            Description:
                Make an optimiser for only the corners around given points. The
                energy of the whole mesh hides small regions, so its minimisation
                ends before they are good. Only these corners are copied, to save
                memory.

            Input:
                region: true for the points
                rings: rows of cells around them that may move too

            Output:
                return: the optimiser of this region
        */

        optimiser local(mesh_);
        local.eps_ = eps_;
        local.square_ = true;
        local.kind = kind;
        local.axis = axis;
        local.scale = scale;
        for (label ring = 0; ring < rings; ++ring)
        {
            syncTools::syncPointList(mesh_, region, orEqOp<bool>(), false);
            const boolList old(region);
            forAll(mesh_.cells(), c)
            {
                const labelList& cp = mesh_.cellPoints()[c];
                bool touched = false;
                for (label p : cp)
                    touched = touched || old[p];
                if (touched)
                    for (label p : cp)
                        region[p] = true;
            }
        }
        syncTools::syncPointList(mesh_, region, orEqOp<bool>(), false);
        forAll(region, p) if (!region[p]) local.kind[p] = FIXED;
        for (const corner& k : corners_)
        {
            bool moves = local.kind[k.p[0]] != FIXED || local.kind[k.p[1]] != FIXED || local.kind[k.p[2]] != FIXED || local.kind[k.p[3]] != FIXED;
            if (k.cell >= 0)
                for (label p : mesh_.cellPoints()[k.cell])
                    moves = moves || local.kind[p] != FIXED;
            if (moves)
                local.corners_.append(k);
        }
        local.skewWeight_ = skewWeight_;
        if (skewWeight_ > 0)
        {
            local.baseFaces_ = baseFaces_;
            local.centre_ = centre_;
            local.core_ = core_;
            local.stack_ = stack_;
            // Both ranks of a side face must make the same choice.
            List<label> moves(baseFaces_.size(), 0);
            forAll(baseFaces_, i)
                for (label p : mesh_.faces()[baseFaces_[i]])
                    if (local.kind[p] != FIXED || local.kind[core_[p]] != FIXED)
                        moves[i] = 1;
            const List<label> others(across<label>(moves));
            for (const sideFace& side : sides_)
                if (moves[side.own] || (side.nei < 0 ? others[side.coupled] : moves[side.nei]))
                    local.sides_.append(side);
        }
        return local;
    }

    scalar evaluate(const pointField& x, vectorField& g)
    {
        /*
            Description:
                Compute the energy of all corners and its gradient.

            Input:
                x: mesh points

            Output:
                g: gradient at each point, only in the directions it may move
                members: worst, inverted and tangled
                return: the energy
        */

        g = Zero;
        scalar sum = 0;
        worst = GREAT;
        inverted = 0;
        tangled.clear();
        const labelListList& cellPoints = mesh_.cellPoints();
        // Corners of one cell follow each other, so find its centroid once.
        label cell = -1;
        point centroid(Zero);
        batch b;
        for (label start = 0; start < corners_.size(); start += width_)
        {
            const label n = min(width_, corners_.size() - start);
            for (label i = 0; i < width_; ++i)
            {
                // Repeat the last corner without weight to fill the batch.
                const corner& k = corners_[start + min(i, n - 1)];
                if (k.cell >= 0 && k.cell != cell)
                {
                    cell = k.cell;
                    centroid = Zero;
                    for (label p : cellPoints[cell])
                        centroid += x[p];
                    centroid /= cellPoints[cell].size();
                }
                const point& o = x[k.p[0]];
                const vector ends[3] = {x[k.p[1]] - o, x[k.p[2]] - o, (k.cell >= 0 ? centroid : x[k.p[3]]) - o};
                for (direction d = 0; d < 3; ++d)
                    for (direction e = 0; e < 3; ++e)
                        b.edges[3 * d + e][i] = ends[e][d];
                for (direction d = 0; d < 9; ++d)
                    b.inverse[d][i] = k.inverse[d];
                b.weight[i] = i < n ? k.weight : 0;
            }
            compute(b);
            for (label i = 0; i < n; ++i)
            {
                const corner& k = corners_[start + i];
                sum += b.energy[i];
                worst = min(worst, b.det[i]);
                if (b.det[i] < -1e-9) // not a straight edge
                {
                    ++inverted;
                    for (label j = 0; j < (k.cell < 0 ? 4 : 3); ++j)
                        tangled.append(k.p[j]);
                }
                const auto& d = b.gradient;
                const vector da(d[0][i], d[3][i], d[6][i]), db(d[1][i], d[4][i], d[7][i]), dc(d[2][i], d[5][i], d[8][i]);
                g[k.p[1]] += da;
                g[k.p[2]] += db;
                g[k.p[0]] -= da + db + dc;
                if (k.cell >= 0)
                {
                    const auto& cp = cellPoints[k.cell];
                    const vector part(dc / cp.size());
                    for (label p : cp)
                        g[p] += part;
                }
                else
                    g[k.p[3]] += dc;
            }
        }
        if (skewWeight_ > 0)
            sum += addSkewEnergy(x, &g);
        syncTools::syncPointList(mesh_, g, plusEqOp<vector>(), vector(Zero));
        reduce(sum, sumOp<scalar>());
        reduce(worst, minOp<scalar>());
        reduce(inverted, sumOp<label>());
        // Gradient with respect to positions scaled by the local length.
        forAll(g, p) g[p] = kind[p] == FIXED ? vector(Zero) : scale[p] * allowed(g[p], kind[p], axis[p]);
        return sum;
    }

    scalar minimise(pointField& x, label steps, scalar tolerance)
    {
        /*
            Description:
                Reduce the energy with the L-BFGS method. The vectors hold only the
                points that move, first those that this rank owns, so that the sums
                count each point once.

            Input:
                x: mesh points
                steps: largest number of steps
                tolerance: stop if a step reduces the energy by less than this fraction

            Output:
                x: the optimised points
                return: energy at the end / energy at the start
        */

        DynamicList<label> ids;
        forAll(kind, p) if (kind[p] != FIXED && master_[p]) ids.append(p);
        const label owned = ids.size();
        forAll(kind, p) if (kind[p] != FIXED && !master_[p]) ids.append(p);
        const label n = ids.size();
        auto dot = [&](const vectorField& a, const vectorField& b) {
            scalar s = 0;
            for (label i = 0; i < owned; ++i)
                s += a[i] & b[i];
            return returnReduce(s, sumOp<scalar>());
        };
        vectorField all(x.size()); // gradient at all points
        placeSides(x);
        scalar f = evaluate(x, all);
        const scalar before = f;
        vectorField g(all, ids), d(n);
        pointField trial(x);
        std::deque<vectorField> s, y;
        std::deque<scalar> rho;
        for (label it = 0; it < steps; ++it)
        {
            // Two loop recursion for the search direction.
            forAll(d, i) d[i] = -g[i];
            std::vector<scalar> alpha(s.size());
            for (label k = label(s.size()) - 1; k >= 0; --k)
            {
                alpha[k] = rho[k] * dot(s[k], d);
                forAll(d, i) d[i] -= alpha[k] * y[k][i];
            }
            if (s.size())
                d *= 1 / (rho.back() * dot(y.back(), y.back()));
            for (label k = 0; k < label(s.size()); ++k)
            {
                const scalar beta = alpha[k] - rho[k] * dot(y[k], d);
                forAll(d, i) d[i] += beta * s[k][i];
            }
            // Constraint directions change after a projection.
            forAll(d, i) d[i] = allowed(d[i], kind[ids[i]], axis[ids[i]]);
            scalar descent = dot(g, d);
            if (descent >= 0)
            {
                d = -g;
                descent = -dot(g, g);
                s.clear();
                y.clear();
                rho.clear();
            }
            // No point moves more than a fraction of its local cell size.
            const scalar longest = Foam::sqrt(gMax(magSqr(d)()));
            scalar step = min(scalar(1), 0.3 / max(longest, VSMALL));
            scalar next = f;
            bool found = false;
            for (label k = 0; k < 12 && !found; ++k, step *= 0.4)
            {
                forAll(ids, i) trial[ids[i]] = x[ids[i]] + step * scale[ids[i]] * d[i];
                next = evaluate(trial, all);
                found = next < f + 1e-4 * step * descent;
                if (found)
                    break;
            }
            if (!found)
            {
                if (s.empty())
                    break;
                s.clear();
                y.clear();
                rho.clear();
                evaluate(x, all);
                continue;
            }
            vectorField ds(n), dy(n);
            forAll(ids, i)
            {
                ds[i] = step * d[i];
                dy[i] = all[ids[i]] - g[i];
                g[i] = all[ids[i]];
                x[ids[i]] = trial[ids[i]];
            }
            const scalar curvature = dot(ds, dy);
            if (curvature > VSMALL)
            {
                s.push_back(std::move(ds));
                y.push_back(std::move(dy));
                rho.push_back(1 / curvature);
                if (s.size() > 6)
                {
                    s.pop_front();
                    y.pop_front();
                    rho.pop_front();
                }
            }
            const scalar gain = (f - next) / f;
            f = next;
            if (gain < tolerance)
                break;
        }
        return f / before;
    }

    void setWidth(scalar gain)
    {
        /*
            Description:
                Reduce the width eps_ towards zero as the smallest corner volume
                rises, as in Garanzha et al., Foldover-free maps in 50 lines of code
                (2021).

            Input:
                gain: energy ratio from minimise
        */

        const scalar sigma = max(1 - gain, scalar(0.1));
        const scalar chi = 0.5 * (worst + std::sqrt(eps_ * eps_ + worst * worst));
        const scalar mu = (1 - sigma) * chi;
        const scalar next = worst < mu ? 2 * std::sqrt(mu * (mu - worst)) : 0;
        eps_ = max(min(next, 0.6 * eps_), scalar(1e-3));
    }
    void startWidth(scalar least = 1e-4)
    {
        /*
            Description:
                Set the first width eps_ from the worst corner. It is limited, so
                that one bad corner does not flatten all other cells.

            Input:
                least: smallest width to start with
        */

        eps_ = max(least, worst > 0 ? scalar(1e-4) : min(scalar(2), std::sqrt(1e-4 + 0.04 * worst * worst)));
    }
};

void limitSlope(const fvMesh& mesh, const wallSurface& wall, const pointField& x, scalarField& h)
{
    /*
        Description:
            Lower a wall field until it changes by less than 0.3 per unit
            length.

        Input:
            mesh: the mesh
            wall: the aircraft surface with the constraints of its points
            x: mesh points
            h: value at each wall point, such as the layer height

        Output:
            h: the lowered values
    */

    bool changed = true;
    while (returnReduceOr(changed))
    {
        changed = false;
        for (label k : wall.patches)
            for (const face& f : mesh.boundaryMesh()[k])
                forAll(f, i)
                {
                    const label a = f[i], b = f.nextLabel(i);
                    const scalar rise = 0.3 * mag(x[a] - x[b]);
                    for (const labelPair& e : {labelPair(a, b), labelPair(b, a)})
                        if (h[e.first()] > 1.001 * (h[e.second()] + rise))
                        {
                            h[e.first()] = h[e.second()] + rise;
                            changed = true;
                        }
                }
        syncTools::syncPointList(mesh, h, minEqOp<scalar>(), GREAT);
    }
}

vectorField stackVectors(const fvMesh& mesh, const wallSurface& wall, const pointField& x, const scalarField& height)
{
    /*
        Description:
            Compute the vector from each wall point to the top of its layers. In
            a concave corner the layers of both sides need the same space, so
            the points there lean away from the corner. Where the wall tapers
            into a boundary plane, the vector stays in that plane.

        Input:
            mesh: the mesh
            wall: the aircraft surface with the constraints of its points
            x: mesh points
            height: height of all layers at each wall point

        Output:
            return: vector at each wall point
    */

    const label np = mesh.nPoints();
    vectorField normal(np, Zero), away(np, Zero);
    scalarField count(np, Zero);
    for (label k : wall.patches)
        for (const face& f : mesh.boundaryMesh()[k])
        {
            const vector n(normalised(f.areaNormal(x)));
            const point c(f.centre(x));
            for (label p : f)
            {
                normal[p] -= n;
                away[p] -= normalised(c - x[p]);
                count[p] += 1;
            }
        }
    syncTools::syncPointList(mesh, normal, plusEqOp<vector>(), vector(Zero));
    syncTools::syncPointList(mesh, away, plusEqOp<vector>(), vector(Zero));
    syncTools::syncPointList(mesh, count, plusEqOp<scalar>(), scalar(0));
    forAll(normal, p) if (wall.owner[p] >= 0)
    {
        if (wall.planes[p])
        {
            const vector& n = wall.plane[p];
            normal[p] -= (normal[p] & n) * n;
            if (mag(normal[p]) < 0.5 * count[p])
                normal[p] = away[p] - (away[p] & n) * n;
        }
        normal[p].normalise();
    }
    // Smallest cosine to the normals of the concave faces at a point.
    scalarField cosine(np, 1);
    scalarField spacing(np, GREAT);
    for (label k : wall.patches)
        for (const face& f : mesh.boundaryMesh()[k])
        {
            const vector n(normalised(f.areaNormal(x)));
            const point c(f.centre(x));
            forAll(f, i)
            {
                const label p = f[i];
                if (((c - x[p]) & normal[p]) > 0.1 * mag(c - x[p]))
                    cosine[p] = min(cosine[p], max(-n & normal[p], scalar(0.5)));
                spacing[p] = min(spacing[p], mag(x[f.nextLabel(i)] - x[p]));
            }
        }
    syncTools::syncPointList(mesh, cosine, minEqOp<scalar>(), scalar(1));
    syncTools::syncPointList(mesh, spacing, minEqOp<scalar>(), GREAT);
    vectorField push(np, Zero);
    forAll(push, p) if (wall.owner[p] >= 0) push[p] = height[p] / cosine[p] * normal[p];
    const vectorField straight(push);
    for (label pass = 0; pass < 200; ++pass)
    {
        vectorField sum(np, Zero);
        scalarField weight(np, Zero);
        for (label k : wall.patches)
            for (const face& f : mesh.boundaryMesh()[k])
                forAll(f, i)
                {
                    const label a = f[i], b = f.nextLabel(i);
                    sum[a] += push[b];
                    sum[b] += push[a];
                    weight[a] += 1;
                    weight[b] += 1;
                }
        syncTools::syncPointList(mesh, sum, plusEqOp<vector>(), vector(Zero));
        syncTools::syncPointList(mesh, weight, plusEqOp<scalar>(), scalar(0));
        forAll(push, p) if (weight[p] > 0)
        {
            vector side(sum[p] / weight[p] / (1 + 0.25 * sqr(spacing[p] / (2 * height[p]))));
            side -= (side & normal[p]) * normal[p];
            if (wall.planes[p] == 1)
                side -= (side & wall.plane[p]) * wall.plane[p];
            else if (wall.planes[p] > 1)
                side = Zero;
            push[p] = straight[p] + side;
        }
    }
    return push;
}

void makeRoom(const fvMesh& mesh, const wallSurface& wall, const labelList& partner, const pointField& x, vectorField& push)
{
    /*
        Description:
            Move the points outside the layers to make room. The motion passes
            from row to row as an average and fades to zero at five times its
            size, so the cells shrink but do not fold.

        Input:
            mesh: the mesh
            wall: the aircraft surface with the constraints of its points
            partner: wall point of each point on top of a prism, or -1
            x: mesh points
            push: motion of the points on top of the prisms

        Output:
            push: motion of all points
    */

    const label np = mesh.nPoints();
    const scalar reach = 5;
    boolList done(np, false), fixed(np, false);
    forAll(partner, p) if (partner[p] >= 0) done[p] = done[partner[p]] = fixed[p] = fixed[partner[p]] = true;
    syncTools::syncPointList(mesh, done, orEqOp<bool>(), false);
    syncTools::syncPointList(mesh, fixed, orEqOp<bool>(), false);
    const bitSet master(syncTools::getMasterEdges(mesh));
    scalarField path(np, Zero); // distance from the wall along the edges
    vectorField full(push); // displacement before fading
    bool more = true;
    while (returnReduceOr(more))
    {
        vectorField sum(np, Zero);
        scalarField length(np, Zero), weight(np, Zero);
        forAll(mesh.edges(), e) if (master[e]) for (label i = 0; i < 2; ++i)
        {
            const label p = mesh.edges()[e][i], q = mesh.edges()[e][1 - i];
            if (done[p] || !done[q] || path[q] >= reach * mag(full[q]))
                continue;
            sum[p] += full[q];
            length[p] += path[q] + mag(x[p] - x[q]);
            weight[p] += 1;
        }
        syncTools::syncPointList(mesh, sum, plusEqOp<vector>(), vector(Zero));
        syncTools::syncPointList(mesh, length, plusEqOp<scalar>(), scalar(0));
        syncTools::syncPointList(mesh, weight, plusEqOp<scalar>(), scalar(0));
        more = false;
        forAll(weight, p) if (weight[p] > 0)
        {
            done[p] = more = true;
            full[p] = sum[p] / weight[p];
            path[p] = length[p] / weight[p];
            push[p] = max(1 - path[p] / (reach * mag(full[p]) + VSMALL), scalar(0)) * full[p];
        }
    }
    // Even out the kinks where fronts meet. Boundary planes keep their points.
    for (label pass = 0; pass < 10; ++pass)
    {
        vectorField sum(np, Zero);
        scalarField weight(np, Zero);
        forAll(mesh.edges(), e) if (master[e])
        {
            const label a = mesh.edges()[e][0], b = mesh.edges()[e][1];
            sum[a] += push[b];
            sum[b] += push[a];
            weight[a] += 1;
            weight[b] += 1;
        }
        syncTools::syncPointList(mesh, sum, plusEqOp<vector>(), vector(Zero));
        syncTools::syncPointList(mesh, weight, plusEqOp<scalar>(), scalar(0));
        forAll(push, p) if (!fixed[p] && push[p] != vector::zero)
        {
            push[p] = 0.5 * (push[p] + sum[p] / weight[p]);
            if (wall.planes[p] == 1)
                push[p] -= (push[p] & wall.plane[p]) * wall.plane[p];
            else if (wall.planes[p] > 1)
                push[p] = Zero;
        }
    }
}

void chooseLayers(const dictionary& dict, const scalar largest, scalar& first, scalar& growth, label& layers)
{
    /*
        Description:
            Read firstLayerThickness, growthRatio and layers. If one is missing,
            calculate it so that the last layer is 0.8 times as high as the
            largest wall cell. Example: 0.47 mm, a growth of 1.3 and cells of 25
            mm give 16 layers.

        Input:
            dict: wallLayers section of snappyHexMeshDict
            largest: size of the largest wall cell [m]

        Output:
            first: height of the first layer [m]
            growth: growth ratio
            layers: number of layers
    */

    const bool hasFirst = dict.readIfPresent("firstLayerThickness", first);
    const bool hasGrowth = dict.readIfPresent("growthRatio", growth);
    const bool hasLayers = dict.readIfPresent("layers", layers);
    if (hasFirst + hasGrowth + hasLayers < 2)
        FatalIOErrorInFunction(dict) << "Give at least two of firstLayerThickness, growthRatio and layers" << exit(FatalIOError);
    const scalar last = 0.8 * largest;
    if (hasFirst && (first <= 0 || first >= last))
        FatalIOErrorInFunction(dict) << "firstLayerThickness " << first << " must be positive and below " << last << ", 0.8 times the largest wall cell" << exit(FatalIOError);
    if (hasGrowth && growth <= 1)
        FatalIOErrorInFunction(dict) << "growthRatio " << growth << " must be above 1" << exit(FatalIOError);
    if (!hasLayers)
        layers = max(label(2), label(std::ceil(1 + Foam::log(last / first) / Foam::log(growth))));
    if (layers < 2 || layers > 64)
        FatalIOErrorInFunction(dict) << "Expected 2 to 64 layers, not " << layers << exit(FatalIOError);
    if (!hasGrowth)
        growth = Foam::pow(last / first, 1.0 / (layers - 1));
    if (!hasFirst)
        first = last / Foam::pow(growth, layers - 1);
    const scalar step = largest / min(last, first * Foam::pow(growth, layers - 1));
    auto source = [](bool given) {
        return given ? " (given)" : " (calculated)";
    };
    Info << "Layers: first height " << first << " m" << source(hasFirst) << ", growth ratio " << growth << source(hasGrowth) << ", " << layers << " layers" << source(hasLayers)
         << nl << "    Largest wall cell " << largest << " m, " << step << " times as high as the last layer" << endl;
    if (growth > 1.5 || step > 5)
        Info << "    WARNING: the cells change size fast. Use more layers or a higher first layer." << endl;
}

void removeWallCells(meshRefinement& refiner, const labelHashSet& cells)
{
    /*
        Description:
            Remove cells that touch a snapped surface. Each new boundary face
            gets the patch of the removed cell behind it, so that the aircraft
            and the far field keep their names.

        Input:
            refiner: the mesh to change
            cells: the cells to remove
    */

    const fvMesh& mesh = refiner.mesh();
    labelList patch(mesh.nCells(), -1), across;
    for (label k : refiner.meshedPatches())
        for (label c : mesh.boundaryMesh()[k].faceCells())
            patch[c] = k;
    syncTools::swapBoundaryCellList(mesh, patch, across);
    removeCells remover(mesh);
    const labelList removed(cells.sortedToc());
    const labelList exposed(remover.getExposedFaces(removed));
    labelList patches(exposed.size());
    forAll(exposed, i)
    {
        const label f = exposed[i], own = mesh.faceOwner()[f];
        if (cells.found(own))
            patches[i] = patch[own];
        else
            patches[i] = mesh.isInternalFace(f) ? patch[mesh.faceNeighbour()[f]] : across[f - mesh.nInternalFaces()];
    }
    refiner.doRemoveCells(removed, exposed, patches, remover);
}

labelPair keepBetter(const polyMesh& mesh, const pointField& x, const vectorField& now, pointField& bestX, vectorField& cost)
{
    /*
        Description:
            Compare a new version of the seed with the best one, separately at
            each place that changed, so that a fault at one place does not undo a
            repair at another. A version is better with fewer negative volumes and
            faces without area, then with fewer inverted faces, then with a lower
            score.

        Input:
            mesh: the seed mesh
            x: points of the new version
            now: what is bad in each cell of the new version, see qualityCheck

        Output:
            bestX: points, updated at the places that are better
            cost: what is bad in each cell of the best version, updated like bestX
            return: number of places, and how many of them were updated
    */

    // Moved points, without round-off.
    const scalar tolerance = 1e-12 * mesh.bounds().mag();
    boolList moved(x.size());
    forAll(x, p) moved[p] = mag(x[p] - bestX[p]) > tolerance;
    // One row of cells more, since the faces to their neighbours change too.
    boolList changed(mesh.nCells(), false);
    for (label ring = 0; ring < 2; ++ring)
    {
        syncTools::syncPointList(mesh, moved, orEqOp<bool>(), false);
        forAll(changed, c) for (label p : mesh.cellPoints()[c]) changed[c] = changed[c] || moved[p];
        forAll(changed, c) if (changed[c]) for (label p : mesh.cellPoints()[c]) moved[p] = true;
    }

    // Connected changed cells are one place.
    boolList outside;
    syncTools::swapBoundaryCellList(mesh, changed, outside);
    boolList blocked(mesh.nFaces(), false);
    forAll(blocked, f)
    {
        if (mesh.isInternalFace(f))
            blocked[f] = changed[mesh.faceOwner()[f]] != changed[mesh.faceNeighbour()[f]];
        else if (mesh.boundaryMesh()[mesh.boundaryMesh().whichPatch(f)].coupled())
            blocked[f] = changed[mesh.faceOwner()[f]] != outside[f - mesh.nInternalFaces()];
    }
    const regionSplit places(mesh, blocked);
    vectorField gain(places.nRegions(), Zero);
    boolList used(places.nRegions(), false);
    forAll(changed, c) if (changed[c])
    {
        gain[places[c]] += cost[c] - now[c];
        used[places[c]] = true;
    }
    Pstream::listCombineReduce(gain, plusEqOp<vector>());
    Pstream::listCombineReduce(used, orEqOp<bool>());
    boolList keep(places.nRegions());
    labelPair counts(0, 0);
    forAll(keep, r)
    {
        const vector& v = gain[r];
        // The counts are sums of halves.
        keep[r] = used[r] && (mag(v.x()) > 0.1 ? v.x() > 0 : mag(v.y()) > 0.1 ? v.y() > 0
                                                                              : v.z() > 1e-6);
        counts.first() += used[r];
        counts.second() += keep[r];
    }

    boolList update(x.size(), false);
    forAll(changed, c) if (changed[c] && keep[places[c]])
    {
        cost[c] = now[c];
        for (label p : mesh.cellPoints()[c])
            update[p] = true;
    }
    syncTools::syncPointList(mesh, update, orEqOp<bool>(), false);
    forAll(update, p) if (update[p]) bestX[p] = x[p];
    return counts;
}
}

void Foam::cleanWallTopology(meshRefinement& refiner)
{
    /*
        Description:
            Remove two-sided walls and wall edges with four wall faces before
            snapping, since no layers can grow there.

        Input:
            refiner: the refined mesh to change
    */

    const silence quiet;
    fvMesh& mesh = refiner.mesh();
    // Snappy puts a two-sided wall where the solid is thinner than a cell,
    // and separates its points. Join coincident boundary points first.
    const label start = mesh.nInternalFaces();
    const primitivePatch outer(SubList<face>(mesh.faces(), mesh.nBoundaryFaces(), start), mesh.points());
    labelList toMerged;
    const label unique = Foam::mergePoints(outer.localPoints(), 1e-9 * mesh.bounds().mag(), false, toMerged);
    labelList first(unique, -1), master(mesh.nPoints(), -1);
    forAll(toMerged, i)
    {
        label& m = first[toMerged[i]];
        const label p = outer.meshPoints()[i];
        if (m < 0)
            m = p;
        else
            master[p] = master[m] = m;
    }
    refiner.mergePoints(master);
    // Both sides of such a wall are fluid. Where it has a free edge, as at a
    // thin trailing edge, it only creates flattened cells when snapped, so turn
    // it back into internal faces. Where solid surrounds it, that would open a
    // hole through the solid, so remove the cells on both sides instead.
    for (label pass = 0; pass < 20; ++pass)
    {
        const List<labelPair> flaps(localPointRegion::findDuplicateFacePairs(mesh));
        // Count the faces of each kind at the edges.
        labelList walls(mesh.nEdges(), Zero), twoSided(mesh.nEdges(), Zero), others(mesh.nEdges(), Zero);
        const labelList wallPatches(refiner.meshedPatches());
        const auto& pbm = mesh.boundaryMesh();
        for (label k = 0; k < pbm.nNonProcessor(); ++k)
            forAll(pbm[k], i) for (label e : mesh.faceEdges()[pbm[k].start() + i])++(wallPatches.found(k) ? walls : others)[e];
        for (const labelPair& f : flaps)
            for (label e : mesh.faceEdges()[f.first()])
                twoSided[e] += 2;
        syncTools::syncEdgeList(mesh, walls, plusEqOp<label>(), label(0));
        syncTools::syncEdgeList(mesh, others, plusEqOp<label>(), label(0));
        syncTools::syncEdgeList(mesh, twoSided, plusEqOp<label>(), label(0));
        // Spread from the free edges over the connected two-sided faces.
        boolList free(mesh.nEdges());
        forAll(free, e) free[e] = twoSided[e] == 2 && walls[e] == 2 && !others[e];
        boolList reached(flaps.size(), false);
        for (bool more = true; returnReduceOr(more);)
        {
            more = false;
            forAll(flaps, i) if (!reached[i])
            {
                const labelList& edges = mesh.faceEdges()[flaps[i].first()];
                for (label e : edges)
                    reached[i] = reached[i] || free[e];
                if (reached[i])
                {
                    more = true;
                    for (label e : edges)
                        free[e] = true;
                }
            }
            syncTools::syncEdgeList(mesh, free, orEqOp<bool>(), false);
        }
        DynamicList<labelPair> open;
        labelHashSet inside;
        forAll(flaps, i)
        {
            if (reached[i])
                open.append(flaps[i]);
            else
            {
                inside.insert(mesh.faceOwner()[flaps[i].first()]);
                inside.insert(mesh.faceOwner()[flaps[i].second()]);
            }
        }
        if (!returnReduceOr(inside.size()))
        {
            refiner.mergeBaffles(open, Map<label>(0));
            break;
        }
        removeWallCells(refiner, inside);
    }
    refiner.dupNonManifoldPoints();
    // Every wall edge needs exactly two wall faces to extrude. At an edge with
    // four, remove one of the two cells that touch along it. The snapping
    // later stretches the remaining cells over the small notch.
    for (label pass = 0; pass < 20; ++pass)
    {
        const auto ppPtr = meshRefinement::makePatch(mesh, refiner.meshedPatches());
        const auto& pp = ppPtr();
        const globalIndex globalFaces(mesh.nFaces()), globalCells(mesh.nCells());
        const labelListList edgeFaces(addPatchCellLayer::globalEdgeFaces(mesh, globalFaces, pp));
        // Rank cells by wall faces, then by label, to choose one on all ranks.
        labelList count(mesh.nCells(), Zero);
        for (label f : pp.addressing())
            ++count[mesh.faceOwner()[f]];
        auto rank = [&](label c) {
            return 1e10 * count[c] + globalCells.toGlobal(c);
        };
        scalarField highest(mesh.nEdges(), Zero);
        const labelList meshEdges(pp.meshEdges(mesh.edges(), mesh.pointEdges()));
        label pinched = 0;
        forAll(edgeFaces, e) if (edgeFaces[e].size() > 2)
        {
            ++pinched;
            for (label f : pp.edgeFaces()[e])
                highest[meshEdges[e]] = max(highest[meshEdges[e]], rank(mesh.faceOwner()[pp.addressing()[f]]));
        }
        // A prism needs three sides, and edges that border the same face share
        // one. Two faces back to back, on different ranks, have none.
        labelHashSet cells;
        forAll(pp, i)
        {
            const label facei = pp.addressing()[i], self = globalFaces.toGlobal(facei);
            labelList beyond(pp[i].size(), -1);
            forAll(beyond, k) for (label g : edgeFaces[pp.faceEdges()[i][k]]) if (g != self) beyond[k] = g;
            label sides = 0;
            forAll(beyond, k) sides += beyond[k] != beyond[beyond.rcIndex(k)];
            if (sides ? sides < 3 : self > beyond[0])
                cells.insert(mesh.faceOwner()[facei]);
        }
        const label open = returnReduce(cells.size(), sumOp<label>());
        if (!open && !returnReduce(pinched, sumOp<label>()))
            break;
        syncTools::syncEdgeList(mesh, highest, maxEqOp<scalar>(), scalar(0));
        forAll(edgeFaces, e) if (edgeFaces[e].size() > 2) for (label f : pp.edgeFaces()[e])
        {
            const label c = mesh.faceOwner()[pp.addressing()[f]];
            if (rank(c) == highest[meshEdges[e]])
                cells.insert(c);
        }
        removeWallCells(refiner, cells);
        // Separate points where the remaining cells are disconnected.
        refiner.dupNonManifoldPoints();
    }
}

dictionary Foam::freeSnapQuality(const dictionary& quality)
{
    /*
        Description:
            Switch off the mesh quality limits, so that they never hold a point
            back while snapping.

        Input:
            quality: meshQualityControls of snappyHexMeshDict

        Output:
            return: the same controls without limits
    */

    dictionary d(quality);
    for (const word key : {"maxNonOrtho", "maxConcave"})
        d.set(key, 180);
    for (const word key : {"maxBoundarySkewness", "maxInternalSkewness", "minFaceWeight", "minVolRatio", "minTwist", "minDeterminant", "minTriangleTwist", "minArea"})
        d.set(key, -1);
    d.set("minFlatness", -1);
    d.set("minVol", -1e30);
    d.set("minTetQuality", -1e30);
    d.remove("relaxed");
    return d;
}

void Foam::addWallLayers(meshRefinement& refiner, const searchableSurfaces& geometry, const refinementFeatures& features, const pointField& octreePoints, const dictionary& dict)
{
    /*
        Description:
            Grow layers on all wall faces of the snapped mesh, repair the bad
            faces and write the best mesh.

        Input:
            refiner: the snapped mesh and its refinement data
            geometry: all surfaces
            features: feature edges of the surfaces
            octreePoints: points of the same mesh before snapping
            dict: wallLayers section of snappyHexMeshDict
    */

    fvMesh& mesh = refiner.mesh();
    if (octreePoints.size() != mesh.nPoints())
        FatalErrorInFunction << "Snapping changed the mesh topology" << exit(FatalError);
    pointField octree(octreePoints);
    const label rings = dict.getOrDefault<label>("cellRings", 6);
    const label iterations = dict.getOrDefault<label>("iterations", 300);
    const scalar tolerance = dict.getOrDefault<scalar>("snapTolerance", 1e-3);
    const word instance(mesh.facesInstance());
    // Print the time since the last call, on the slowest rank.
    clockTime timer;
    auto reportTime = [&](const char* step) {
        Info << "    time to " << step << ": " << returnReduce(timer.timeIncrement(), maxOp<double>()) << " s" << endl;
    };

    // Safeguard 1. No wall point may be farther from the surface than the
    // tolerance, whatever stopped the snapping.
    Info << nl << "Wall layers" << nl << "-----------" << endl;
    wallSurface wall(mesh, geometry, features);
    wall.classify(octree);
    scalar largest = 0, thinnest = 0, growth = 0;
    label layers = 0;
    forAll(wall.owner, p) if (wall.owner[p] >= 0) largest = max(largest, wall.size[p]);
    chooseLayers(dict, returnReduce(largest, maxOp<scalar>()), thinnest, growth, layers);
    List<char> kind(mesh.nPoints(), char(FIXED));
    vectorField axis(mesh.nPoints(), Zero);
    auto reportDistance = [&]() {
        DynamicList<label> ids;
        forAll(wall.owner, p) if (wall.owner[p] >= 0 && (!wall.bridge.size() || !wall.bridge[p])) ids.append(p);
        const scalarField d(wall.distance(pointField(mesh.points(), ids)) / scalarField(wall.size, ids));
        label off = 0;
        for (scalar v : d)
            off += v > tolerance;
        Info << "Wall points: max distance to surface " << gMax(d) << " of the cell size, "
             << returnReduce(off, sumOp<label>()) << " above the tolerance" << endl;
    };
    // Polygons can take one cut per pass.
    auto split = [&](const edgeHashSet* cuts) {
        const silence quiet;
        for (label pass = 0, count = 1; pass < 4 && count; ++pass)
            count = splitWalls(refiner, wall, octree, dict.getOrDefault<scalar>("maxFoldAngle", 30), cuts);
    };
    {
        pointField x(mesh.points());
        // Snapping can pull points out of the symmetry plane, so put them back.
        forAll(x, p) if (wall.planes[p]) x[p] -= ((x[p] - octree[p]) & wall.plane[p]) * wall.plane[p];
        wall.keepFarField(x, octree);
        const edgeHashSet cuts(wall.chooseLines(octree, x));
        split(&cuts);
        {
            const silence quiet;
            assignPatches(refiner, wall, octree, x);
        }
        wall.classify(octree);
        wall.project(x, kind, axis);
        // The nearest place on the surface can be the feature line itself. A
        // wall polygon with such a point has no area, so move the point into
        // the side of its polygons, which now lie on one side of each line.
        for (label pass = 0, count = 1; pass < 5 && count; ++pass)
        {
            count = wall.leaveLines(x);
            wall.project(x, kind, axis);
        }
        wall.findBridges(x);
        wall.project(x, kind, axis);
        mesh.movePoints(x);
        mesh.moving(false);
        mesh.movePoints(x);
        mesh.moving(false);
    }
    // Safeguard 2. Split polygons that cannot follow the surface.
    split(nullptr);
    reportTime("fit the wall");

    labelList partner;
    {
        const silence quiet;
        partner = extrude(refiner, wall, octree);
    }
    const label np = mesh.nPoints();

    // Place the wall on the surface and start from a thin seed.
    pointField x(mesh.points());
    labelList core(np, -1);
    forAll(partner, p) if (partner[p] >= 0)
    {
        core[partner[p]] = p;
        x[partner[p]] = x[p];
    }
    mesh.movePoints(x);
    mesh.moving(false);
    wall.classify(octree);
    // The side faces of the seed have no thickness and no normal yet.
    forAll(core, w) if (core[w] >= 0)
    {
        wall.planes[w] = wall.planes[core[w]];
        wall.plane[w] = wall.plane[core[w]];
    }
    optimiser opt(mesh);
    wall.project(x, opt.kind, opt.axis);
    // The stack thickness follows from the first height and the growth ratio.
    // On small cells the growth is lower, so that the cell outside is about 1.5
    // times as high as the last layer. No layer is higher than that. The growth
    // is at least 1.1, so where that needs it the first layer is lower. Layers of
    // equal height would give very tall stacks on the smallest cells. The height
    // varies gradually.
    scalarField height(np, Zero);
    forAll(core, p) if (core[p] >= 0)
    {
        const scalar last = 0.8 * wall.size[p];
        const scalar r = clamp(Foam::pow(last / thinnest, 1.0 / (layers - 1)), min(scalar(1.1), growth), growth);
        height[p] = min(thinnest, last / Foam::pow(r, layers - 1)) * (Foam::pow(r, layers) - 1) / (r - 1);
    }
    const label narrow = wall.limitToGaps(x, height);
    Info << "Layers lowered in narrow gaps at " << narrow << " wall points" << endl;
    limitSlope(mesh, wall, x, height);

    // Make room by moving the cells outside away first. At a knife edge the
    // wall is several cells away from the octree, and the cells beyond the edge
    // must give way to that too. So start again from the octree, and spread
    // the motion of the wall and the height of the layers together.
    boolList moved(np, false);
    const vectorField rails(stackVectors(mesh, wall, x, height));
    {
        vectorField push(np, Zero);
        forAll(core, w) if (core[w] >= 0) push[core[w]] = x[w] - octree[w] + rails[w];
        forAll(core, p) if (core[p] < 0) x[p] = octree[p];
        makeRoom(mesh, wall, partner, octree, push);
        forAll(push, p) moved[p] = push[p] != vector::zero;
        x += push;
    }

    // Select cells near the wall. A point moves only if all its cells do.
    boolList seed(mesh.nCells(), false), active(mesh.nCells(), false);
    for (label k : wall.patches)
        for (label c : mesh.boundaryMesh()[k].faceCells())
            seed[c] = active[c] = true;
    forAll(moved, p) if (moved[p]) for (label c : mesh.pointCells()[p]) active[c] = true;
    for (label ring = 0; ring < rings; ++ring)
    {
        boolList touched(np, false);
        forAll(active, c) if (active[c]) for (label p : mesh.cellPoints()[c]) touched[p] = true;
        syncTools::syncPointList(mesh, touched, orEqOp<bool>(), false);
        forAll(touched, p) if (touched[p]) for (label c : mesh.pointCells()[p]) active[c] = true;
    }
    boolList still(np, false);
    forAll(active, c) if (!active[c]) for (label p : mesh.cellPoints()[c]) still[p] = true;
    syncTools::syncPointList(mesh, still, orEqOp<bool>(), false);
    forAll(still, p) if (!still[p] && core[p] < 0)
    {
        opt.kind[p] = wall.planes[p] == 0 ? FREE : wall.planes[p] == 1 ? PLANE
                                                                       : FIXED;
        opt.axis[p] = wall.plane[p];
    }

    // Collect the edges at each point of a cell. Three edges form a corner.
    // Hanging points use the corners of their faces and the cell centroid.
    forAll(active, c) if (active[c])
    {
        const labelList& cp = mesh.cellPoints()[c];
        Map<label> local(2 * cp.size());
        forAll(cp, i) local.insert(cp[i], i);
        List<DynamicList<label, 6>> ends(cp.size());
        for (label fi : mesh.cells()[c])
        {
            const face& f = mesh.faces()[fi];
            forAll(f, i)
            {
                auto& list = ends[local[f[i]]];
                for (label q : {f.nextLabel(i), f.prevLabel(i)})
                    if (!list.found(q))
                        list.append(q);
            }
        }
        point centre(Zero);
        for (label p : cp)
            centre += octree[p];
        centre /= cp.size();
        forAll(cp, i)
        {
            const label p = cp[i];
            const auto& e = ends[i];
            for (label q : e)
                if (octree[q] != octree[p])
                    opt.scale[p] = min(opt.scale[p], mag(octree[q] - octree[p]));
            if (seed[c])
            {
                // Ideal seed corners have a rail normal to the wall polygon.
                // They count once per layer, or the cells outside would print
                // their staircase on the stack.
                label side[2], n = 0, rail = -1;
                const label mate = core[p] >= 0 ? core[p] : partner[p];
                for (label q : e)
                {
                    if (q == mate)
                        rail = q;
                    else if (n < 2)
                        side[n++] = q;
                }
                if (e.size() != 3 || rail < 0 || n != 2)
                    continue;
                const vector a = octree[side[0]] - octree[p], b = octree[side[1]] - octree[p];
                const bool flat = mag(a ^ b) < 0.2 * mag(a) * mag(b);
                // Take the orientation from the wall polygon of this cell.
                const label w = core[p] >= 0 ? p : partner[p];
                vector n0(Zero), middle(Zero);
                for (label fi : mesh.cells()[c])
                    if (!mesh.isInternalFace(fi) && wall.stl[mesh.boundaryMesh().whichPatch(fi)] >= 0)
                    {
                        const face& f = mesh.faces()[fi];
                        middle = f.average(octree, octree) - octree[p];
                        n0 = normalised(a ^ (flat ? middle : b));
                        if ((n0 & f.areaNormal(octree)) * (core[p] >= 0 ? 1 : -1) > 0)
                            n0 = -n0;
                        break;
                    }
                if (wall.planes[w] && mag(n0 & wall.plane[w]) > 0.7)
                {
                    // The wall tapers into a boundary plane. The rail stays in
                    // the plane and is almost opposite to the wall, so only
                    // the side of the cell in the plane has a proper corner.
                    const vector up = height[w] * n0;
                    for (label q : side)
                    {
                        if (!wall.planes[core[p] >= 0 ? q : partner[q]])
                            continue;
                        const vector e = octree[q] - octree[p];
                        vector out = rails[w] - (rails[w] & e) * e / magSqr(e);
                        out *= (core[p] >= 0 ? height[w] : -height[w]) / (mag(out) + VSMALL);
                        // Both ends of the rail see the cell on the same side.
                        const vector centre = core[p] >= 0 ? middle + 0.5 * up : middle + out - 0.5 * up;
                        opt.add(p, q, rail, p, e, out, centre, c, layers);
                    }
                    continue;
                }
                if (flat)
                {
                    // A hanging point on an edge of the polygon. Both halves
                    // must face the cell centroid, or it bends inwards.
                    const vector up = height[w] * n0;
                    for (label q : side)
                        opt.add(p, q, rail, p, octree[q] - octree[p], up, middle + 0.5 * up, c, layers);
                    continue;
                }
                opt.add(p, side[0], side[1], rail, a, b, height[w] * n0, -1, layers);
                continue;
            }
            bool regular = e.size() == 3;
            if (regular)
            {
                const vector a = octree[e[0]] - octree[p], b = octree[e[1]] - octree[p], d = octree[e[2]] - octree[p];
                regular = mag((a ^ b) & d) > 0.2 * mag(a) * mag(b) * mag(d);
                if (regular)
                    opt.add(p, e[0], e[1], e[2], a, b, d, -1);
            }
            if (!regular)
                for (label fi : mesh.cells()[c])
                {
                    const face& f = mesh.faces()[fi];
                    const label at = f.find(p);
                    if (at < 0)
                        continue;
                    const label a = f.nextLabel(at), b = f.prevLabel(at);
                    opt.add(p, a, b, p, octree[a] - octree[p], octree[b] - octree[p], centre - octree[p], c);
                }
        }
    }
    syncTools::syncPointList(mesh, opt.scale, minEqOp<scalar>(), GREAT);

    // The term counts once per layer, like the corners of the prisms.
    opt.addSkewness(core, wall.patches, height, x, dict.getOrDefault<scalar>("skewWeight", 0) * layers);
    opt.reportSkewness(x);
    reportTime("grow the prisms");

    // Untangle and smooth. Wall points slide on the surface between
    // projections and stay fixed for the last quarter of the steps.
    vectorField g(np);
    opt.evaluate(x, g);
    opt.startWidth();
    // A wall point without a rail lies between the same two wall faces and no
    // others. Keep it and its core point on the straight line between their
    // neighbours, since the thin cells next to them follow that line.
    auto straighten = [&]() {
        for (label pass = 0; pass < 20; ++pass)
            forAll(core, w) if (core[w] >= 0 && mesh.pointEdges()[w].size() == 2)
            {
                const labelList& e = mesh.pointEdges()[w];
                const label a = mesh.edges()[e[0]].otherVertex(w), b = mesh.edges()[e[1]].otherVertex(w);
                x[w] = 0.5 * (x[a] + x[b]);
                x[core[w]] = 0.5 * (x[core[a]] + x[core[b]]);
                opt.kind[w] = opt.kind[core[w]] = FIXED;
            }
    };
    List<char> wallKind;
    const label batch = 15, batches = max(label(4), iterations / batch);
    for (label i = 0; i < batches; ++i)
    {
        const bool slide = i < 3 * batches / 4;
        if (slide)
            wall.project(x, opt.kind, opt.axis);
        else
        {
            if (wallKind.empty())
                wallKind = opt.kind;
            forAll(core, w) if (core[w] >= 0) opt.kind[w] = FIXED;
        }
        straighten();
        const scalar gain = opt.minimise(x, batch, 1e-6);
        if ((i + 1) % 5 == 0)
            Info << "    optimising, step " << (i + 1) * batch << " of " << batches * batch << ": " << opt.inverted << " inverted corners left" << endl;
        opt.setWidth(gain);
        if (slide)
        {
            wall.project(x, opt.kind, opt.axis);
            wall.findBridges(x);
        }
    }
    straighten();
    opt.reportSkewness(x);
    reportTime("optimise the prisms");

    // Cut the layers, count the faces that violate the quality targets, and
    // optimise the seed around all of them together. Where optimising is not
    // enough, there is no room for the layers, so the later passes also lower
    // their height gradually around it, down to repairMinThickness. The optimiser only
    // sees the shape of the corners, so the score decides which version stays.
    forAll(core, w) if (core[w] >= 0) opt.kind[w] = wallKind[w];
    straighten();
    const scalarField wanted(height);
    const label passes = dict.getOrDefault<label>("repairPasses", 3);
    // Lowest height that the repair may use, relative to the wanted height.
    const scalar minThickness = dict.getOrDefault<scalar>("repairMinThickness", 0.5);
    qualityLimits limits;
    limits.angle = dict.getOrDefault<scalar>("repairMaxNonOrtho", limits.angle);
    limits.skewness = dict.getOrDefault<scalar>("repairMaxSkewness", limits.skewness);
    limits.ratio = dict.getOrDefault<scalar>("repairMaxVolRatio", limits.ratio);
    Info << "    repair faces above: non-orthogonality " << limits.angle << ", skewness " << limits.skewness << ", volume ratio " << limits.ratio << "; minimum thickness " << minThickness << endl;
    pointField bestX;
    labelList origin;
    vectorField cost; // what is bad in each seed cell, in the best version
    auto cut = [&]() {
        mesh.movePoints(x);
        mesh.moving(false);
        // Cutting needs the most memory. Return what earlier steps have freed.
        malloc_trim(0);
        return cutLayers(mesh, core, wall.patches, layers, thinnest, growth, origin);
    };
    // Count the wall faces without area, and mark their points and the points
    // above them.
    auto flatWallFaces = [&](const pointField& x, boolList& points) {
        points = boolList(np, false);
        label count = 0;
        for (label k : wall.patches)
            for (const face& f : mesh.boundaryMesh()[k])
                if (isFlat(f, x, true))
                {
                    ++count;
                    for (label p : f)
                    {
                        points[p] = true;
                        if (core[p] >= 0)
                            points[core[p]] = true;
                    }
                }
        return returnReduce(count, sumOp<label>());
    };
    boolList bad; // points of seed cells with bad faces, in the best version
    boolList broken; // the same for inverted cells and faces without area
    // Print the counts. Two decimals are enough.
    auto report = [&](const qualityCheck& q) {
        auto rounded = [](scalar v) {
            return word::printf("%.2f", v);
        };
        Info << "        score               " << rounded(q.score) << nl
             << "        negative volumes    " << q.negative << nl
             << "        inverted faces      " << q.inverted << nl
             << "        zero-area faces     " << q.flat << nl
             << "        non-orthogonality   " << q.angle << " bad faces, max " << rounded(q.maxAngle) << nl
             << "        skewness            " << q.skewness << " bad faces, max " << rounded(q.maxSkewness) << nl
             << "        volume ratio        " << q.ratio << " bad faces, max " << rounded(q.maxRatio) << nl
             << "        time                " << mesh.time().elapsedClockTime() << " s" << endl;
    };
    for (label pass = 0; pass <= passes; ++pass)
    {
        if (pass)
        {
            // Start from the best version.
            x = bestX;
            opt.dropSides(bad);
            if (pass > 1)
            {
                // Two feature lines closer together than the cells can leave no
                // valid cell between them. Give up the lines at such places only.
                wall.leaveCurves(broken);
                wall.project(x, opt.kind, opt.axis);
                straighten();
                scalarField lower(height);
                forAll(core, w) if (core[w] >= 0 && (bad[w] || bad[core[w]])) lower[w] = max(0.7 * lower[w], minThickness * wanted[w]);
                syncTools::syncPointList(mesh, lower, minEqOp<scalar>(), GREAT);
                limitSlope(mesh, wall, x, lower);
                scalarField factor(np, 1);
                forAll(core, w) if (core[w] >= 0) factor[w] = factor[core[w]] = lower[w] / height[w];
                opt.scaleHeight(factor);
                height = lower;
            }
            opt.evaluate(x, g);
            const label inverted = opt.inverted;
            optimiser local(opt.focus(bad, 2));
            const boolList inside(local.movable());
            // Only this region changes.
            forAll(x, p) if (!inside[p]) x[p] = bestX[p];
            straighten();
            for (label i = 0; i < 6; ++i)
            {
                // The wall slides, except at the end of a pass.
                forAll(core, w) if (core[w] >= 0 && i == 4) local.kind[w] = FIXED;
                if (i == 0)
                {
                    local.evaluate(x, g);
                    local.startWidth(0.1);
                }
                local.setWidth(local.minimise(x, 2 * batch, 1e-5));
                if (i < 4)
                {
                    pointField moved(x);
                    List<char> kinds(local.kind);
                    wall.project(moved, kinds, local.axis);
                    wall.findBridges(moved);
                    forAll(core, w) if (core[w] >= 0 && inside[w]) x[w] = moved[w];
                    straighten();
                }
            }
            // Where this left an inverted corner or a wall face without area, go
            // back to the best positions there and keep the rest.
            boolList back;
            const label flat = flatWallFaces(bestX, back);
            opt.evaluate(x, g);
            for (label i = 0; i < 30; ++i)
            {
                const bool flattened = flatWallFaces(x, back) > flat;
                if (!flattened && opt.inverted <= inverted)
                    break;
                if (!flattened)
                    back = false;
                if (opt.inverted > inverted)
                    for (label p : opt.tangled)
                        back[p] = true;
                syncTools::syncPointList(mesh, back, orEqOp<bool>(), false);
                forAll(back, p) if (back[p]) x[p] = bestX[p];
                opt.evaluate(x, g);
            }
        }
        vectorField now(mesh.nCells(), Zero);
        {
            const auto layered = cut();
            const qualityCheck quality(layered(), limits);
            forAll(origin, c) now[origin[c]] += quality.cost[c];
            if (pass)
                Info << "    after repair " << pass << ":" << nl;
            else
                Info << "    before repair:" << nl;
            report(quality);
        }
        if (pass)
        {
            const labelPair places(keepBetter(mesh, x, now, bestX, cost));
            Info << "        kept                at " << places.second() << " of " << places.first() << " places" << endl;
        }
        else
        {
            reportTime("cut and check the first time");
            bestX = x;
            cost = now;
        }
        bad = boolList(np, false);
        broken = bad;
        forAll(cost, c) for (label p : mesh.cellPoints()[c])
        {
            bad[p] = bad[p] || cost[c] != vector::zero;
            broken[p] = broken[p] || cost[c].x() > 0 || cost[c].y() > 0;
        }
        syncTools::syncPointList(mesh, bad, orEqOp<bool>(), false);
        syncTools::syncPointList(mesh, broken, orEqOp<bool>(), false);
        if (!returnReduceOr(bad.found(true)))
            break;
    }
    reportTime("repair the bad faces");
    x = bestX;
    opt.placeSides(x);
    opt.reportSkewness(x);
    mesh.movePoints(x);
    mesh.moving(false);
    mesh.setInstance(instance);
    wall.classify(octree);
    reportDistance();
    auto layered = cut();
    Info << "    best version:" << nl;
    report(qualityCheck(layered(), limits));
    writeLayers(layered(), wall.patches, origin, layers, instance);
    reportTime("cut and write the best mesh");
}
