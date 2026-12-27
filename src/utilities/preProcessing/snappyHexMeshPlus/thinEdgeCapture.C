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
    Detect thin blunt edges and refine around their caps.
    See thinEdgeCapture.H for the inputs.

Note
    DAFoam v5.

\*---------------------------------------------------------------------------*/

#include "thinEdgeCapture.H"
#include "triSurface.H"
#include "triSurfaceSearch.H"
#include "IStringStream.H"
#include "unitConversion.H"
#include <cmath>

using namespace Foam;

void addThinEdgeCapture(
    const fvMesh& mesh,
    const dictionary& captureDict,
    const scalar level0Size,
    dictionary& geometryDict,
    dictionary& refinementRegions)
{
    /*
        Description:
            Find thin edges, such as blunt trailing edges, and add refinement
            around them.

        Input:
            mesh: the background mesh
            captureDict: thinEdgeCapture section of snappyHexMeshDict
            level0Size: edge length of a background cell
            geometryDict: geometry section, with the surfaces to search
            refinementRegions: refinementRegions section

        Output:
            geometryDict: surfaces of the thin edges are added
            refinementRegions: refinement around these surfaces is added
    */

    const scalar featureCos = Foam::cos(Foam::degToRad(captureDict.getOrDefault<scalar>("featureAngle", 45)));
    const scalar capCells = captureDict.getOrDefault<scalar>("capCells", 2);
    const scalar minAspect = captureDict.getOrDefault<scalar>("minAspectRatio", 50);
    const scalar maxWidth = captureDict.getOrDefault<scalar>("maxCapWidth", GREAT);
    const scalar distanceCells = captureDict.getOrDefault<scalar>("distanceCells", 2);
    const label maxLevel = captureDict.getOrDefault<label>("maxLevel", 14);
    const label intersectionLevel = captureDict.getOrDefault<label>("intersectionLevel", -1);
    const wordList selected(captureDict.getOrDefault<wordList>("surfaces", wordList()));

    Info << nl << "Thin-edge capture (background cell " << level0Size << ")" << endl;

    // Collect the triSurfaceMesh geometry first; the loop below adds new entries.
    DynamicList<word> names;
    DynamicList<fileName> files;
    for (const entry& e : geometryDict)
    {
        if (!e.isDict() || e.dict().get<word>("type") != "triSurfaceMesh")
            continue;
        const word name(e.dict().getOrDefault<word>("name", e.keyword()));
        if (selected.size() && !selected.found(name))
            continue;
        names.append(name);
        files.append(e.dict().getOrDefault<fileName>("file", fileName(e.keyword())));
    }

    PtrList<triSurface> surfaces(names.size());
    forAll(names, s) surfaces.set(s, new triSurface(mesh.time().globalPath() / "constant" / "triSurface" / files[s]));

    label nCaps = 0;
    forAll(names, s)
    {
        const triSurface& surf = surfaces[s];
        const edgeList& edges = surf.edges();
        const labelListList& edgeFaces = surf.edgeFaces();
        const vectorField& normals = surf.faceNormals();
        const pointField& points = surf.localPoints();

        // Sharp or open edges bound the thin faces.
        const labelListList& faceEdges = surf.faceEdges();
        boolList sharp(edges.size(), false);
        forAll(edges, e)
        {
            const labelList& ef = edgeFaces[e];
            sharp[e] = ef.size() != 2 || (normals[ef[0]] & normals[ef[1]]) < featureCos;
        }

        // Smallest level that puts capCells cells across a width. An edge that
        // is too thin for maxLevel still gets the finest cells.
        auto levelOf = [&](const scalar width) {
            return min(maxLevel, max(label(0), label(std::ceil(std::log2(capCells * level0Size / width) - std::log2(1.07)))));
        };

        // From the middle and both ends of each sharp edge, walk straight across
        // the surface to the next sharp edge. The distance is the local width. The
        // walks at the ends connect neighbouring edges on any triangulation. A
        // strip wider than capCells background cells needs no refinement, so the
        // walk stops there.
        DynamicList<scalar> widths, lengths; // strip length that each walk stands for
        DynamicList<labelList> paths; // triangles crossed by each walk
        const scalar limit = min(maxWidth, capCells * level0Size);
        forAll(edges, start)
        {
            if (!sharp[start] || edges[start].mag(points) < VSMALL)
                continue;
            for (const label startFace : edgeFaces[start])
                for (const scalar place : {0.01, 0.5, 0.99})
                {
                    label e = start, f = startFace;
                    point p(points[edges[start][0]] + place * edges[start].vec(points));
                    scalar along = 0, width = 0; // along: direction component along edge e
                    vector direction(Zero);
                    DynamicList<label> path;
                    while (width < limit && path.size() < 10000)
                    {
                        path.append(f);
                        // Unfold the direction about edge e into triangle f.
                        const vector axis(edges[e].unitVec(points));
                        vector inward(Zero);
                        for (const label v : surf.localFaces()[f])
                            if (v != edges[e][0] && v != edges[e][1])
                                inward = points[v] - points[edges[e][0]];
                        inward = normalised(inward - (inward & axis) * axis);
                        direction = along * axis + Foam::sqrt(max(scalar(0), 1 - sqr(along))) * inward;

                        // Leave through the first edge crossed on the way out.
                        label exit = -1;
                        scalar step = GREAT;
                        for (const label next : faceEdges[f])
                        {
                            if (next == e)
                                continue;
                            // In-plane normal of the edge, away from the triangle.
                            const point& a = points[edges[next][0]];
                            vector normal(edges[next].vec(points) ^ (axis ^ inward));
                            if ((normal & (surf.localFaces()[f].centre(points) - a)) > 0)
                                normal = -normal;
                            const scalar speed = direction & normal;
                            if (speed <= VSMALL)
                                continue;
                            const scalar s = max(scalar(0), ((a - p) & normal) / speed);
                            if (s < step)
                            {
                                exit = next;
                                step = s;
                            }
                        }
                        if (exit == -1)
                            break;
                        p += step * direction;
                        width += step;
                        e = exit;
                        along = direction & edges[e].unitVec(points);
                        if (sharp[e])
                            break;
                        f = edgeFaces[e][0] == f ? edgeFaces[e][1] : edgeFaces[e][0];
                    }
                    // Keep the width if both edges are parallel within 30 degrees, so
                    // the corner of a wide face does not count.
                    if (e != start && sharp[e] && width > VSMALL && width < limit && mag(along) < 0.5)
                    {
                        widths.append(width);
                        lengths.append(edges[start].mag(points) / 6); // 3 walks from each of 2 sides
                        paths.append(labelList(path));
                    }
                }
        }

        // From the finest level down, join the crossed triangles that need this
        // level or a finer one into strips, and keep the long and narrow strips.
        const scalar finest = level0Size / pow(2.0, maxLevel);
        labelList levelOfFace(surf.size(), -1);
        for (label pass = maxLevel; pass > 0; --pass)
        {
            labelList strip(surf.size(), -2); // -2 not crossed, -1 no strip yet
            forAll(widths, i) if (levelOf(widths[i]) >= pass) UIndirectList<label>(strip, paths[i]) = -1;
            label nStrips = 0;
            forAll(surf, seedFace)
            {
                if (strip[seedFace] != -1)
                    continue;
                DynamicList<label> front(1, seedFace);
                strip[seedFace] = nStrips;
                while (front.size())
                {
                    const label f = front.remove();
                    for (const label e : faceEdges[f])
                    {
                        if (sharp[e])
                            continue;
                        for (const label g : edgeFaces[e])
                        {
                            if (strip[g] == -1)
                            {
                                strip[g] = nStrips;
                                front.append(g);
                            }
                        }
                    }
                }
                ++nStrips;
            }

            // Length and area of each strip, and of its part without a level yet.
            scalarField length(nStrips, Zero), area(nStrips, Zero), newLength(nStrips, Zero), newArea(nStrips, Zero);
            forAll(widths, i)
            {
                const label g = strip[paths[i][0]];
                if (levelOf(widths[i]) < pass)
                    continue;
                length[g] += lengths[i];
                area[g] += lengths[i] * widths[i];
                // A walk from the short end of a strip runs along it.
                if (levelOfFace[paths[i][0]] != -1)
                    continue;
                newLength[g] += lengths[i];
                newArea[g] += lengths[i] * widths[i];
            }
            // A speck of the surface is not a thin edge.
            auto thin = [&](const label g) {
                return newLength[g] > 0 && length[g] >= minAspect * max(finest, area[g] / length[g]);
            };
            for (label g = 0; g < nStrips; ++g)
            {
                if (!thin(g))
                    continue;
                const scalar width = newArea[g] / newLength[g];
                const label level = levelOf(width);
                Info << "    " << names[s] << ": thin edge width " << width << " length " << newLength[g]
                     << " -> level " << level << " (" << width / (level0Size / pow(2.0, level)) << " cells across)" << endl;
            }
            forAll(widths, i)
            {
                const label g = strip[paths[i][0]];
                if (levelOf(widths[i]) < pass || !thin(g))
                    continue;
                for (const label f : paths[i])
                    if (levelOfFace[f] == -1)
                        levelOfFace[f] = levelOf(newArea[g] / newLength[g]);
            }
        }

        // Refine around a cap or knife edge, given as a surface.
        auto refineAround = [&](const triSurface& cap, const label level, const word& prefix) {
            const word capName(prefix + Foam::name(level) + "_" + names[s]);
            const fileName capFile(capName + ".stl");
            // Every rank derives the same cap; one writes it before any reads it.
            if (Pstream::master())
                cap.write(mesh.time().globalPath() / "constant" / "triSurface" / capFile);
            Pstream::barrier(UPstream::worldComm);

            geometryDict.add(capName, dictionary(IStringStream("type triSurfaceMesh; file \"" + capFile + "\";")()));
            const scalar distance = distanceCells * level0Size / pow(2.0, level);
            refinementRegions.add(
                capName,
                dictionary(IStringStream("mode distance; levels ((" + Foam::name(distance) + " " + Foam::name(level) + "));")()));
            ++nCaps;
        };
        // Thin edges that need the same level share one surface.
        for (label level = 1; level <= maxLevel; ++level)
        {
            boolList include(surf.size(), false);
            forAll(surf, f) include[f] = levelOfFace[f] == level;
            if (include.found(true))
                refineAround(surf.subsetMesh(include), level, "thinEdge");
        }

        // Knife edges, where the two sides meet at less than 30 degrees without
        // a cap. No level resolves them, so an even maxLevel along the edge
        // avoids changes of the cell size there. Group connected edges to
        // ignore short artefacts.
        labelList chain(identity(points.size()));
        auto root = [&](label p) {
            while (chain[p] != p)
                p = chain[p];
            return p;
        };
        DynamicList<label> knife;
        forAll(edges, e) if (edgeFaces[e].size() == 2 && (normals[edgeFaces[e][0]] & normals[edgeFaces[e][1]]) < -0.87)
        {
            knife.append(e);
            chain[root(edges[e][0])] = root(edges[e][1]);
        }
        scalarField total(points.size(), Zero);
        for (label e : knife)
            total[root(edges[e][0])] += edges[e].mag(points);
        // The surface format needs triangles, so give each edge a sliver.
        auto refineEdges = [&](const labelUList& lines, const label level, const word& prefix) {
            if (lines.empty())
                return;
            DynamicList<labelledTri> slivers;
            DynamicList<point> corners;
            scalar length = 0;
            for (label e : lines)
            {
                const point a(points[edges[e][0]]), b(points[edges[e][1]]);
                const vector out(normalised(normals[edgeFaces[e][0]] ^ (b - a)));
                slivers.append(labelledTri(corners.size(), corners.size() + 1, corners.size() + 2, 0));
                corners.append(a);
                corners.append(b);
                corners.append(0.5 * (a + b) + 0.01 * finest * out);
                length += mag(b - a);
            }
            Info << "    " << names[s] << ": " << prefix << " length " << length << " -> level " << level << endl;
            refineAround(triSurface(slivers, pointField(corners)), level, prefix);
        };
        DynamicList<label> lines;
        for (label e : knife)
            if (total[root(edges[e][0])] > minAspect * finest)
                lines.append(e);
        refineEdges(lines, maxLevel, "knifeEdge");

        // Intersection lines, where an open edge of this surface lies on
        // another one. The open edges on a symmetry plane do not.
        if (intersectionLevel >= 0)
        {
            lines.clear();
            forAll(edges, e) if (edgeFaces[e].size() == 1) lines.append(e);
            pointField middles(lines.size());
            forAll(lines, i) middles[i] = edges[lines[i]].centre(points);
            boolList shared(lines.size(), false);
            forAll(surfaces, other) if (other != s && lines.size())
            {
                List<pointIndexHit> hits;
                triSurfaceSearch(surfaces[other]).findNearest(middles, scalarField(lines.size(), sqr(0.1 * finest)), hits);
                forAll(hits, i) if (hits[i].hit()) shared[i] = true;
            }
            refineEdges(labelList(UIndirectList<label>(lines, findIndices(shared, true))), intersectionLevel, "intersection");
        }
    }
    Info << "Thin-edge capture added " << nCaps << " refinement surfaces" << nl << endl;
}
