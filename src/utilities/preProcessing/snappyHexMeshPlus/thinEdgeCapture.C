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
#include "IStringStream.H"
#include "Map.H"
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
    const scalar featureCos = Foam::cos(Foam::degToRad(captureDict.getOrDefault<scalar>("featureAngle", 60)));
    const scalar capCells = captureDict.getOrDefault<scalar>("capCells", 2);
    const scalar minAspect = captureDict.getOrDefault<scalar>("minAspectRatio", 50);
    const scalar maxWidth = captureDict.getOrDefault<scalar>("maxCapWidth", GREAT);
    const scalar distanceCells = captureDict.getOrDefault<scalar>("distanceCells", 2);
    const label maxLevel = captureDict.getOrDefault<label>("maxLevel", 14);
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

    label nCaps = 0;
    forAll(names, s)
    {
        const triSurface surf(mesh.time().globalPath() / "constant" / "triSurface" / files[s]);
        const edgeList& edges = surf.edges();
        const labelListList& edgeFaces = surf.edgeFaces();
        const vectorField& normals = surf.faceNormals();
        const pointField& points = surf.localPoints();

        // Sharp or open edges bound the candidate groups.
        boolList sharp(edges.size(), false);
        forAll(edges, e)
        {
            const labelList& ef = edgeFaces[e];
            sharp[e] = ef.size() != 2 || (normals[ef[0]] & normals[ef[1]]) < featureCos;
        }

        // Group faces connected across smooth edges.
        labelList group(surf.size(), -1);
        label nGroups = 0;
        const labelListList& faceEdges = surf.faceEdges();
        forAll(surf, seedFace)
        {
            if (group[seedFace] != -1)
                continue;
            DynamicList<label> front(1, seedFace);
            group[seedFace] = nGroups;
            while (front.size())
            {
                const label f = front.remove();
                for (const label e : faceEdges[f])
                {
                    if (sharp[e])
                        continue;
                    for (const label g : edgeFaces[e])
                    {
                        if (group[g] == -1)
                        {
                            group[g] = nGroups;
                            front.append(g);
                        }
                    }
                }
            }
            ++nGroups;
        }

        // Area and bounding length of each group give its mean width and length.
        scalarField area(nGroups, Zero), perimeter(nGroups, Zero);
        forAll(surf, f) area[group[f]] += surf[f].mag(surf.points());
        forAll(edges, e)
        {
            if (!sharp[e])
                continue;
            const scalar length = edges[e].mag(points);
            // An edge between two faces of one group bounds it on both sides.
            for (const label f : edgeFaces[e])
                perimeter[group[f]] += length;
        }

        // Caps that need the same level share one surface.
        Map<DynamicList<label>> capsByLevel;
        labelList levelOfGroup(nGroups, -1);
        for (label g = 0; g < nGroups; ++g)
        {
            if (perimeter[g] <= 0 || area[g] <= 0)
                continue;
            const scalar width = 2 * area[g] / perimeter[g];
            const scalar length = 0.5 * perimeter[g];
            if (length < minAspect * width || width > maxWidth)
                continue;
            const label level = max(label(0), label(std::ceil(std::log2(capCells * level0Size / width) - std::log2(1.07))));
            // A sliver that even maxLevel cannot resolve is a surface artefact, not a thin edge.
            if (level > maxLevel)
            {
                Info << "    " << names[s] << ": skipped cap width " << width << " length " << length
                     << " (needs level " << level << " > maxLevel " << maxLevel << ")" << endl;
                continue;
            }
            levelOfGroup[g] = level;
            capsByLevel(level).append(g);
            Info << "    " << names[s] << ": cap width " << width << " length " << length
                 << " -> level " << level << " (" << width / (level0Size / pow(2.0, level)) << " cells across)" << endl;
        }

        forAllConstIters(capsByLevel, iter)
        {
            const label level = iter.key();
            boolList include(surf.size(), false);
            forAll(surf, f) include[f] = levelOfGroup[group[f]] == level;
            const word capName("thinEdge" + Foam::name(level) + "_" + names[s]);
            const fileName capFile(capName + ".stl");
            // Every rank derives the same cap; one writes it before any reads it.
            if (Pstream::master())
                surf.subsetMesh(include).write(mesh.time().globalPath() / "constant" / "triSurface" / capFile);
            Pstream::barrier(UPstream::worldComm);

            geometryDict.add(capName, dictionary(IStringStream("type triSurfaceMesh; file \"" + capFile + "\";")()));
            const scalar distance = distanceCells * level0Size / pow(2.0, level);
            refinementRegions.add(
                capName,
                dictionary(IStringStream("mode distance; levels ((" + Foam::name(distance) + " " + Foam::name(level) + "));")()));
            ++nCaps;
        }
    }
    Info << "Thin-edge capture added " << nCaps << " refinement surfaces" << nl << endl;
}
