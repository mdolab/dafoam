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
    Report the size and quality of the whole mesh.

\*---------------------------------------------------------------------------*/

#include "prismQuality.H"
#include "polyMeshTools.H"
#include "primitiveMeshTools.H"
#include "unitConversion.H"
#include "syncTools.H"
#include "wallPolyPatch.H"

namespace Foam
{
namespace
{
scalarField outsideVolumes(const fvMesh& mesh)
{
    /*
        Description:
            Get the volume of the cell on the other side of each boundary face.
            Only coupled faces have one.

        Input:
            mesh: the mesh

        Output:
            return: volume per boundary face; not meaningful on physical boundaries
    */

    scalarField v(mesh.nBoundaryFaces());
    forAll(v, b)
        v[b] = mesh.cellVolumes()[mesh.faceOwner()[mesh.nInternalFaces() + b]];
    syncTools::swapBoundaryFaceList(mesh, v);
    return v;
}

scalar ratio(scalar a, scalar b)
{
    /*
        Description:
            Compute the ratio of the larger to the smaller of two values.

        Input:
            a, b: the values, such as cell volumes

        Output:
            return: the ratio, at least 1; GREAT if a value is not positive
    */

    return min(a, b) > VSMALL ? max(a, b) / min(a, b) : GREAT;
}

scalar penalty(scalar excess)
{
    /*
        Description:
            Score a bad value: 0 at the limit and 1 at twice the limit. It is
            capped, so that one broken face stays finite.

        Input:
            excess: the value divided by its limit

        Output:
            return: the score
    */

    return std::log2(clamp(excess, scalar(1), scalar(1000)));
}
}

bool isFlat(const face& f, const pointField& x, bool wall)
{
    /*
        Description:
            Check if a face has no area, because its points lie on one line. Its
            normal is undefined, and the flow solver then fails. The side faces of
            the prisms are thin on purpose, so their limit is far lower than the
            one of the wall faces.

        Input:
            f: the face
            x: mesh points
            wall: true for a wall face

        Output:
            return: true if the face has no area
    */

    scalar longest = 0;
    forAll(f, i) longest = max(longest, magSqr(x[f.nextLabel(i)] - x[f[i]]));
    return f.mag(x) <= (wall ? 1e-4 : 1e-6) * longest;
}

qualityCheck::qualityCheck(const fvMesh& mesh, const qualityLimits& l)
    : limits(l), cost(mesh.nCells(), Zero)
{
    /*
        Description:
            Count and score the bad faces of a mesh, with the definitions of
            checkMesh. See prismQuality.H for the score.

        Input:
            mesh: the mesh
            l: limits above which a face is bad

        Output:
            members: the counts, the score, the worst values and the cost of each
                cell
    */

    const auto master = syncTools::getMasterFaces(mesh);
    const auto remote = outsideVolumes(mesh);
    const auto cosine = polyMeshTools::faceOrthogonality(mesh, mesh.faceAreas(), mesh.cellCentres());
    const auto skew = polyMeshTools::faceSkewness(mesh, mesh.points(), mesh.faceCentres(), mesh.faceAreas(), mesh.cellCentres());
    // The floor caps the score of faces at 90 degrees or more.
    auto cosineOf = [](scalar degrees) {
        return max(Foam::cos(degToRad(degrees)), scalar(1e-3));
    };
    scalarField own, nei;
    primitiveMeshTools::facePyramidVolume(mesh, mesh.points(), mesh.cellCentres(), own, nei);
    forAll(mesh.faces(), f)
    {
        const bool internal = mesh.isInternalFace(f);
        const label c = mesh.faceOwner()[f];
        const label k = mesh.boundaryMesh().whichPatch(f);
        const bool coupled = !internal && mesh.boundaryMesh()[k].coupled();
        const scalar volume = mesh.cellVolumes()[c];
        scalar degrees = 0, jump = 1;
        if (internal || coupled)
        {
            degrees = radToDeg(Foam::acos(clamp(cosine()[f], scalar(-1), scalar(1))));
            jump = Foam::ratio(volume, internal ? mesh.cellVolumes()[mesh.faceNeighbour()[f]] : remote[f - mesh.nInternalFaces()]);
        }
        // Same limit of the face pyramids as checkMesh.
        const bool turned = own[f] < -SMALL || (internal && nei[f] < -SMALL);
        const bool steep = degrees > limits.angle, skewed = skew()[f] > limits.skewness, uneven = jump > limits.ratio;
        const bool noArea = isFlat(mesh.faces()[f], mesh.points(), !internal && isA<wallPolyPatch>(mesh.boundaryMesh()[k]));
        scalar points = 4 * turned + 4 * noArea;
        if (steep)
            points += penalty(cosineOf(limits.angle) / cosineOf(degrees));
        if (skewed)
            points += 2 * penalty(skew()[f] / limits.skewness);
        if (uneven)
            points += penalty(jump / limits.ratio);
        const vector half = 0.5 * vector(noArea, turned, points);
        cost[c] += half;
        if (internal)
            cost[mesh.faceNeighbour()[f]] += half;
        else if (!coupled)
            cost[c] += half;
        // Count each coupled face once.
        if (!master[f])
            continue;
        inverted += turned;
        flat += noArea;
        angle += steep;
        skewness += skewed;
        ratio += uneven;
        score += points;
        maxAngle = max(maxAngle, degrees);
        maxSkewness = max(maxSkewness, skew()[f]);
        maxRatio = max(maxRatio, jump);
    }
    forAll(cost, c)
    {
        if (mesh.cellVolumes()[c] <= 0)
        {
            cost[c].x() += 1;
            ++negative;
        }
    }
    for (label* n : {&negative, &inverted, &flat, &angle, &skewness, &ratio})
        reduce(*n, sumOp<label>());
    reduce(score, sumOp<scalar>());
    for (scalar* v : {&maxAngle, &maxSkewness, &maxRatio})
        reduce(*v, maxOp<scalar>());
}

void reportMeshStatistics(const fvMesh& mesh, const char* stage, bool detailed)
{
    /*
        Description:
            Print the quality and the topology of the mesh.

        Input:
            mesh: the mesh
            stage: text for the headings, such as "on final mesh"
            detailed: true: also print full histograms
    */

    const auto remote = outsideVolumes(mesh);
    // Count each coupled face once, but update the local cell on both ranks.
    const auto master = syncTools::getMasterFaces(mesh);
    // Use the same geometry fields as checkMesh. Count processor interfaces
    // once, including when the local owner is on the non-master side.
    const auto ortho = polyMeshTools::faceOrthogonality(mesh, mesh.faceAreas(), mesh.cellCentres());
    const scalar severe = Foam::cos(degToRad(70.0));
    scalar minCos = 1, sumCos = 0;
    label highAngles = 0;
    const scalarField limits = detailed ? scalarField({2, 5, 10, 20, 50, 100}) : scalarField();
    labelList jumps(limits.size(), Zero), affected(limits.size(), Zero);
    scalarField worst(mesh.nCells(), Zero);
    label pairs = 0;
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
        if (!limits.empty())
        {
            scalar& owner = worst[mesh.faceOwner()[f]];
            owner = max(owner, jump);
            if (mesh.isInternalFace(f))
            {
                scalar& neighbour = worst[mesh.faceNeighbour()[f]];
                neighbour = max(neighbour, jump);
            }
        }
        if (master[f])
        {
            ++pairs;
            minCos = min(minCos, ortho()[f]);
            sumCos += ortho()[f];
            highAngles += ortho()[f] < severe;
            forAll(limits, i)
                jumps[i] += jump > limits[i];
        }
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

    // A cell can touch several large jumps. Count it only once per threshold.
    const auto& cells = mesh.cells();
    label maxFaces = 0;
    forAll(cells, c)
    {
        maxFaces = max(maxFaces, cells[c].size());
        forAll(limits, i)
            affected[i] += worst[c] > limits[i];
    }
    reduce(pairs, sumOp<label>());
    reduce(maxFaces, maxOp<label>());
    const label total = returnReduce(mesh.nCells(), sumOp<label>());
    Info << nl << "Mesh size:" << nl
         << "    cells                                " << total << nl
         << "    shared faces (internal + coupled)    " << pairs << nl;
    reduce(minCos, minOp<scalar>());
    reduce(sumCos, sumOp<scalar>());
    reduce(highAngles, sumOp<label>());
    auto degrees = [](scalar cosine) {
        return radToDeg(Foam::acos(clamp(cosine, scalar(-1), scalar(1))));
    };
    if (pairs)
        Info << nl << "Non-orthogonality (degrees):" << nl
             << "    max               " << degrees(minCos) << nl
             << "    average           " << degrees(sumCos / pairs) << nl
             << "    faces above 70    " << highAngles << nl;

    // Keep OpenFOAM diagnostics for invalid volumes.
    const auto& volumes = mesh.cellVolumes();
    const scalar minVolume = gMin(volumes);
    Info << nl << "Cell volume:" << nl
         << "    min      " << minVolume << nl
         << "    max      " << gMax(volumes) << nl
         << "    total    " << gSum(volumes) << nl << nl;
    if (minVolume <= VSMALL)
        mesh.checkCellVolumes(true);
    mesh.checkFaceSkewness(true);
    Info << nl << "Adjacent cell volume ratio " << stage << ":" << nl
         << "    max         " << global << nl
         << "    location    " << where << nl;
    if (detailed)
        Info << "Volume ratio (larger/smaller)    shared faces    distinct cells" << nl;
    forAll(limits, i)
    {
        reduce(jumps[i], sumOp<label>());
        reduce(affected[i], sumOp<label>());
        Info << "> " << limits[i] << tab << jumps[i] << tab << affected[i] << nl;
    }

    // Include physical boundary faces in each cell's topology.
    labelList counts(maxFaces + 1, Zero);
    for (const cell& c : cells)
        ++counts[c.size()];
    Pstream::listCombineReduce(counts, plusEqOp<label>());
    scalar sum = 0;
    if (detailed)
        Info << "Faces per cell    cell count" << nl;
    forAll(counts, n) if (counts[n])
    {
        sum += scalar(n) * counts[n];
        if (detailed)
            Info << n << tab << counts[n] << nl;
    }
    Info << nl << "Faces per cell:" << nl
         << "    max     " << maxFaces << nl
         << "    mean    " << sum / max(total, label(1)) << endl;
}
}
