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

qualityCheck::qualityCheck(const fvMesh& mesh, const qualityLimits& l)
    : limits(l), cells(mesh.nCells(), false)
{
    /*
        Description:
            Count and score the bad faces of a mesh, with the definitions of
            checkMesh. See prismQuality.H for the score.

        Input:
            mesh: the mesh
            l: limits above which a face is bad

        Output:
            members: the counts, the score, the worst values and the cells of the
                bad faces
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
        const bool coupled = !internal && mesh.boundaryMesh()[mesh.boundaryMesh().whichPatch(f)].coupled();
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
        if (turned || steep || skewed || uneven)
        {
            cells[c] = true;
            if (internal)
                cells[mesh.faceNeighbour()[f]] = true;
        }
        // Count each coupled face once.
        if (!master[f])
            continue;
        inverted += turned;
        angle += steep;
        skewness += skewed;
        ratio += uneven;
        if (turned)
            score += 4;
        if (steep)
            score += penalty(cosineOf(limits.angle) / cosineOf(degrees));
        if (skewed)
            score += 2 * penalty(skew()[f] / limits.skewness);
        if (uneven)
            score += penalty(jump / limits.ratio);
        maxAngle = max(maxAngle, degrees);
        maxSkewness = max(maxSkewness, skew()[f]);
        maxRatio = max(maxRatio, jump);
    }
    forAll(cells, c)
    {
        if (mesh.cellVolumes()[c] <= 0)
        {
            cells[c] = true;
            ++negative;
        }
    }
    for (label* n : {&negative, &inverted, &angle, &skewness, &ratio})
        reduce(*n, sumOp<label>());
    reduce(score, sumOp<scalar>());
    for (scalar* v : {&maxAngle, &maxSkewness, &maxRatio})
        reduce(*v, maxOp<scalar>());
}

bool qualityCheck::better(const qualityCheck& other) const
{
    /*
        Description:
            Compare two versions of the mesh: fewer negative volumes first, then
            at most two inverted faces or else fewer, then the lower score, then
            lower worst values.

        Input:
            other: check of the other version

        Output:
            return: true if this version is better
    */

    if (negative != other.negative)
        return negative < other.negative;
    // The solvers can run with up to two inverted faces, so those only add to the score.
    const label allowed = 2;
    if (max(inverted, allowed) != max(other.inverted, allowed))
        return inverted < other.inverted;
    if (score != other.score)
        return score < other.score;
    // Sum of the worst values relative to their limits.
    auto worst = [](const qualityCheck& q) {
        return q.maxAngle / q.limits.angle + q.maxSkewness / q.limits.skewness + q.maxRatio / q.limits.ratio;
    };
    return worst(*this) < worst(other);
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
