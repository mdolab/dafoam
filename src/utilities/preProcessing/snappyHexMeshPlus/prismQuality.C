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
    Evaluate prism limits and report whole-mesh quality.

\*---------------------------------------------------------------------------*/

#include "prismQuality.H"
#include "polyMeshTools.H"
#include "unitConversion.H"
#include "syncTools.H"

namespace Foam
{
namespace
{
// Remote cell volumes for coupled faces; physical boundaries have no neighbour.
scalarField outsideVolumes(const fvMesh& mesh)
{
    scalarField v(mesh.nBoundaryFaces());
    forAll(v, b)
        v[b] = mesh.cellVolumes()[mesh.faceOwner()[mesh.nInternalFaces() + b]];
    syncTools::swapBoundaryFaceList(mesh, v);
    return v;
}

scalar ratio(scalar a, scalar b)
{
    return min(a, b) > VSMALL ? max(a, b) / min(a, b) : GREAT;
}
}

// Read once per run so the distance reference stays fixed across quality retries.
prismLimits::prismLimits(const dictionary& dict)
{
    maxBatchRetries = dict.getOrDefault<label>("maxRetries", 8);
    // Reserve bit zero for the wall in the 64-bit subdivision mask.
    target = dict.get<label>("targetLayers");
    growth = dict.get<scalar>("growthRatio");
    firstLayerThickness = dict.getOrDefault<scalar>("firstLayerThickness", -1);
    if (target < 2 || target > 64 || !std::isfinite(growth) || growth <= 0
        || !std::isfinite(firstLayerThickness) || firstLayerThickness == 0)
        FatalIOErrorInFunction(dict)
            << "Expected targetLayers in [2, 64], positive growthRatio and a finite "
            << "nonzero firstLayerThickness (negative for automatic)" << exit(FatalIOError);
    volumeRatio = dict.getOrDefault<scalar>("maxAdjacentVolumeRatio", GREAT);
    faces = dict.getOrDefault<label>("maxFacesPerCell", labelMax);
    minDistanceRatio = dict.getOrDefault<scalar>("minWallDistanceRatio", 0);
    maxDistanceRatio = dict.getOrDefault<scalar>("maxWallDistanceRatio", GREAT);
    if (!(volumeRatio >= 1 && std::isfinite(volumeRatio) && faces >= 4 && maxBatchRetries >= 0
          && minDistanceRatio >= 0 && minDistanceRatio <= 1 && maxDistanceRatio >= 1
          && std::isfinite(maxDistanceRatio)))
        FatalIOErrorInFunction(dict) << "Invalid prism limits: require volume ratio >= 1, faces >= 4, "
                                     << "nonnegative maxRetries and distance ratios bracketing the target" << exit(FatalIOError);
}

scalar wallDistance(const fvMesh& mesh, label f)
{
    const vector& area = mesh.faceAreas()[f];
    return mag((mesh.cellCentres()[mesh.faceOwner()[f]] - mesh.faceCentres()[f]) & area) / max(mag(area), VSMALL);
}

boolList smallNeighbours(const fvMesh& mesh, scalar limit)
{
    boolList small(mesh.nCells(), false);
    if (limit == GREAT)
        return small;
    const auto& v = mesh.cellVolumes();
    for (label f = 0; f < mesh.nInternalFaces(); ++f)
    {
        const label a = mesh.faceOwner()[f], b = mesh.faceNeighbour()[f];
        if (v[a] > limit * v[b])
            small[b] = true;
        if (v[b] > limit * v[a])
            small[a] = true;
    }
    // Each rank marks only its own smaller cells.
    const auto remote = outsideVolumes(mesh);
    for (const polyPatch& patch : mesh.boundaryMesh())
        if (patch.coupled())
            forAll(patch, j)
            {
                const label f = patch.start() + j, c = mesh.faceOwner()[f];
                if (remote[f - mesh.nInternalFaces()] > limit * v[c])
                    small[c] = true;
            }
    return small;
}

// Report the remaining defects separately from the standard checkMesh tests.
void prismLimits::report(const fvMesh& mesh, const labelUList& walls, scalar peakRatio) const
{
    if (volumeRatio == GREAT && faces == labelMax && !reference)
        return;
    label complex = 0, near = 0, far = 0;
    if (faces < labelMax)
        for (const cell& c : mesh.cells())
            complex += c.size() > faces;
    for (label f : walls)
    {
        const scalar d = wallDistance(mesh, f);
        near += d < minimum();
        far += d > maximum();
    }
    reduce(complex, sumOp<label>());
    reduce(near, sumOp<label>());
    reduce(far, sumOp<label>());
    if (faces < labelMax)
        Info << "    cells above " << faces << ": " << complex << nl;
    if (reference && (minDistanceRatio > 0 || maxDistanceRatio < GREAT))
    {
        Info << nl << "Wall distance (m) outside configured bounds (wall faces):";
        if (minDistanceRatio > 0)
            Info << nl << "    below " << minimum() << ": " << near;
        if (maxDistanceRatio < GREAT)
            Info << nl << "    above " << maximum() << ": " << far;
        Info << endl;
    }
    if (peakRatio > volumeRatio || complex || near || far)
        Warning << "Final mesh exceeds configured prism limits" << endl;
}

scalar reportMeshStatistics(const fvMesh& mesh, const char* stage, bool detailed, scalar ratioLimit)
{
    const auto remote = outsideVolumes(mesh);
    // Count each coupled face once, but update the local cell on both ranks.
    const auto master = syncTools::getMasterFaces(mesh);
    // Use the same geometry fields as checkMesh. Count processor interfaces
    // once, including when the local owner is on the non-master side.
    const auto ortho = polyMeshTools::faceOrthogonality(mesh, mesh.faceAreas(), mesh.cellCentres());
    const scalar severe = Foam::cos(degToRad(70.0));
    scalar minCos = 1, sumCos = 0;
    label highAngles = 0;
    const scalarField limits = detailed ? scalarField({2, 5, 10, 20, 50, 100})
                                        : scalarField(ratioLimit < GREAT ? 1 : 0, ratioLimit);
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
        if (detailed)
            Info << "> " << limits[i] << tab << jumps[i] << tab << affected[i] << nl;
        else
            Info << nl << "Volume ratio > " << limits[i] << ":" << nl
                 << "    shared faces      " << jumps[i] << nl
                 << "    distinct cells    " << affected[i] << nl;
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
    return global;
}
}
