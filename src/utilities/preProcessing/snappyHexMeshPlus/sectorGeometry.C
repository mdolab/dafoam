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
    Generate far-field STL geometry, prepare rotational cyclic patches,
    and synchronize the motion of paired cut points.

\*---------------------------------------------------------------------------*/

#include "sectorGeometry.H"
#include "OFstream.H"
#include "fvMeshTools.H"
#include "polyModifyFace.H"
#include "polyTopoChange.H"
#include "unitConversion.H"
#include "triSurface.H"
#include "processorCyclicPolyPatch.H"
#include "syncTools.H"

namespace Foam
{
namespace
{
// Express angles about the shaft, measured from the projected reference direction.
struct frame
{
    point origin;
    vector axis, radial, tangent;
    explicit frame(const dictionary& d)
        : origin(d.get<point>("origin")), axis(d.get<vector>("axis")),
          radial(d.get<vector>("referenceDirection"))
    {
        if (mag(axis) < SMALL)
            FatalIOErrorInFunction(d) << "Zero axis" << exit(FatalIOError);
        axis.normalise();
        radial -= axis * (axis & radial);
        if (mag(radial) < SMALL)
            FatalIOErrorInFunction(d) << "referenceDirection is parallel to axis" << exit(FatalIOError);
        radial.normalise();
        tangent = axis ^ radial;
    }
    point at(scalar x, scalar r, scalar angle) const
    {
        return origin + x * axis + r * (Foam::cos(angle) * radial + Foam::sin(angle) * tangent);
    }
};

// Write oriented ASCII STL facets so OpenFOAM retains boundary region names.
void writeFacet(Ostream& os, const point& a, const point& b, const point& c)
{
    const vector normal = normalised((b - a) ^ (c - a));
    os << "facet normal " << normal.x() << ' ' << normal.y() << ' ' << normal.z()
       << "\nouter loop\n";
    for (const point& p : {a, b, c})
        os << "vertex " << p.x() << ' ' << p.y() << ' ' << p.z() << '\n';
    os << "endloop\nendfacet\n";
}
}

void writeFarField(const fvMesh& mesh, const dictionary& controls)
{
    const dictionary* d = controls.findDict("farField");
    const dictionary* sector = controls.findDict("cyclicSector");
    const fileName dir(mesh.time().globalPath() / "constant" / "triSurface");
    if (d && Pstream::master())
    {
        mkDir(dir);
        const frame f(*d);
        const word shape(d->get<word>("shape"));
        const scalar radius = d->get<scalar>("radius");
        const bool spherical = shape == "sphere" || shape == "semiSphere";
        const bool segment = shape == "cylinderSegment";
        if (!(spherical || segment || shape == "cylinder"))
            FatalIOErrorInFunction(*d) << "Unknown shape " << shape << exit(FatalIOError);
        const scalar start = segment ? d->get<scalar>("startAngle") : 0;
        const scalar sweep = segment ? d->get<scalar>("endAngle") - start : 360;
        const label n = d->getOrDefault<label>("segments", 96);
        if (!(radius > 0 && sweep > 0 && sweep <= 360 && n >= 3))
            FatalIOErrorInFunction(*d) << "Invalid radius, angle span or segments" << exit(FatalIOError);
        const bool closedRing = sweep == 360;
        const scalar x0 = spherical ? 0 : d->get<scalar>("axialMin");
        const scalar x1 = spherical ? 0 : d->get<scalar>("axialMax");
        if (!spherical && !(x1 > x0))
            FatalIOErrorInFunction(*d) << "Require axialMin < axialMax" << exit(FatalIOError);
        OFstream os(dir / "farField.stl");
        os.precision(17);
        // Use identical seam and pole coordinates for a watertight triangulation.
        auto angle = [&](label j) {
            return degToRad(start + sweep * ((closedRing ? j % n : j) / scalar(n)));
        };
        auto ring = [&](scalar x, scalar r, label j) {
            return f.at(x, r, angle(j));
        };
        if (spherical)
        {
            const bool half = shape == "semiSphere";
            const label rows = max(label(2), n / (half ? 4 : 2));
            auto p = [&](label i, label j) -> point {
                if (!i)
                    return f.origin + radius * f.axis;
                if (i == rows)
                    return half ? ring(0, radius, j) : f.origin - radius * f.axis;
                const scalar phi = degToRad((half ? 90.0 : 180.0) * i / rows);
                return ring(radius * Foam::cos(phi), radius * Foam::sin(phi), j);
            };
            os << "solid outer\n";
            for (label i = 0; i < rows; ++i)
                for (label j = 0; j < n; ++j)
                {
                    if (i)
                        writeFacet(os, p(i, j), p(i + 1, j + 1), p(i, j + 1));
                    if (half || i + 1 < rows)
                        writeFacet(os, p(i, j), p(i + 1, j), p(i + 1, j + 1));
                }
            os << "endsolid outer\n";
            if (half)
            {
                os << "solid base\n";
                for (label j = 0; j < n; ++j)
                    writeFacet(os, f.origin, p(rows, j + 1), p(rows, j));
                os << "endsolid base\n";
            }
        }
        else
        {
            const point a = f.origin + x0 * f.axis, b = f.origin + x1 * f.axis;
            for (const word name : {word("inlet"), word("outlet"), word("outer")})
            {
                os << "solid " << name << '\n';
                for (label j = 0; j < n; ++j)
                {
                    const point u = ring(x0, radius, j), v = ring(x0, radius, j + 1);
                    const point w = ring(x1, radius, j), q = ring(x1, radius, j + 1);
                    if (name == "inlet")
                        writeFacet(os, a, v, u);
                    else if (name == "outlet")
                        writeFacet(os, b, w, q);
                    else
                    {
                        writeFacet(os, u, v, q);
                        writeFacet(os, u, q, w);
                    }
                }
                os << "endsolid " << name << '\n';
            }
            if (!closedRing)
            {
                for (label side = 0; side < 2; ++side)
                {
                    const word name(side ? "cutEnd" : "cutStart");
                    const point u = ring(x0, radius, side * n), v = ring(x1, radius, side * n);
                    os << "solid " << name << '\n';
                    if (side)
                    {
                        writeFacet(os, a, b, v);
                        writeFacet(os, a, v, u);
                    }
                    else
                    {
                        writeFacet(os, a, u, v);
                        writeFacet(os, a, v, b);
                    }
                    os << "endsolid " << name << '\n';
                }
            }
        }
        Info << "Wrote " << os.name() << endl;
    }
    if (sector && Pstream::master())
    {
        // The cyclic faces belong to the background mesh. Only physical regions
        // of the watertight input participate in intersection and snapping.
        const fileName source(sector->getOrDefault<fileName>("surface", "farField.stl"));
        if (source == "sectorPhysical.stl")
            FatalIOErrorInFunction(*sector) << "Reserved output name sectorPhysical.stl" << exit(FatalIOError);
        const triSurface surface(dir / source);
        const wordList cuts(sector->getOrDefault<wordList>("cutRegions", wordList({"cutStart", "cutEnd"})));
        boolList keep(surface.size(), true);
        wordHashSet removed;
        forAll(surface, i)
        {
            const word& region = surface.patches()[surface[i].region()].name();
            if (cuts.found(region))
            {
                keep[i] = false;
                removed.insert(region);
            }
        }
        if (removed.size() != 2 || cuts.size() != 2 || !keep.found(true))
            FatalIOErrorInFunction(*sector) << "Expected two cut regions and physical faces in " << source << exit(FatalIOError);
        triSurface physical(surface.subsetMesh(keep));
        // Drop empty region headers too, since snappy creates patches for them.
        labelList newRegion(surface.patches().size(), -1);
        DynamicList<geometricSurfacePatch> patches;
        forAll(surface.patches(), i) if (!cuts.found(surface.patches()[i].name()))
        {
            newRegion[i] = patches.size();
            patches.append(surface.patches()[i]);
        }
        for (labelledTri& facet : physical)
            facet.region() = newRegion[facet.region()];
        physical.patches().transfer(patches);
        physical.write(dir / "sectorPhysical.stl", true);
    }
    Pstream::barrier(UPstream::worldComm);
}

void sectorFvMesh::movePoints(const pointField& proposed)
{
    if (!sector_)
    {
        fvMesh::movePoints(proposed);
        return;
    }
    const frame f(*sector_);
    const wordList names(sector_->get<wordList>("patches"));
    boolList onCut(nPoints(), false);
    for (const polyPatch& pp : boundaryMesh())
    {
        const auto* proc = isA<processorCyclicPolyPatch>(pp);
        if (names.found(proc ? proc->referPatchName() : pp.name()))
            for (label p : pp.meshPoints())
                onCut[p] = true;
    }
    syncTools::syncPointList(*this, onCut, orEqOp<bool>(), false);
    const scalar tol = SMALL * mag(bounds().span());
    scalarField axial(nPoints(), GREAT), radius(nPoints(), GREAT);
    vectorField radial(nPoints(), Zero);
    // Axial and radial coordinates are scalars in both periodic frames.
    // Reconcile the proposals before OpenFOAM evaluates moved face areas.
    forAll(onCut, i)
    {
        if (!onCut[i])
            continue;
        const vector old = points()[i] - f.origin;
        radial[i] = old - f.axis * (old & f.axis);
        if (mag(radial[i]) > tol)
            radial[i].normalise();
        else
            radial[i] = Zero;
        const vector next = proposed[i] - f.origin;
        axial[i] = next & f.axis;
        radius[i] = next & radial[i];
    }
    syncTools::syncPointList(*this, axial, minEqOp<scalar>(), GREAT);
    syncTools::syncPointList(*this, radius, minEqOp<scalar>(), GREAT);
    pointField constrained(proposed);
    forAll(onCut, i) if (onCut[i]) constrained[i] = f.origin + axial[i] * f.axis + radius[i] * radial[i];
    fvMesh::movePoints(constrained);
}

void prepareCyclicSector(fvMesh& mesh, const dictionary& sector)
{
    if (Pstream::parRun())
        FatalIOErrorInFunction(sector) << "Prepare the cube before decomposition" << exit(FatalIOError);
    const frame f(sector);
    const scalar start = sector.get<scalar>("startAngle");
    const scalar span = sector.get<scalar>("endAngle") - start;
    const wordList names(sector.get<wordList>("patches"));
    if (names.size() != 2 || names[0] == names[1] || !(span > 0 && span < 360))
        FatalIOErrorInFunction(sector) << "Require two distinct patches and span in (0,360)" << exit(FatalIOError);
    const boundBox box(mesh.points(), false);
    const point mid = box.centre();
    const scalar tol = 1e-9 * mag(box.span());
    // Local x is axial, local y is radial at startAngle, local z rises
    // from the bottom of the cube. Both halves share the bottom centreline.
    labelList side(mesh.nFaces() - mesh.nInternalFaces(), -1);
    label count[2] = {0, 0};
    for (label i = mesh.nInternalFaces(); i < mesh.nFaces(); ++i)
    {
        const face& face = mesh.faces()[i];
        bool bottom = true;
        scalar lo = GREAT, hi = -GREAT;
        for (label v : face)
        {
            const point& p = mesh.points()[v];
            bottom &= mag(p.z() - box.min().z()) < tol;
            lo = min(lo, p.y() - mid.y());
            hi = max(hi, p.y() - mid.y());
        }
        if (!bottom)
            continue;
        if (lo < -tol && hi > tol)
            FatalIOErrorInFunction(sector) << "Use an even number of transverse (y) cells" << exit(FatalIOError);
        const label s = hi > tol ? 0 : 1;
        side[i - mesh.nInternalFaces()] = s;
        ++count[s];
    }
    if (!count[0] || count[0] != count[1])
        FatalIOErrorInFunction(sector) << "Unmatched cube bottom halves" << exit(FatalIOError);
    pointField pts(mesh.points());
    for (point& p : pts)
    {
        const scalar y = p.y() - mid.y(), z = p.z() - box.min().z();
        p = f.at(p.x() - mid.x(), Foam::sqrt(y * y + z * z), degToRad(start) + Foam::atan2(z, y) * span / 180);
    }
    mesh.movePoints(pts);
    label ids[2];
    for (label s = 0; s < 2; ++s)
    {
        dictionary d;
        d.add("type", word("cyclic"));
        d.add("transform", word("rotational"));
        d.add("rotationAxis", f.axis);
        d.add("rotationCentre", f.origin);
        d.add("neighbourPatch", names[1 - s]);
        d.add("nFaces", 0);
        d.add("startFace", mesh.nFaces());
        if (mesh.boundaryMesh().findPatchID(names[s]) >= 0)
            FatalIOErrorInFunction(sector) << "Start with a fresh cube" << exit(FatalIOError);
        auto pp = polyPatch::New(names[s], d, 0, mesh.boundaryMesh());
        ids[s] = fvMeshTools::addPatch(mesh, pp(), dictionary(), fvPatchFieldBase::calculatedType(), true);
    }
    polyTopoChange change(mesh);
    forAll(side, j)
    {
        if (side[j] < 0)
            continue;
        const label i = j + mesh.nInternalFaces();
        change.setAction(polyModifyFace(mesh.faces()[i], i, mesh.faceOwner()[i], -1, false, ids[side[j]], false, -1, false));
    }
    const fileName instance(mesh.facesInstance());
    auto map = change.changeMesh(mesh, true);
    if (map().hasMotionPoints())
        mesh.movePoints(map().preMotionPoints());
    mesh.updateMesh(map());
    mesh.clearOut(); // Discard meshPhi for the transient background motion.
    mesh.moving(false);
    mesh.setInstance(instance);
    if (!mesh.write())
        FatalErrorInFunction << "Cannot write sector mesh" << exit(FatalError);
    Info << "Prepared " << count[0] << " conformal cyclic face pairs" << endl;
}
}
