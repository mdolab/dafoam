/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    OpenFOAM: The Open Source CFD Toolbox

    Copyright (C): 2011-2016 OpenFOAM Foundation

    OpenFOAM License:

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

\*---------------------------------------------------------------------------*/

#include "turboMixingPlaneFvPatchField.H"
#include "addToRunTimeSelectionTable.H"
#include "fvPatchFieldMapper.H"
#include "volFields.H"
#include "DAMacroFunctions.H"
#include <type_traits>
#include <cmath>

namespace Foam
{

// * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * * //

template<class Type>
void turboMixingPlaneFvPatchField<Type>::initializeGeometry(const fvPatch& neighbour)
{
    // Both directions use identical hub and tip radii, even when the
    // vertices of the two nonconformal patches differ slightly.
    scalar hub = GREAT, tip = 0;
    const auto includeRadii = [&](const fvPatch& patch) {
        for (const point& p : patch.patch().localPoints())
        {
            const scalar r = mag(axis_ ^ (p - origin_));
            hub = min(hub, r);
            tip = max(tip, r);
        }
    };
    includeRadii(neighbour);
    includeRadii(this->patch());
    reduce(hub, minOp<scalar>());
    reduce(tip, maxOp<scalar>());
    if (tip - hub <= SMALL)
    {
        FatalErrorInFunction << "Invalid radial extent on " << this->patch().name() << exit(FatalError);
    }

    // Intersect the unwrapped face with the shared annular ribbons.
    // In (theta, r^2/2), area is dtheta d(r^2/2). Measure the fraction
    // here, then use the actual FV face area for conservative transfer.
    // Only passive overlap fractions are cached. The active face areas,
    // cylindrical bases and field values are evaluated on every AD pass.
    auto passive = [](const scalar& value)
    {
        double result;
        assignValueCheckAD(result, value);
        return result;
    };
    const double r0 = passive(hub);
    const double dr = (passive(tip) - r0) / nBands_;
    const auto intersect = [&](const fvPatch& patch, Overlaps& weights)
    {
        const auto& faces = patch.patch().localFaces();
        const auto& points = patch.patch().localPoints();
        weights.setSize(faces.size());
        forAll(faces, i)
        {
            const face& f = faces[i];
            const vector ref = axis_ ^ (patch.Cf()[i] - origin_);
            List<double> theta(f.size()), height(f.size());
            forAll(f, j)
            {
                const vector v = axis_ ^ (points[f[j]] - origin_);
                theta[j] = std::atan2(passive(axis_ & (ref ^ v)), passive(ref & v));
                height[j] = 0.5 * passive(magSqr(v));
            }

            // Integrate min(height, limit) along each linear edge. An
            // edge crossing the cut contributes a clipped trapezoid.
            const auto below = [&](double limit)
            {
                double area = 0;
                forAll(f, j)
                {
                    const label k = (j + 1) % f.size();
                    const double lo = std::min(height[j], height[k]);
                    const double hi = std::max(height[j], height[k]);
                    double avg = 0.0;
                    if (limit >= hi)
                    {
                        avg = 0.5 * (lo + hi) - limit;
                    }
                    else if (limit > lo)
                    {
                        avg = -0.5 * (limit - lo) * (limit - lo) / (hi - lo);
                    }
                    area += (theta[k] - theta[j]) * avg;
                }
                return std::abs(area);
            };
            const double total = below(0.5 * std::pow(r0 + nBands_ * dr, 2));
            if (!(total > VSMALL))
            {
                FatalErrorInFunction << "Degenerate annular projection on " << patch.name()
                                     << " face " << i << exit(FatalError);
            }
            double previous = 0;
            for (label b = 0; b < nBands_; b++)
            {
                const double r = r0 + (b + 1) * dr;
                double next = (b + 1 == nBands_) ? 1.0 : below(0.5 * r * r) / total;
                if (next > 1 - 1e-10)
                    next = 1;
                if (next > previous + 1e-10)
                {
                    weights[i].append(Overlap{b, next - previous});
                    previous = next;
                }
                if (previous == 1)
                    break;
            }
        }
    };
    intersect(neighbour, neighbourWeights_);
    intersect(this->patch(), localWeights_);
    initialized_ = true;
}

template<class Type>
Type turboMixingPlaneFvPatchField<Type>::transformValue(const Type& value, const vector& centre, bool inverse) const
{
    if constexpr (std::is_same<Type, vector>::value)
    {
        vector tangent = axis_ ^ (centre - origin_);
        if (mag(tangent) < VSMALL)
        {
            FatalErrorInFunction << "Face centre lies on the rotation axis" << exit(FatalError);
        }
        tangent /= mag(tangent);
        const tensor basis(tangent ^ axis_, tangent, axis_);
        return inverse ? (basis.T() & value) : (basis & value);
    }
    else
    {
        return value;
    }
}

// * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * * //

template<class Type>
turboMixingPlaneFvPatchField<Type>::turboMixingPlaneFvPatchField(
    const fvPatch& p,
    const Internal& field)
    : Base(p, field), origin_(Zero), axis_(0, 0, 1)
{
}

template<class Type>
turboMixingPlaneFvPatchField<Type>::turboMixingPlaneFvPatchField(
    const fvPatch& p,
    const Internal& field,
    const dictionary& dict)
    : Base(p, field, dict),
      neighbourPatch_(dict.get<word>("neighbourPatch")),
      origin_(dict.get<vector>("origin")),
      axis_(dict.get<vector>("axis")),
      nBands_(dict.get<label>("nBands"))
{
    if (mag(axis_) < SMALL || neighbourPatch_ == p.name() || nBands_ < 1)
    {
        FatalIOErrorInFunction(dict) << "Expected a nonzero axis, a different neighbourPatch and positive nBands" << exit(FatalIOError);
    }
    axis_ /= mag(axis_);
    // Only the axial velocity correction needs the passage pitch ratio.
    if constexpr (std::is_same<Type, vector>::value)
    {
        nBlades_ = dict.get<label>("nBlades");
        nNeighbourBlades_ = dict.get<label>("nNeighbourBlades");
        if (nBlades_ < 1 || nNeighbourBlades_ < 1)
        {
            FatalIOErrorInFunction(dict) << "nBlades and nNeighbourBlades must be positive" << exit(FatalIOError);
        }
    }
}

template<class Type>
turboMixingPlaneFvPatchField<Type>::turboMixingPlaneFvPatchField(
    const turboMixingPlaneFvPatchField& f,
    const fvPatch& p,
    const Internal& field,
    const fvPatchFieldMapper& mapper)
    : Base(f, p, field, mapper), neighbourPatch_(f.neighbourPatch_), origin_(f.origin_), axis_(f.axis_), nBands_(f.nBands_),
      nBlades_(f.nBlades_),
      nNeighbourBlades_(f.nNeighbourBlades_)
{
}

template<class Type>
turboMixingPlaneFvPatchField<Type>::turboMixingPlaneFvPatchField(
    const turboMixingPlaneFvPatchField& f,
    const Internal& field)
    : Base(f, field), neighbourPatch_(f.neighbourPatch_), origin_(f.origin_), axis_(f.axis_), nBands_(f.nBands_),
      nBlades_(f.nBlades_),
      nNeighbourBlades_(f.nNeighbourBlades_)
{
}

// * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * * //

template<class Type>
void turboMixingPlaneFvPatchField<Type>::updateCoeffs()
{
    if (this->updated())
        return;
    const auto& boundary = this->patch().boundaryMesh();
    const label id = boundary.findPatchID(neighbourPatch_);
    if (id < 0)
    {
        FatalErrorInFunction << "Unknown neighbour patch " << neighbourPatch_ << exit(FatalError);
    }
    // The neighbour supplies the field being averaged. It is the upstream
    // exit for U, T and turbulence, and the downstream inlet for p.
    // faceCells() selects the interior cell touching each neighbour face.
    const fvPatch& neighbour = boundary[id];
    if (!initialized_)
    {
        initializeGeometry(neighbour);
    }

    // Project neighbour cell values onto the common ribbons. Every rank
    // participates, including ranks without faces on either patch.
    scalarField area(nBands_, Zero), temperature(nBands_, Zero), localArea(nBands_, Zero);
    Field<Type> mean(nBands_, Zero);
    const auto& T = this->db().template lookupObject<volScalarField>("T");
    forAll(neighbourWeights_, i)
    {
        const label cell = neighbour.faceCells()[i];
        Type value = transformValue(this->internalField()[cell], neighbour.Cf()[i], false);
        if constexpr (std::is_same<Type, vector>::value)
        {
            value.z() /= T[cell];
        }
        for (const auto& w : neighbourWeights_[i])
        {
            const scalar a = w.fraction * neighbour.magSf()[i];
            area[w.band] += a;
            mean[w.band] += a * value;
            if constexpr (std::is_same<Type, vector>::value)
            {
                temperature[w.band] += a * T[cell];
            }
        }
    }
    if constexpr (std::is_same<Type, vector>::value)
    {
        forAll(localWeights_, i)
        {
            for (const auto& w : localWeights_[i])
            {
                localArea[w.band] += w.fraction * this->patch().magSf()[i];
            }
        }
    }
    forAll(area, b)
    {
        reduce(area[b], sumOp<scalar>());
        reduce(mean[b], sumOp<Type>());
        if (area[b] <= VSMALL)
        {
            FatalErrorInFunction << neighbourPatch_ << " has no area in band " << b << exit(FatalError);
        }
        if constexpr (std::is_same<Type, vector>::value)
        {
            reduce(temperature[b], sumOp<scalar>());
            reduce(localArea[b], sumOp<scalar>());
            if (localArea[b] <= VSMALL)
            {
                FatalErrorInFunction << "Empty receiving band " << b << exit(FatalError);
            }
            temperature[b] /= area[b];
            mean[b].x() /= area[b];
            mean[b].y() /= area[b];
            mean[b].z() *= pitchRatio() / localArea[b];
        }
        else
        {
            mean[b] /= area[b];
        }
    }
    // Project Uax/T and T independently before multiplying. This makes
    // the Uax/T map the area-weighted transpose of the pressure map
    // (including blade counts), conserving integral(p Uax/T) exactly.
    forAll(localWeights_, i)
    {
        Type value = pTraits<Type>::zero;
        scalar temp = 0;
        for (const auto& w : localWeights_[i])
        {
            value += w.fraction * mean[w.band];
            if constexpr (std::is_same<Type, vector>::value)
            {
                temp += w.fraction * temperature[w.band];
            }
        }
        if constexpr (std::is_same<Type, vector>::value)
        {
            value.z() *= temp;
        }
        (*this)[i] = transformValue(value, this->patch().Cf()[i], true);
    }
    Base::updateCoeffs();
}

template<class Type>
void turboMixingPlaneFvPatchField<Type>::write(Ostream& os) const
{
    Base::write(os);
    os.writeEntry("neighbourPatch", neighbourPatch_);
    os.writeEntry("origin", origin_);
    os.writeEntry("axis", axis_);
    os.writeEntry("nBands", nBands_);
    if constexpr (std::is_same<Type, vector>::value)
    {
        os.writeEntry("nBlades", nBlades_);
        os.writeEntry("nNeighbourBlades", nNeighbourBlades_);
    }
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

makePatchFieldType(scalar, turboMixingPlane);
makePatchFieldType(vector, turboMixingPlane);

} // End namespace Foam

// ************************************************************************* //
