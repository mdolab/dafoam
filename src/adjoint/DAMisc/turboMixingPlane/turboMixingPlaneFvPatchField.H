/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
    Circumferential mixing between subsonic axial rows in DARhoJSTFoam.
    Apply to downstream U, T and turbulence variables and upstream p.
    Use zeroGradient on the opposite side of each field.

    Required entries for all fields

        type
            Set to turboMixingPlane to select this boundary condition.

        neighbourPatch
            Name of the opposite patch whose adjacent interior cells supply
            the field values for this local patch. For U,
            T and turbulence at a row inlet, specify the upstream exit.
            For p at a row exit, specify the downstream inlet.

        origin
            Coordinates (x y z) in metres of any point on the shaft axis.
            The distance from this axis determines each face's radius.

        axis
            Nonzero vector parallel to the shaft. The BC normalizes it
            internally. Use (0 0 1) for a shaft along the positive z-axis.

        nBands
            Positive integer number of equal-width radial intervals between
            the minimum and maximum vertex radii of the two patches combined.
            Use 1 for a single average over the entire patch. Increase it
            to retain more spanwise variation. Faces crossing a band edge contribute
            to both bands according to their projected area. Each band needs
            positive area on both sides across all MPI ranks.
            Reduce nBands if the radial mesh leaves an interval empty.

        value
            Initial patch field in the field's own units, e.g. a velocity
            vector in m/s for U or a pressure in Pa for p. The BC replaces
            this initial value when it first updates the patch.

    Use identical origin, axis and nBands for all fields on both sides.
    The overlap fractions in (azimuth, radius squared / 2) stay fixed.
    Actual face areas, velocity rotations and field values remain active
    in AD. The paired pressure and axial velocity maps conserve total
    mass flow across each interface for a perfect gas.

    Additional required entries for U only

        nBlades
            Total number of blades or vanes around the full annulus of
            the row containing this patch. Enter a positive integer.

        nNeighbourBlades
            Total number of blades or vanes around the full annulus of
            the row containing neighbourPatch. Enter a positive integer.

    The axial mass-flow correction assumes a perfect gas and one modelled
    passage per row. Each passage spans 360 degrees divided by its blade
    count. The local pitch divided by the neighbour pitch therefore equals
    nNeighbourBlades / nBlades. For the rotor inlet below this is 36/41.

    Example (0/U):
        rin
        {
            type             turboMixingPlane;
            neighbourPatch   s1out;
            origin           (0 0 0);
            axis             (0 0 1);
            nBands           3;
            nBlades          41;
            nNeighbourBlades 36;
            value            uniform (0 0 60);
        }

    Example (0/p, opposite direction on the same interface):
        s1out
        {
            type             turboMixingPlane;
            neighbourPatch   rin;
            origin           (0 0 0);
            axis             (0 0 1);
            nBands           3;
            value            uniform 135000;
        }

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

#ifndef turboMixingPlaneFvPatchField_H
#define turboMixingPlaneFvPatchField_H

#include "fixedValueFvPatchFields.H"
#include "DynamicList.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

template<class Type>
class turboMixingPlaneFvPatchField
    : public fixedValueFvPatchField<Type>
{
    using Base = fixedValueFvPatchField<Type>;
    using Internal = DimensionedField<Type, volMesh>;

public:
    //- Fraction of a face in one annular ribbon. The stencil stays
    //  fixed for flow derivatives and frozen-geometry adjoint products.
    struct Overlap
    {
        label band;
        double fraction;
    };
    using Overlaps = List<DynamicList<Overlap>>;

private:
    // Private data

    //- Opposite patch supplying the owner-cell values
    word neighbourPatch_;

    //- Machine origin and normalized rotation axis
    vector origin_, axis_;

    //- Number of equal radial intervals shared by the two patches
    label nBands_ = 1;

    //- All ranks must participate in the initial geometry reductions
    bool initialized_ = false;

    //- Blade counts for the receiving and neighbouring rows (velocity only)
    label nBlades_ = 1;
    label nNeighbourBlades_ = 1;

    //- Sparse face-to-ribbon projections for the two sides
    Overlaps neighbourWeights_, localWeights_;

    // Private member functions

    //- Freeze the common radial partition on first use
    void initializeGeometry(const fvPatch& neighbour);

    //- Transform vectors to or from the cylindrical basis, leaving scalars unchanged
    Type transformValue(const Type& value, const vector& centre, bool inverse) const;

public:
    //- Read-only geometry for the implicit band coupling. The flow
    //  residual evaluates the patch before assembling the preconditioner.
    const word& neighbourPatch() const
    {
        return neighbourPatch_;
    }
    const Overlaps& neighbourWeights() const
    {
        return neighbourWeights_;
    }
    const Overlaps& localWeights() const
    {
        return localWeights_;
    }
    label nBands() const
    {
        return nBands_;
    }
    scalar pitchRatio() const
    {
        return scalar(nNeighbourBlades_) / nBlades_;
    }
    Type cylindrical(const Type& value, const vector& centre, bool inverse) const
    {
        return transformValue(value, centre, inverse);
    }

    //- Runtime type information
    TypeName("turboMixingPlane");

    // Constructors

    //- Construct from patch and internal field
    turboMixingPlaneFvPatchField(
        const fvPatch&,
        const Internal&);

    //- Construct from patch, internal field and dictionary
    turboMixingPlaneFvPatchField(
        const fvPatch&,
        const Internal&,
        const dictionary&);

    //- Map onto a new patch and rebuild the overlap weights on first use
    turboMixingPlaneFvPatchField(
        const turboMixingPlaneFvPatchField&,
        const fvPatch&,
        const Internal&,
        const fvPatchFieldMapper&);

    //- Construct as copy with a new internal field
    turboMixingPlaneFvPatchField(
        const turboMixingPlaneFvPatchField&,
        const Internal&);

    //- Construct and return a clone
    tmp<fvPatchField<Type>> clone() const override
    {
        return tmp<fvPatchField<Type>>(
            new turboMixingPlaneFvPatchField(*this));
    }

    //- Construct and return a clone with a new internal field
    tmp<fvPatchField<Type>> clone(const Internal& field) const override
    {
        return tmp<fvPatchField<Type>>(
            new turboMixingPlaneFvPatchField(*this, field));
    }

    // Member functions

    //- Update the patch values from circumferential averages
    void updateCoeffs() override;

    //- Write the boundary configuration and current patch values
    void write(Ostream&) const override;
};

makePatchTypeFieldTypedef(scalar, turboMixingPlane);
makePatchTypeFieldTypedef(vector, turboMixingPlane);

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
