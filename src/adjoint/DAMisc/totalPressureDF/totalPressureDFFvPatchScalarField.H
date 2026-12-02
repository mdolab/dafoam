/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
    Total pressure inlet BC with the explicit isentropic relation

        p = p0*(1 + |U|^2/(2*Cp*T))^(-gamma/(gamma - 1))
          = p0*(T/T0)^(gamma/(gamma - 1))   (inflow faces, p = p0 on outflow)

    with the current boundary T. It is OpenFOAM's totalPressure
    (p0/(1 + 0.5*psi*(gamma - 1)/gamma*|U|^2)^(gamma/(gamma - 1))) with
    psi = 1/(R*T) of the current T instead of the previous one, so it does
    not need repeated BC updates when T is updated before p (e.g., with
    totalTemperatureDF). Cp and gamma are from the thermo model (perfect gas).

    Example (0/p):
        inlet
        {
            type            totalPressureDF;
            p0              uniform 101325;
            value           uniform 101325;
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

#ifndef totalPressureDFFvPatchScalarField_H
#define totalPressureDFFvPatchScalarField_H

#include "fixedValueFvPatchFields.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

class totalPressureDFFvPatchScalarField
    : public fixedValueFvPatchScalarField
{
    // Private data

    /// name of the velocity field
    word UName_;

    /// name of the flux field (inflow faces: phi < 0)
    word phiName_;

    /// total value
    scalarField p0_;

public:
    //- Runtime type information
    TypeName("totalPressureDF");

    // Constructors

    //- Construct from patch and internal field
    totalPressureDFFvPatchScalarField(
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&);

    //- Construct from patch, internal field and dictionary
    totalPressureDFFvPatchScalarField(
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&,
        const dictionary&);

    //- Construct by mapping given totalPressureDFFvPatchScalarField onto a new patch
    totalPressureDFFvPatchScalarField(
        const totalPressureDFFvPatchScalarField&,
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&,
        const fvPatchFieldMapper&);

    //- Construct as copy
    totalPressureDFFvPatchScalarField(
        const totalPressureDFFvPatchScalarField&);

    //- Construct and return a clone
    virtual tmp<fvPatchScalarField> clone() const
    {
        return tmp<fvPatchScalarField>(
            new totalPressureDFFvPatchScalarField(*this));
    }

    //- Construct as copy setting internal field reference
    totalPressureDFFvPatchScalarField(
        const totalPressureDFFvPatchScalarField&,
        const DimensionedField<scalar, volMesh>&);

    //- Construct and return a clone setting internal field reference
    virtual tmp<fvPatchScalarField> clone(
        const DimensionedField<scalar, volMesh>& iF) const
    {
        return tmp<fvPatchScalarField>(
            new totalPressureDFFvPatchScalarField(*this, iF));
    }

    // Member functions

    //- Map (and resize as needed) from self given a mapping object
    virtual void autoMap(const fvPatchFieldMapper&);

    //- Reverse map the given fvPatchField onto this fvPatchField
    virtual void rmap(const fvPatchScalarField&, const labelList&);

    //- Update the coefficients associated with the patch field
    virtual void updateCoeffs();

    //- Write
    virtual void write(Ostream&) const;
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
