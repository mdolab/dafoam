/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
    Total temperature inlet BC with the explicit isentropic relation

        T = T0 - |U|^2/(2*Cp)   (inflow faces, T = T0 on outflow faces)

    It is the converged solution of OpenFOAM's totalTemperature, which
    computes T = T0/(1 + 0.5*psi*(gamma - 1)/gamma*|U|^2) with psi = 1/(R*T)
    of the previous T, a fixed point iteration over repeated BC updates. The
    explicit form only depends on the current boundary U, so one BC update is
    exact (no maxCorrectBCCalls iterations) and the residual is a function of
    the states only. Cp is from the thermo model (perfect gas).

    Example (0/T):
        inlet
        {
            type            totalTemperatureDF;
            T0              uniform 288.15;
            value           uniform 288.15;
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

#ifndef totalTemperatureDFFvPatchScalarField_H
#define totalTemperatureDFFvPatchScalarField_H

#include "fixedValueFvPatchFields.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

class totalTemperatureDFFvPatchScalarField
    : public fixedValueFvPatchScalarField
{
    // Private data

    /// name of the velocity field
    word UName_;

    /// name of the flux field (inflow faces: phi < 0)
    word phiName_;

    /// total value
    scalarField T0_;

public:
    //- Runtime type information
    TypeName("totalTemperatureDF");

    // Constructors

    //- Construct from patch and internal field
    totalTemperatureDFFvPatchScalarField(
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&);

    //- Construct from patch, internal field and dictionary
    totalTemperatureDFFvPatchScalarField(
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&,
        const dictionary&);

    //- Construct by mapping given totalTemperatureDFFvPatchScalarField onto a new patch
    totalTemperatureDFFvPatchScalarField(
        const totalTemperatureDFFvPatchScalarField&,
        const fvPatch&,
        const DimensionedField<scalar, volMesh>&,
        const fvPatchFieldMapper&);

    //- Construct as copy
    totalTemperatureDFFvPatchScalarField(
        const totalTemperatureDFFvPatchScalarField&);

    //- Construct and return a clone
    virtual tmp<fvPatchScalarField> clone() const
    {
        return tmp<fvPatchScalarField>(
            new totalTemperatureDFFvPatchScalarField(*this));
    }

    //- Construct as copy setting internal field reference
    totalTemperatureDFFvPatchScalarField(
        const totalTemperatureDFFvPatchScalarField&,
        const DimensionedField<scalar, volMesh>&);

    //- Construct and return a clone setting internal field reference
    virtual tmp<fvPatchScalarField> clone(
        const DimensionedField<scalar, volMesh>& iF) const
    {
        return tmp<fvPatchScalarField>(
            new totalTemperatureDFFvPatchScalarField(*this, iF));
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
