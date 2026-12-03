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

#include "totalTemperatureDFFvPatchScalarField.H"
#include "addToRunTimeSelectionTable.H"
#include "fvPatchFieldMapper.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "basicThermo.H"

// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::totalTemperatureDFFvPatchScalarField::totalTemperatureDFFvPatchScalarField(
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF)
    : fixedValueFvPatchScalarField(p, iF),
      UName_("U"),
      phiName_("phi"),
      T0_(p.size(), 0.0)
{
}

Foam::totalTemperatureDFFvPatchScalarField::totalTemperatureDFFvPatchScalarField(
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF,
    const dictionary& dict)
    : fixedValueFvPatchScalarField(p, iF, dict, IOobjectOption::NO_READ),
      UName_(dict.getOrDefault<word>("U", "U")),
      phiName_(dict.getOrDefault<word>("phi", "phi")),
      T0_("T0", dict, p.size())
{
    if (!this->readValueEntry(dict))
    {
        fvPatchField<scalar>::operator=(T0_);
    }
}

Foam::totalTemperatureDFFvPatchScalarField::totalTemperatureDFFvPatchScalarField(
    const totalTemperatureDFFvPatchScalarField& ptf,
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF,
    const fvPatchFieldMapper& mapper)
    : fixedValueFvPatchScalarField(ptf, p, iF, mapper),
      UName_(ptf.UName_),
      phiName_(ptf.phiName_),
      T0_(ptf.T0_, mapper)
{
}

Foam::totalTemperatureDFFvPatchScalarField::totalTemperatureDFFvPatchScalarField(
    const totalTemperatureDFFvPatchScalarField& ptf)
    : fixedValueFvPatchScalarField(ptf),
      UName_(ptf.UName_),
      phiName_(ptf.phiName_),
      T0_(ptf.T0_)
{
}

Foam::totalTemperatureDFFvPatchScalarField::totalTemperatureDFFvPatchScalarField(
    const totalTemperatureDFFvPatchScalarField& ptf,
    const DimensionedField<scalar, volMesh>& iF)
    : fixedValueFvPatchScalarField(ptf, iF),
      UName_(ptf.UName_),
      phiName_(ptf.phiName_),
      T0_(ptf.T0_)
{
}

// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void Foam::totalTemperatureDFFvPatchScalarField::autoMap(const fvPatchFieldMapper& m)
{
    fixedValueFvPatchScalarField::autoMap(m);
    T0_.autoMap(m);
}

void Foam::totalTemperatureDFFvPatchScalarField::rmap(
    const fvPatchScalarField& ptf,
    const labelList& addr)
{
    fixedValueFvPatchScalarField::rmap(ptf, addr);
    T0_.rmap(refCast<const totalTemperatureDFFvPatchScalarField>(ptf).T0_, addr);
}

void Foam::totalTemperatureDFFvPatchScalarField::updateCoeffs()
{
    if (updated())
    {
        return;
    }

    const auto& Up = patch().lookupPatchField<volVectorField>(UName_);
    const auto& phip = patch().lookupPatchField<surfaceScalarField>(phiName_);
    const auto& pp = patch().lookupPatchField<volScalarField>("p");

    // Cp of the boundary faces
    const basicThermo& thermo = basicThermo::lookupThermo(*this);
    const label patchi = patch().index();
    const scalarField Cp(thermo.Cp(pp, *this, patchi));

    // T = T0 - |U|^2/(2*Cp) on the inflow faces (phi < 0)
    operator==(T0_ - 0.5 * neg(phip) * magSqr(Up) / Cp);

    fixedValueFvPatchScalarField::updateCoeffs();
}

void Foam::totalTemperatureDFFvPatchScalarField::write(Ostream& os) const
{
    fvPatchField<scalar>::write(os);
    os.writeEntryIfDifferent<word>("U", "U", UName_);
    os.writeEntryIfDifferent<word>("phi", "phi", phiName_);
    T0_.writeEntry("T0", os);
    fvPatchField<scalar>::writeValueEntry(os);
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
makePatchTypeField(
    fvPatchScalarField,
    totalTemperatureDFFvPatchScalarField);
}

// ************************************************************************* //
