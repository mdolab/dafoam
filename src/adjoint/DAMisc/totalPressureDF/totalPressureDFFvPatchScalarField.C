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

#include "totalPressureDFFvPatchScalarField.H"
#include "addToRunTimeSelectionTable.H"
#include "fvPatchFieldMapper.H"
#include "volFields.H"
#include "surfaceFields.H"
#include "basicThermo.H"

// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

Foam::totalPressureDFFvPatchScalarField::totalPressureDFFvPatchScalarField(
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF)
    : fixedValueFvPatchScalarField(p, iF),
      UName_("U"),
      phiName_("phi"),
      p0_(p.size(), 0.0)
{
}

Foam::totalPressureDFFvPatchScalarField::totalPressureDFFvPatchScalarField(
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF,
    const dictionary& dict)
    : fixedValueFvPatchScalarField(p, iF, dict, IOobjectOption::NO_READ),
      UName_(dict.getOrDefault<word>("U", "U")),
      phiName_(dict.getOrDefault<word>("phi", "phi")),
      p0_("p0", dict, p.size())
{
    if (!this->readValueEntry(dict))
    {
        fvPatchField<scalar>::operator=(p0_);
    }
}

Foam::totalPressureDFFvPatchScalarField::totalPressureDFFvPatchScalarField(
    const totalPressureDFFvPatchScalarField& ptf,
    const fvPatch& p,
    const DimensionedField<scalar, volMesh>& iF,
    const fvPatchFieldMapper& mapper)
    : fixedValueFvPatchScalarField(ptf, p, iF, mapper),
      UName_(ptf.UName_),
      phiName_(ptf.phiName_),
      p0_(ptf.p0_, mapper)
{
}

Foam::totalPressureDFFvPatchScalarField::totalPressureDFFvPatchScalarField(
    const totalPressureDFFvPatchScalarField& ptf)
    : fixedValueFvPatchScalarField(ptf),
      UName_(ptf.UName_),
      phiName_(ptf.phiName_),
      p0_(ptf.p0_)
{
}

Foam::totalPressureDFFvPatchScalarField::totalPressureDFFvPatchScalarField(
    const totalPressureDFFvPatchScalarField& ptf,
    const DimensionedField<scalar, volMesh>& iF)
    : fixedValueFvPatchScalarField(ptf, iF),
      UName_(ptf.UName_),
      phiName_(ptf.phiName_),
      p0_(ptf.p0_)
{
}

// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

void Foam::totalPressureDFFvPatchScalarField::autoMap(const fvPatchFieldMapper& m)
{
    fixedValueFvPatchScalarField::autoMap(m);
    p0_.autoMap(m);
}

void Foam::totalPressureDFFvPatchScalarField::rmap(
    const fvPatchScalarField& ptf,
    const labelList& addr)
{
    fixedValueFvPatchScalarField::rmap(ptf, addr);
    p0_.rmap(refCast<const totalPressureDFFvPatchScalarField>(ptf).p0_, addr);
}

void Foam::totalPressureDFFvPatchScalarField::updateCoeffs()
{
    if (updated())
    {
        return;
    }

    const auto& Up = patch().lookupPatchField<volVectorField>(UName_);
    const auto& phip = patch().lookupPatchField<surfaceScalarField>(phiName_);
    const auto& Tp = patch().lookupPatchField<volScalarField>("T");

    // Cp and gamma of the boundary faces
    const basicThermo& thermo = basicThermo::lookupThermo(*this);
    const label patchi = patch().index();
    const scalarField Cp(thermo.Cp(*this, Tp, patchi));
    const scalarField gamma(Cp / thermo.Cv(*this, Tp, patchi));

    // p = p0*(1 + |U|^2/(2*Cp*T))^(-gamma/(gamma - 1)) on the inflow faces (phi < 0)
    operator==(p0_ * pow(1.0 + 0.5 * neg(phip) * magSqr(Up) / (Cp * Tp), -gamma / (gamma - 1.0)));

    fixedValueFvPatchScalarField::updateCoeffs();
}

void Foam::totalPressureDFFvPatchScalarField::write(Ostream& os) const
{
    fvPatchField<scalar>::write(os);
    os.writeEntryIfDifferent<word>("U", "U", UName_);
    os.writeEntryIfDifferent<word>("phi", "phi", phiName_);
    p0_.writeEntry("p0", os);
    fvPatchField<scalar>::writeValueEntry(os);
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
makePatchTypeField(
    fvPatchScalarField,
    totalPressureDFFvPatchScalarField);
}

// ************************************************************************* //
