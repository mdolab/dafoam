/*---------------------------------------------------------------------------*\
    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5
    Adapted from OpenFOAM v2606 GEKO, Copyright (C) 2026 Keysight Technologies
    SPDX-License-Identifier: GPL-3.0-or-later
\*---------------------------------------------------------------------------*/

#include "GEKO.H"
#include "bound.H"
#include "fvcGrad.H"

namespace Foam
{
namespace RASModels
{

template<class BasicTurbulenceModel>
GEKO<BasicTurbulenceModel>::GEKO(
    const alphaField& alpha,
    const rhoField& rho,
    const volVectorField& U,
    const surfaceScalarField& alphaRhoPhi,
    const surfaceScalarField& phi,
    const transportModel& transport,
    const word& propertiesName,
    const word& type)
    : Base(type, alpha, rho, U, alphaRhoPhi, phi, transport, propertiesName),
      k_(IOobject(IOobject::groupName("k", alphaRhoPhi.group()),
                  this->runTime_.timeName(),
                  this->mesh_,
                  IOobject::MUST_READ,
                  IOobject::AUTO_WRITE),
         this->mesh_),
      omega_(IOobject(IOobject::groupName("omega", alphaRhoPhi.group()),
                      this->runTime_.timeName(),
                      this->mesh_,
                      IOobject::MUST_READ,
                      IOobject::AUTO_WRITE),
             this->mesh_)
{
    // Apply GEKO's initial bounds before DAGEKO evaluates the closure.
    bound(k_, this->kMin_);
    bound(omega_, this->omegaMin_);
}

template<class BasicTurbulenceModel>
tmp<volSymmTensorField> GEKO<BasicTurbulenceModel>::R() const
{
    // A7. Retain the tensor-compatible patch types selected by eddyViscosity.
    tmp<volSymmTensorField> stress = Base::R();
    if (!this->coeffDict_.template getOrDefault<Switch>("dilatationCorrection", false))
    {
        stress.ref() -= ((2.0 / 3.0) * symmTensor::I) * (this->nut_ * tr(fvc::grad(this->U_)));
    }
    return stress;
}

} // End namespace RASModels
} // End namespace Foam
