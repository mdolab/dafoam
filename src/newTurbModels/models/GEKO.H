/*---------------------------------------------------------------------------*\
    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5
\*---------------------------------------------------------------------------*/

#ifndef GEKO_H
#define GEKO_H

#include "RASModel.H"
#include "eddyViscosity.H"

namespace Foam
{
namespace RASModels
{

/// Register k and omega with OpenFOAM. DAGEKO owns the transport equations.
template<class BasicTurbulenceModel>
class GEKO : public eddyViscosity<RASModel<BasicTurbulenceModel>>
{
    typedef eddyViscosity<RASModel<BasicTurbulenceModel>> Base;

    volScalarField k_;
    volScalarField omega_;

    // Leave viscosity updates to DAGEKO, including during validate().
    void correctNut() override
    {
    }

public:
    typedef typename BasicTurbulenceModel::alphaField alphaField;
    typedef typename BasicTurbulenceModel::rhoField rhoField;
    typedef typename BasicTurbulenceModel::transportModel transportModel;

    TypeName("GEKO");

    /// Register the transported GEKO fields for the supplied flow and mesh.
    GEKO(
        const alphaField& alpha,
        const rhoField& rho,
        const volVectorField& U,
        const surfaceScalarField& alphaRhoPhi,
        const surfaceScalarField& phi,
        const transportModel& transport,
        const word& propertiesName = turbulenceModel::propertiesName,
        const word& type = typeName);

    /// Refresh the RAS dictionary used by the Reynolds stress calculation.
    bool read() override
    {
        return Base::read();
    }

    /// Return the transported turbulent kinetic energy.
    tmp<volScalarField> k() const override
    {
        return k_;
    }

    /// Return the transported specific dissipation rate.
    tmp<volScalarField> omega() const override
    {
        return omega_;
    }

    /// DAFoam advances both transport equations in DAGEKO::correct().
    void correct() override
    {
    }

    /// Return GEKO Reynolds stress with optional dilatation correction.
    tmp<volSymmTensorField> R() const override;
};

} // End namespace RASModels
} // End namespace Foam

#ifdef NoRepository
#include "GEKO.C"
#endif

#endif
