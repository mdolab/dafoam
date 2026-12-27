/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#ifndef rhoSimpleCStressWork_H
#define rhoSimpleCStressWork_H

#include "fvCFD.H"

namespace Foam
{

// Positive divergence of the mechanical power flux. Use the normal-gradient
// and transpose-gradient split of divDevRhoReff with linear face interpolation.
// At a coupled face use a common velocity, at a wall use the patch velocity.
inline tmp<volScalarField> rhoSimpleCStressWork(
    const volVectorField& U,
    const volScalarField& rhoNuEff)
{
    const fvMesh& mesh = U.mesh();
    const volTensorField tauMC("tauMC", rhoNuEff * dev2(Foam::T(fvc::grad(U))));
    surfaceScalarField power(
        "stressPower",
        (linearInterpolate(rhoNuEff) * mesh.magSf() * fvc::snGrad(U)
         + fvc::dotInterpolate(mesh.Sf(), tauMC))
            & linearInterpolate(U));

    // Symmetry permits tangential velocity but no work across the plane.
    forAll(mesh.boundary(), patchI)
    {
        const word& type = mesh.boundary()[patchI].type();
        if (type == "symmetry" || type == "symmetryPlane")
        {
            power.boundaryFieldRef()[patchI] == scalar(0);
        }
    }
    return fvc::div(power);
}

} // End namespace Foam

#endif
