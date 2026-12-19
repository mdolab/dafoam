/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Select "method PoissonFrozen;" in fvSchemes.wallDist with the same
    laplacian(yPsi) scheme and yPsi solver settings as OpenFOAM's Poisson.
    Freeze the initial fields for adjoint mesh perturbations at fixed topology.

\*---------------------------------------------------------------------------*/

#ifndef PoissonFrozenPatchDistMethod_H
#define PoissonFrozenPatchDistMethod_H

#include "patchDistMethod.H"
#include "volFields.H"

namespace Foam
{
namespace patchDistMethods
{

class PoissonFrozen : public patchDistMethod
{
    // Initial distance and normals, including their patch values.
    tmp<volScalarField> y_;
    volVectorField n_;

public:
    TypeName("PoissonFrozen");

    PoissonFrozen(
        const dictionary& dict,
        const fvMesh& mesh,
        const labelHashSet& patchIDs);

    // Allow wallDist to initialize once, then leave its fields untouched.
    virtual bool movePoints()
    {
        return !y_.valid();
    }

    // Compute or restore the initial distance, optionally returning normals.
    virtual bool correct(volScalarField& y);
    virtual bool correct(volScalarField& y, volVectorField& n);
};

} // End namespace patchDistMethods
} // End namespace Foam

#endif
