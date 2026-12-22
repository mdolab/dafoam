/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Select "method exactDistanceFrozen;" in fvSchemes.wallDist with OpenFOAM's optional
    exactDistanceCoeffs.
    Freeze the initial fields for adjoint mesh perturbations at fixed topology.

\*---------------------------------------------------------------------------*/

#ifndef exactDistanceFrozenPatchDistMethod_H
#define exactDistanceFrozenPatchDistMethod_H

#include "patchDistMethod.H"
#include "volFields.H"

namespace Foam
{
namespace patchDistMethods
{

class exactDistanceFrozen : public patchDistMethod
{
    // Keep the wallDist settings until the first exact surface search.
    dictionary dict_;

    // Initial distance and normals, including their patch values.
    tmp<volScalarField> y_;
    volVectorField n_;

public:
    TypeName("exactDistanceFrozen");

    // Construct from wallDist settings, the mesh and the target patches.
    exactDistanceFrozen(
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
