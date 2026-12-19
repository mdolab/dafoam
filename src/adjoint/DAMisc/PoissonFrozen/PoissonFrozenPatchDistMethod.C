/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#include "PoissonFrozenPatchDistMethod.H"
#include "PoissonPatchDistMethod.H"
#include "addToRunTimeSelectionTable.H"

namespace Foam
{
namespace patchDistMethods
{

defineTypeNameAndDebug(PoissonFrozen, 0);
addToRunTimeSelectionTable(patchDistMethod, PoissonFrozen, dictionary);

PoissonFrozen::PoissonFrozen(
    const dictionary&,
    const fvMesh& mesh,
    const labelHashSet& patchIDs)
    : patchDistMethod(mesh, patchIDs),
      n_(IOobject("nPoissonFrozen", mesh.time().timeName(), mesh, IOobject::NO_REGISTER),
         mesh,
         dimensionedVector(dimless, Zero),
         patchDistMethod::patchTypes<vector>(mesh, patchIDs))
{
}

bool PoissonFrozen::correct(volScalarField& y)
{
    if (!y_.valid())
    {
        // Compute both fields on the original mesh, even if normals are requested later.
        Poisson(mesh_, patchIDs_).correct(y, n_);
        y_ = y.clone();
    }
    else
    {
        // Copy all patch values without evaluating boundary conditions on the moved mesh.
        y == y_();
    }
    return true;
}

bool PoissonFrozen::correct(volScalarField& y, volVectorField& n)
{
    // A late wallDist::n() request must not trigger a second Poisson solve.
    correct(y);
    n == n_;
    return true;
}

} // End namespace patchDistMethods
} // End namespace Foam
