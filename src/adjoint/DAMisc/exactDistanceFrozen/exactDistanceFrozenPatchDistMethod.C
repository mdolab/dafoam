/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#include "exactDistanceFrozenPatchDistMethod.H"
#include "distributedTriSurfaceMesh.H"
#include "exactPatchDistMethod.H"
#include "addToRunTimeSelectionTable.H"

namespace Foam
{
namespace patchDistMethods
{

defineTypeNameAndDebug(exactDistanceFrozen, 0);
addToRunTimeSelectionTable(patchDistMethod, exactDistanceFrozen, dictionary);

exactDistanceFrozen::exactDistanceFrozen(
    const dictionary& dict,
    const fvMesh& mesh,
    const labelHashSet& patchIDs)
    : patchDistMethod(mesh, patchIDs),
      dict_(dict),
      n_(IOobject("nExactDistanceFrozen", mesh.time().timeName(), mesh, IOobject::NO_REGISTER),
         mesh,
         dimensionedVector(dimless, Zero),
         patchDistMethod::patchTypes<vector>(mesh, patchIDs))
{
    // Follow the mesh partition unless a surface decomposition was specified.
    // The external decomposePar utility can use methods unavailable in DAFoam.
    dictionary& coeffs = dict_.subDictOrAdd("exactDistanceCoeffs");
    if (!coeffs.found("method") && !coeffs.found("distributionType"))
    {
        coeffs.add("distributionType", word("follow"));
    }
}

bool exactDistanceFrozen::correct(volScalarField& y)
{
    if (!y_.valid())
    {
        // Match wallDist::constructn() before exact evaluates boundary conditions.
        auto& nbf = n_.boundaryFieldRef();
        for (const label patchi : patchIDs_)
        {
            nbf[patchi] == mesh_.boundary()[patchi].nf();
        }

        // Release the triangulated surface once both fields have been computed.
        exact(dict_, mesh_, patchIDs_).correct(y, n_);
        y_ = y.clone();
    }
    else
    {
        // Copy all patch values without evaluating boundary conditions on the moved mesh.
        y == y_();
    }
    return true;
}

bool exactDistanceFrozen::correct(volScalarField& y, volVectorField& n)
{
    // A late wallDist::n() request must not trigger another surface search.
    correct(y);
    n == n_;
    return true;
}

} // End namespace patchDistMethods
} // End namespace Foam
