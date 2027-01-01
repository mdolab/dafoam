/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#include "DAInputMeshVelocity.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

defineTypeNameAndDebug(DAInputMeshVelocity, 0);
addToRunTimeSelectionTable(DAInput, DAInputMeshVelocity, dictionary);
// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

DAInputMeshVelocity::DAInputMeshVelocity(
    const word inputName,
    const word inputType,
    fvMesh& mesh,
    const DAOption& daOption,
    const DAModel& daModel,
    const DAIndex& daIndex)
    : DAInput(
        inputName,
        inputType,
        mesh,
        daOption,
        daModel,
        daIndex)
{
}

void DAInputMeshVelocity::run(const scalarList& input)
{
    /*
    Description:
        Time-spectral method: prescribe the mesh velocity of one time instance on a fixed mesh.
        The velocity of a face is the average of its points. DAResidualRhoJSTFoam::frameFlux adds the
        mesh flux, and the walls of type movingWallVelocity take the face velocity. These
        walls keep this value because the mesh itself does not move (mesh.moving() is false)

    Input:
        input: velocity of the local mesh points, in the same order as volCoord
    */

    if (!mesh_.foundObject<surfaceVectorField>("meshVelocity"))
    {
        mesh_.objectRegistry::store(new surfaceVectorField(
            IOobject("meshVelocity", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
            mesh_,
            dimensionedVector(dimVelocity, Zero)));
    }
    surfaceVectorField& meshU = mesh_.lookupObjectRef<surfaceVectorField>("meshVelocity");

    auto faceVelocity = [&input](const face& f) {
        vector v(Zero);
        for (const label pointI : f)
        {
            for (direction d = 0; d < 3; d++)
            {
                v[d] += input[3 * pointI + d];
            }
        }
        return vector(v / scalar(f.size()));
    };

    vectorField& internal = meshU.primitiveFieldRef();
    forAll(internal, faceI)
    {
        internal[faceI] = faceVelocity(mesh_.faces()[faceI]);
    }
    volVectorField& U = mesh_.lookupObjectRef<volVectorField>("U");
    forAll(meshU.boundaryField(), patchI)
    {
        fvsPatchVectorField& patchV = meshU.boundaryFieldRef()[patchI];
        forAll(patchV, faceI)
        {
            patchV[faceI] = faceVelocity(mesh_.boundaryMesh()[patchI][faceI]);
        }
        if (U.boundaryField()[patchI].type() == "movingWallVelocity")
        {
            U.boundaryFieldRef()[patchI] == patchV;
        }
    }
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
