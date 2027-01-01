/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#include "DAUtility.H"
#include "DAInputVolCoord.H"
#include "DAMeshMotion.H"
#include "dynamicMotionSolverFvMesh.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

defineTypeNameAndDebug(DAInputVolCoord, 0);
addToRunTimeSelectionTable(DAInput, DAInputVolCoord, dictionary);
// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

DAInputVolCoord::DAInputVolCoord(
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

void DAInputVolCoord::run(const scalarList& input)
{
    /*
    Description:
        Assign the input array to the OF's volume coordinates and call movePoints
    */

#ifndef CODI_ADR
    Info << "DAInputVolCoord. " << endl;
    Info << "Setting volume coordinates. " << endl;
#endif

    pointField meshPoints = mesh_.points();

    label counterI = 0;
    forAll(meshPoints, i)
    {
        for (label j = 0; j < 3; j++)
        {
            meshPoints[i][j] = input[counterI];
            counterI++;
        }
    }
    // Moving JST meshes: the input is the undeformed mesh of all time steps
    if (isA<dynamicMotionSolverFvMesh>(mesh_))
    {
        DAMeshMotion::setPoints(mesh_, meshPoints);
        return;
    }
    DAUtility::movePoints(mesh_, meshPoints);
    if (daOption_.getAllOptions().subDict("dynamicMesh").getLabel("active"))
    {
        mesh_.moving(true);
    }
    else
    {
        mesh_.moving(false);
    }

    return;
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
