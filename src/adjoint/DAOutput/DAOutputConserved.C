/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#include "DAResidualRhoJSTFoam.H"
#include "DAOutputConserved.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

defineTypeNameAndDebug(DAOutputConserved, 0);
addToRunTimeSelectionTable(DAOutput, DAOutputConserved, dictionary);
// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

DAOutputConserved::DAOutputConserved(
    const word outputName,
    const word outputType,
    fvMesh& mesh,
    const DAOption& daOption,
    DAModel& daModel,
    const DAIndex& daIndex,
    DAResidual& daResidual,
    UPtrList<DAFunction>& daFunctionList)
    : DAOutput(
        outputName,
        outputType,
        mesh,
        daOption,
        daModel,
        daIndex,
        daResidual,
        daFunctionList)
{
}

void DAOutputConserved::run(scalarList& output)
{
    /*
    Description:
        Assign V*(1, rho, rhoU, rhoE, rho*turbulence variables) of each local cell to the output array, where V is
        the cell volume. The time-spectral operator applied to this output gives DAInputTimeSource
    */

    const volScalarField& rho = mesh_.lookupObject<volScalarField>("rho");
    const volVectorField& rhoU = mesh_.lookupObject<volVectorField>("rhoU");
    const volScalarField& rhoE = mesh_.lookupObject<volScalarField>("rhoE");
    const wordList& turbNames = stateInfo_["modelStates"];
    const label width = 6 + turbNames.size();
    const scalarField& V = mesh_.V();
    forAll(V, cellI)
    {
        const label i0 = width * cellI;
        output[i0] = V[cellI];
        output[i0 + 1] = V[cellI] * rho[cellI];
        for (label d = 0; d < 3; d++)
        {
            output[i0 + 2 + d] = V[cellI] * rhoU[cellI][d];
        }
        output[i0 + 5] = V[cellI] * rhoE[cellI];
    }
    forAll(turbNames, t)
    {
        const volScalarField& q = mesh_.lookupObject<volScalarField>(turbNames[t]);
        forAll(V, cellI)
        {
            output[width * cellI + 6 + t] = V[cellI] * rho[cellI] * q[cellI];
        }
    }
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
