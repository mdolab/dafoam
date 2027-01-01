/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#include "DAInputTimeSource.H"
#include "scalarIOList.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

defineTypeNameAndDebug(DAInputTimeSource, 0);
addToRunTimeSelectionTable(DAInput, DAInputTimeSource, dictionary);
// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

DAInputTimeSource::DAInputTimeSource(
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

void DAInputTimeSource::run(const scalarList& input)
{
    /*
    Description:
        Time-spectral method: store the time derivative of the conserved output (DAOutputConserved), which
        couples one time instance to the others. DAResidualRhoJSTFoam::addTimeResidual adds it to the residuals

    Input:
        input: the time derivative, in the same order as DAOutputConserved
    */

    if (!mesh_.foundObject<scalarIOList>("timeSource"))
    {
        mesh_.objectRegistry::store(new scalarIOList(
            IOobject("timeSource", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
            input.size()));
    }
    scalarList& source = mesh_.lookupObjectRef<scalarIOList>("timeSource");
    source = input;
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
