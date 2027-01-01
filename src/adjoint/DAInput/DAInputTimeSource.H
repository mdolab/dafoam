/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Child class for time source input: the time derivative of the conserved output (time-spectral method)

\*---------------------------------------------------------------------------*/

#ifndef DAInputTimeSource_H
#define DAInputTimeSource_H

#include "DAInput.H"
#include "addToRunTimeSelectionTable.H"
#include "mixedFvPatchFields.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
      Class DAInputTimeSource Declaration
\*---------------------------------------------------------------------------*/

class DAInputTimeSource
    : public DAInput
{

protected:
public:
    TypeName("timeSource");
    // Constructors

    //- Construct from components
    DAInputTimeSource(
        const word inputName,
        const word inputType,
        fvMesh& mesh,
        const DAOption& daOption,
        const DAModel& daModel,
        const DAIndex& daIndex);

    //- Destructor
    virtual ~DAInputTimeSource()
    {
    }

    virtual void run(const scalarList& input);

    virtual label size()
    {
        // see DAOutputConserved for the order of the array
        return daIndex_.nLocalAdjointStates + mesh_.nCells();
    }

    virtual label distributed()
    {
        return 1;
    }
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
