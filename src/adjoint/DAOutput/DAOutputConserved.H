/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Child class for conserved output: the cell volumes and the cell-integrated conservative
        variables of DARhoJSTFoam (time-spectral method)

\*---------------------------------------------------------------------------*/

#ifndef DAOutputConserved_H
#define DAOutputConserved_H

#include "DAOutput.H"
#include "addToRunTimeSelectionTable.H"
#include "mixedFvPatchFields.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
      Class DAOutputConserved Declaration
\*---------------------------------------------------------------------------*/

class DAOutputConserved
    : public DAOutput
{

protected:
public:
    TypeName("conserved");
    // Constructors

    //- Construct from components
    DAOutputConserved(
        const word outputName,
        const word outputType,
        fvMesh& mesh,
        const DAOption& daOption,
        DAModel& daModel,
        const DAIndex& daIndex,
        DAResidual& daResidual,
        UPtrList<DAFunction>& daFunctionList);

    //- Destructor
    virtual ~DAOutputConserved()
    {
    }

    virtual void run(scalarList& output);

    virtual label size()
    {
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
