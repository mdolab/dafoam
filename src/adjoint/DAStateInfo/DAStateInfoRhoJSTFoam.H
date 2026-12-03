/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Child class for DARhoJSTFoam

\*---------------------------------------------------------------------------*/

#ifndef DAStateInfoRhoJSTFoam_H
#define DAStateInfoRhoJSTFoam_H

#include "DAStateInfo.H"
#include "addToRunTimeSelectionTable.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
      Class DAStateInfoRhoJSTFoam Declaration
\*---------------------------------------------------------------------------*/

class DAStateInfoRhoJSTFoam
    : public DAStateInfo
{

public:
    TypeName("DARhoJSTFoam");
    // Constructors

    //- Construct from components
    DAStateInfoRhoJSTFoam(
        const word modelType,
        const fvMesh& mesh,
        const DAOption& daOption,
        const DAModel& daModel);

    //- Destructor
    virtual ~DAStateInfoRhoJSTFoam()
    {
    }
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
