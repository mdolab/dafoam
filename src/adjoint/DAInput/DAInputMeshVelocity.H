/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Child class for mesh velocity input: the velocity of each mesh point (time-spectral method)

\*---------------------------------------------------------------------------*/

#ifndef DAInputMeshVelocity_H
#define DAInputMeshVelocity_H

#include "DAInput.H"
#include "addToRunTimeSelectionTable.H"
#include "mixedFvPatchFields.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
      Class DAInputMeshVelocity Declaration
\*---------------------------------------------------------------------------*/

class DAInputMeshVelocity
    : public DAInput
{

protected:
public:
    TypeName("meshVelocity");
    // Constructors

    //- Construct from components
    DAInputMeshVelocity(
        const word inputName,
        const word inputType,
        fvMesh& mesh,
        const DAOption& daOption,
        const DAModel& daModel,
        const DAIndex& daIndex);

    //- Destructor
    virtual ~DAInputMeshVelocity()
    {
    }

    virtual void run(const scalarList& input);

    virtual label size()
    {
        return daIndex_.nLocalXv;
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
