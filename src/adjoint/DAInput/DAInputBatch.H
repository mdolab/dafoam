/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Reverse AD products for batched volume-coordinate inputs.

\*---------------------------------------------------------------------------*/

#ifndef DAInputBatch_H
#define DAInputBatch_H

#include "word.H"
#include "label.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

class DASolver;

/// Compute the transposed coordinate product, splitting mesh points across passes when requested.
void calcXvJacTVecProduct(
    DASolver& solver,
    const word& inputName,
    const double* values,
    const word& outputName,
    const word& outputType,
    const double* seed,
    double* product);

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
