/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/
#include "DASolvers.H"
#include "DARhoJSTFoam.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

// Constructors
DASolvers::DASolvers(
    char* argsAll,
    PyObject* pyOptions)
    : argsAll_(argsAll),
      pyOptions_(pyOptions),
      DASolverPtr_(nullptr)
{
    DASolverPtr_.reset(DASolver::New(argsAll, pyOptions));
}

// Each library owns a separate solver. Only passive field values cross this boundary.
label DASolvers::getJSTStep(label step, double* levels)
{
    return refCast<DARhoJSTFoam>(DASolverPtr_()).getJSTStep(step, levels);
}

void DASolvers::setJSTStep(label step, label order, const double* levels)
{
    refCast<DARhoJSTFoam>(DASolverPtr_()).setJSTStep(step, order, levels);
}

// The tangent solve is specific to JST, just like the stability operator below.
label DASolvers::solveForward(Mat dRdWTPC)
{
    return refCast<DARhoJSTFoam>(DASolverPtr_()).solveForward(dRdWTPC);
}

// Linear stability (eigenvalue) analysis interface. It is only implemented in DARhoJSTFoam,
// so these functions cast DASolverPtr_ to DARhoJSTFoam; refCast gives a fatal error for any
// other solver. See DARhoJSTFoam.C and DANewtonKrylov.C for the descriptions.
// NOTE: unlike the other wrappers, which are inline in DASolvers.H and call virtual functions
// of the base DASolver class, these are defined here because they are not DASolver virtual
// functions and need the full DARhoJSTFoam class for the cast. Keeping #include "DARhoJSTFoam.H"
// in this .C file avoids pulling the DARhoJSTFoam and DANewtonKrylov headers into DASolvers.H.
label DASolvers::setupEigenOperator(const double shift, const double linearTol)
{
    return refCast<DARhoJSTFoam>(DASolverPtr_()).setupEigenOperator(shift, linearTol);
}

label DASolvers::applyEigenOperator(Vec x, Vec y, const label inverse)
{
    return refCast<DARhoJSTFoam>(DASolverPtr_()).applyEigenOperator(x, y, inverse);
}

void DASolvers::writeEigenMode(Vec direction, const word& suffix)
{
    refCast<DARhoJSTFoam>(DASolverPtr_()).writeEigenMode(direction, suffix);
}

void DASolvers::finishEigenOperator()
{
    refCast<DARhoJSTFoam>(DASolverPtr_()).finishEigenOperator();
}

DASolvers::~DASolvers()
{
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
