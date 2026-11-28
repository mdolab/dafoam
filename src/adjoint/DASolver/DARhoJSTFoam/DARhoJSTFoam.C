/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    This class is integrated from rhoJSTFoam (a density-based JST solver
    with the ANK/NK solvers for OpenFOAM), see DARhoJSTFoam.H

\*---------------------------------------------------------------------------*/

#include "DARhoJSTFoam.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

defineTypeNameAndDebug(DARhoJSTFoam, 0);
addToRunTimeSelectionTable(DASolver, DARhoJSTFoam, dictionary);
// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

DARhoJSTFoam::DARhoJSTFoam(
    char* argsAll,
    PyObject* pyOptions)
    : DASolver(argsAll, pyOptions),
      pThermoPtr_(nullptr),
      UPtr_(nullptr),
      rhoPtr_(nullptr),
      rhoUPtr_(nullptr),
      rhoEPtr_(nullptr),
      phiPtr_(nullptr),
      phiUpPtr_(nullptr),
      phiEpPtr_(nullptr),
      amaxSfPtr_(nullptr),
      fvSourcePtr_(nullptr),
      fvSourceEnergyPtr_(nullptr),
      daFvSourcePtr_(nullptr),
      turbulencePtr_(nullptr),
      daTurbulenceModelPtr_(nullptr),
      daNewtonKrylovPtr_(nullptr)
{
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

void DARhoJSTFoam::initSolver()
{
    /*
    Description:
        Initialize variables for DASolver: the thermo, the primitive and
        conservative variables, the JST fluxes, the turbulence models, the
        DAFoam adjoint objects, fvSource, and the ANK/NK solver
    */

    Info << "Initializing fields for DARhoJSTFoam" << endl;
    Time& runTime = runTimePtr_();
    fvMesh& mesh = meshPtr_();

#include "createFieldsRhoJST.H"

    // read the RAS model from constant/turbulenceProperties
    const word turbModelName(
        IOdictionary(
            IOobject(
                "turbulenceProperties",
                mesh.time().constant(),
                mesh,
                IOobject::MUST_READ,
                IOobject::NO_WRITE,
                false))
            .subDict("RAS")
            .lookup("RASModel"));
    // the supported RAS models: SA and SST
    if (turbModelName != "SpalartAllmaras" && turbModelName != "kOmegaSST")
    {
        FatalErrorIn("DARhoJSTFoam::initSolver")
            << "DARhoJSTFoam supports only the SpalartAllmaras and kOmegaSST RAS models, not "
            << turbModelName << abort(FatalError);
    }
    daTurbulenceModelPtr_.reset(DATurbulenceModel::New(turbModelName, mesh, daOptionPtr_()));

#include "createAdjoint.H"

    // initialize fvSource
    const dictionary& allOptions = daOptionPtr_->getAllOptions();
    if (allOptions.subDict("fvSource").toc().size() != 0)
    {
        Info << "Initializing DASource" << endl;
        word sourceName = allOptions.subDict("fvSource").toc()[0];
        word fvSourceType = allOptions.subDict("fvSource").subDict(sourceName).getWord("type");
        daFvSourcePtr_.reset(DAFvSource::New(
            fvSourceType, mesh, daOptionPtr_(), daModelPtr_(), daIndexPtr_()));
    }

#if !defined(CODI_ADF) && !defined(CODI_ADR)
    // the ANK/NK primal solver. The turbulence variables are the model
    // states of DAStateInfo (e.g., nuTilda for SA)
    daNewtonKrylovPtr_.reset(new DANewtonKrylov(
        mesh,
        daOptionPtr_(),
        daModelPtr_(),
        daIndexPtr_(),
        daResidualPtr_(),
        stateInfo_["modelStates"]));
#endif
}

label DARhoJSTFoam::solvePrimal()
{
    /*
    Description:
        Run the enabled RK4, ANK and NK stages to get converged state variables, starting
        from the current fields (the initial fields or the previous primal
        solution). The functions are printed after each nonlinear
        iteration, and the solution is written to the time folder of the
        last iteration
    */

#if defined(CODI_ADF) || defined(CODI_ADR)
    FatalErrorIn("DARhoJSTFoam::solvePrimal")
        << "DARhoJSTFoam does not support the primal solution in the AD modes "
        << "(e.g., useAD-mode: forward). Use useAD-mode: reverse"
        << abort(FatalError);
    return 1;
#else

    Time& runTime = runTimePtr_();
    fvMesh& mesh = meshPtr_();
    // reset time to 0
    runTime.setTime(0.0, 0);

    // Save the starting states (the last converged solution, or the initial fields). If this solve
    // fails, they are restored below, so that the next primal solve (e.g., a shorter line-search
    // step after a failed trial design) does not warm start from the diverged fields.
    const wordList& vectorStateNames = stateInfo_["volVectorStates"];
    wordList scalarStateNames(stateInfo_["volScalarStates"]);
    scalarStateNames.append(stateInfo_["modelStates"]);
    List<vectorField> vectorStates0(vectorStateNames.size());
    forAll(vectorStateNames, idxI)
    {
        vectorStates0[idxI] = mesh.lookupObject<volVectorField>(vectorStateNames[idxI]).primitiveField();
    }
    List<scalarField> scalarStates0(scalarStateNames.size());
    forAll(scalarStateNames, idxI)
    {
        scalarStates0[idxI] = mesh.lookupObject<volScalarField>(scalarStateNames[idxI]).primitiveField();
    }

    // the number of steps for the function value lists (endTime/deltaT)
    const label nSteps = round(runTime.endTime().value() / runTime.deltaT().value());

    // update the BCs, and the conservative and turbulence intermediate
    // variables (rho, rhoU, rhoE, nut, alphat) from p, U, T, nuTilda
    this->updateStateBoundaryConditions();

    // SST: set the near wall omega to its wall function value (the near wall constraint of the omega residual),
    // as the primal of the segregated solvers does at its first iteration. Otherwise, the initial near wall
    // omega (e.g., the freestream value) gives a near wall residual many orders of magnitude larger than the
    // others, which distorts the reference residual norm and the CFL ramp of ANK
    if (mesh.foundObject<volScalarField>("omega"))
    {
        mesh.lookupObjectRef<volScalarField>("omega").correctBoundaryConditions();
        daTurbulenceModelPtr_->updateIntermediateVariables();
    }

    // Record functions each iteration and print them with yPlus on reporting iterations,
    // with the time index set to the iteration index
    daNewtonKrylovPtr_->setIterCallback(
        [this, &runTime, nSteps](label iterI, bool print)
        {
            if (iterI >= 1 && iterI <= nSteps)
            {
                runTime.setTime(scalar(iterI), iterI);
                daTurbulenceModelPtr_->printYPlus(print);
                this->calcAllFunctions(print);
            }
        });

    // run the active stages in RK4 -> ANK -> NK order. The reference residual norm for relTol is the one
    // of the first (cold start) primal solution
    scalar relResNorm = 1.0;
    label nIters = daNewtonKrylovPtr_->solve(nkResNormRef_, relResNorm);

    // the primal residual for checkPrimalFailure: the final residual norm
    // relative to the reference residual norm
    daGlobalVarPtr_->primalMaxRes = relResNorm;

    // final functions and solution at the time of the last iteration (at
    // least 1, so that the function value list is not empty)
    const label finalIndex = max(nIters, 1);
    if (finalIndex > nSteps)
    {
        FatalErrorIn("DARhoJSTFoam::solvePrimal")
            << "The number of nonlinear iterations " << finalIndex
            << " is larger than endTime/deltaT " << nSteps
            << " in system/controlDict! Increase endTime." << abort(FatalError);
    }
    runTime.setTime(scalar(finalIndex), finalIndex);
    Info << "Final functions:" << endl;
    this->calcAllFunctions(1);
    this->printElapsedTime(runTime, 1);

    runTime.writeNow();
    prevPrimalSolTime_ = runTime.value();
    primalFinalTimeIndex_ = finalIndex;

    // write the mesh to files
    mesh.write();

    Info << "End\n"
         << endl;

    const label primalFail = this->checkPrimalFailure();
    if (primalFail)
    {
        // restore the starting states and their BCs (the intermediate variables, e.g., rho, rhoU,
        // rhoE, nut, are recomputed from them at the start of the next solve)
        Info << "Restoring the states to their values at the start of this primal solve" << endl;
        forAll(vectorStateNames, idxI)
        {
            volVectorField& state = mesh.lookupObjectRef<volVectorField>(vectorStateNames[idxI]);
            state.primitiveFieldRef() = vectorStates0[idxI];
            state.correctBoundaryConditions();
        }
        forAll(scalarStateNames, idxI)
        {
            volScalarField& state = mesh.lookupObjectRef<volScalarField>(scalarStateNames[idxI]);
            state.primitiveFieldRef() = scalarStates0[idxI];
            state.correctBoundaryConditions();
        }
    }

    return primalFail;
#endif
}

void DARhoJSTFoam::calcdRdWT(
    const label isPC,
    Mat dRdWT)
{
    /*
    Description:
        Compute the adjoint preconditioner dRdWTPC from the approximate
        Jacobian of DANewtonKrylov (the same as the NK preconditioner,
        transformed to the adjoint states and transposed). The coloring-based
        dRdWT is not supported.

    Input:
        isPC: must be 1

    Output:
        dRdWT: the preconditioner matrix. It must be created (MatCreate)
        before calling this function
    */

    if (isPC != 1)
    {
        FatalErrorIn("DARhoJSTFoam::calcdRdWT")
            << "DARhoJSTFoam only supports isPC = 1 (the adjoint "
            << "preconditioner from DANewtonKrylov)" << abort(FatalError);
    }

#if defined(CODI_ADF) || defined(CODI_ADR)
    FatalErrorIn("DARhoJSTFoam::calcdRdWT")
        << "Call calcdRdWT from the original (non-AD) solver" << abort(FatalError);
#else
    Info << "Computing dRdWTPC from DANewtonKrylov " << runTimePtr_->elapsedCpuTime() << " s" << endl;

    // update the BCs, intermediate variables, fluxes, and BC coefficients at
    // the current states
    this->updateStateBoundaryConditions();
    this->calcResiduals();

    daNewtonKrylovPtr_->calcAdjointPCMat(dRdWT);

    Info << "dRdWTPC computed " << runTimePtr_->elapsedCpuTime() << " s" << endl;

    wordList writeJacobians;
    daOptionPtr_->getAllOptions().readEntry<wordList>("writeJacobians", writeJacobians);
    if (writeJacobians.found("dRdWT") || writeJacobians.found("all"))
    {
        DAUtility::writeMatrixBinary(dRdWT, "dRdWTPC");
    }
#endif
}

void DARhoJSTFoam::runColoring()
{
    /*
    Description:
        No coloring is needed for DARhoJSTFoam because its adjoint
        preconditioner is the approximate Jacobian of DANewtonKrylov
    */
    Info << "DARhoJSTFoam: no coloring needed, skip runColoring" << endl;
}

} // End namespace Foam

// ************************************************************************* //
