/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    A density-based JST solver with the ANK/NK primal solvers, see
    DARhoJSTFoam.H

\*---------------------------------------------------------------------------*/

#include "DARhoJSTFoam.H"
#include "IFstream.H"
#include "OFstream.H"
#include "DAMeshMotion.H"
#include "dynamicMotionSolverFvMesh.H"
#include "dynamicRefineFvMesh.H"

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
      MRFPtr_(nullptr),
      alphaPorosityPtr_(nullptr),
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
    dynamicFvMesh& mesh = dynamic_cast<dynamicFvMesh&>(meshPtr_());

    // the primal convergence tolerance is NewtonKrylov finalRelTol (not primalMinResTol). checkPrimalFailure compares
    // the final relative residual with it
    const dictionary& rhoJST = daOptionPtr_->getAllOptions().subDict("rhoJST");
    primalMinResTol_ = rhoJST.subDict("NewtonKrylov").getOrDefault<scalar>("finalRelTol", 1e-8);

    // unsteady: all the time controls are from rhoJST.unsteady, not from system/controlDict. Set the time step
    // and end time in runTime before createAdjoint.H, which sizes the function lists of each time step with them
    const dictionary& unsteadyDict = rhoJST.subDict("unsteady");
    unsteady_ = unsteadyDict.getOrDefault<label>("active", 0);
    // Refinement is primal-only. Moving meshes use a separate ALE path.
    if (isA<dynamicRefineFvMesh>(mesh))
    {
        if (daOptionPtr_->getAllOptions().subDict("useAD").getWord("mode") != "none")
        {
            FatalErrorInFunction
                << "JST refinement requires CFD with useAD.mode = none"
                << exit(FatalError);
        }
        const IOdictionary dynamicDict(IOobject(
            "dynamicMeshDict", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE, false));
        const dictionary& coeffs = dynamicDict.optionalSubDict("dynamicRefineFvMeshCoeffs");
        refineInterval_ = coeffs.get<label>("refineInterval");
        if (refineInterval_ < 0 || dynamicDict.found("solvers"))
        {
            FatalErrorInFunction
                << "JST refinement requires refineInterval >= 0 and no motion solvers"
                << exit(FatalError);
        }
        useJSTSensor_ = coeffs.getOrDefault<word>("field", "") == "jstSensor";
    }
    else if (mesh.dynamic())
    {
        if (!unsteady_)
        {
            FatalErrorInFunction
                << "Moving JST requires rhoJST.unsteady.active"
                << exit(FatalError);
        }
        if (!isA<dynamicMotionSolverFvMesh>(mesh))
        {
            FatalErrorInFunction
                << "Moving JST requires dynamicMotionSolverFvMesh in constant/dynamicMeshDict"
                << exit(FatalError);
        }
        // movingWallVelocity and the JST flux must use the same BDF mesh
        // velocity. JST supplies the turbulence time derivative itself.
        const auto& schemes = mesh.lookupObject<fvSchemes>("fvSchemes").subDict("ddtSchemes");
        if (schemes.getWord("default") != "steadyState" || schemes.getWord("ddt(U)") != "backward")
        {
            FatalErrorInFunction
                << "Moving JST requires default steadyState and ddt(U) backward in ddtSchemes"
                << exit(FatalError);
        }
    }
    if (unsteady_)
    {
        const scalar deltaT = unsteadyDict.get<scalar>("deltaT");
        const scalar endTime = unsteadyDict.get<scalar>("endTime");
        writeInterval_ = unsteadyDict.get<label>("writeInterval");
        checkpointInterval_ = unsteadyDict.getOrDefault<label>("checkpointInterval", 1);
        if (!(deltaT > 0 && endTime >= deltaT && writeInterval_ > 0 && checkpointInterval_ > 0))
        {
            FatalErrorIn("DARhoJSTFoam::initSolver")
                << "rhoJST.unsteady needs deltaT > 0, endTime >= deltaT, writeInterval > 0 and checkpointInterval > 0. Got deltaT "
                << deltaT << ", endTime " << endTime << ", writeInterval " << writeInterval_ << abort(FatalError);
        }
        runTime.setDeltaT(deltaT);
        runTime.setEndTime(endTime);
        if (mesh.dynamic() && daOptionPtr_->getAllOptions().subDict("useAD").getWord("mode") != "none")
        {
            DAMeshMotion::init(mesh);
        }
    }
    else
    {
        // steady: the time index is the nonlinear iteration index, and the end time is the total maxIters
        // of all NewtonKrylov modes, not from system/controlDict
        const dictionary& nkDict = rhoJST.subDict("NewtonKrylov");
        label maxIters = 0;
        for (const word& mode : {"ANKD", "ANK", "ANKE", "NK"})
        {
            maxIters += nkDict.get<label>(mode + "_maxIters");
        }
        runTime.setDeltaT(1.0);
        runTime.setEndTime(max(maxIters, 1));
    }

#include "createFieldsRhoJST.H"

    this->initMeshObjects();
}

void DARhoJSTFoam::initMeshObjects()
{
    // Keep OpenFOAM's mapped flow fields. Recreate the objects that cache
    // wall cells, function faces, local/global indices and PETSc addressing.
    fvMesh& mesh = meshPtr_();
    if (daIndexPtr_.valid())
    {
        daNewtonKrylovPtr_.clear();
        daFvSourcePtr_.clear();
        // These non-owning lists contain the objects allocated by setDAFunctionList.
        forAll(daFunctionPtrList_, i)
        {
            delete daFunctionPtrList_.set(i, nullptr);
            delete daTimeOpPtrList_.set(i, nullptr);
        }
        daResidualPtr_.clear();
        daFieldPtr_.clear();
        daIndexPtr_.clear();
        daStateInfoPtr_.clear();
        daRegressionPtr_.clear();
        daModelPtr_.clear();
        daTurbulenceModelPtr_.clear();
        // Rotating zones cache face indices as well.
        MRFPtr_().MRFZoneListDF::reset(MRFPtr_());
    }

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
    // the supported RAS models: SA, SA-neg, SST, and GEKO
    if (turbModelName != "SpalartAllmaras" && turbModelName != "SpalartAllmarasNEG"
        && turbModelName != "kOmegaSST" && turbModelName != "GEKO" && turbModelName != "dummy")
    {
        FatalErrorIn("DARhoJSTFoam::initSolver")
            << "DARhoJSTFoam supports only the dummy (aka laminar), SpalartAllmaras, SpalartAllmarasNEG, kOmegaSST, and GEKO RAS models, not "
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

void DARhoJSTFoam::rebuildAfterRefinement()
{
    // Refresh wall functions and mass flux before evaluating mapped BCs.
    const_cast<nearWallDist&>(turbulencePtr_->y()).correct();
    phiPtr_() = fvc::flux(rhoUPtr_());
    List<scalarList> history;
    history.transfer(functionTimeSteps_);
    this->initMeshObjects();
    functionTimeSteps_.transfer(history);
    // For merged cells derive pressure and temperature from mapped mass,
    // momentum and energy before recomputing turbulence and boundary data.
    refCast<DAResidualRhoJSTFoam>(daResidualPtr_()).updatePrimitiveFromConservative();
    this->updateStateBoundaryConditions();
}

bool DARhoJSTFoam::refineMesh()
{
    // OpenFOAM handles selection, refinement, coarsening and field mapping.
    dynamicFvMesh& mesh = dynamic_cast<dynamicFvMesh&>(meshPtr_());
    // Expose the area-weighted face sensor as a registered cell field only
    // during mesh.update(). Other fields (e.g. rho) are already registered.
    autoPtr<volScalarField> sensor;
    if (useJSTSensor_)
    {
        const auto& residual = refCast<DAResidualRhoJSTFoam>(daResidualPtr_());
        sensor.reset(new volScalarField(
            IOobject("jstSensor", mesh.time().timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
            fvc::average(residual.calcJSTShockSensor())));
    }
    // Coarsening must average the transported density times each turbulence
    // variable. Restore its primitive value on the mapped grid.
    const volScalarField& rho = rhoPtr_();
    const wordList& names = stateInfo_["modelStates"];
    PtrList<volScalarField> conserved(names.size());
    forAll(names, i)
    {
        conserved.set(i, new volScalarField(IOobject("jstRho" + names[i], mesh.time().timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE), rho * mesh.lookupObject<volScalarField>(names[i])));
    }
    if (!mesh.update())
    {
        return false;
    }
    forAll(names, i)
    {
        mesh.lookupObjectRef<volScalarField>(names[i]).ref() = conserved[i]() / rho();
    }
    return true;
}

label DARhoJSTFoam::solvePrimal()
{
    /*
    Description:
        Run ANK and optionally NK to get converged state variables, starting
        from the current fields (the initial fields or the previous primal
        solution). The functions are printed after each nonlinear
        iteration, and the solution is written to the time folder of the
        last iteration
    */

#if defined(CODI_ADF) || defined(CODI_ADR)
    FatalErrorIn("DARhoJSTFoam::solvePrimal")
        << "Run the JST primal on the non-AD solver. "
        << "For forward mode call solveForward on the ADF solver afterwards."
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
    const wordList vectorStateNames(stateInfo_["volVectorStates"]);
    wordList scalarStateNames(stateInfo_["volScalarStates"]);
    scalarStateNames.append(stateInfo_["modelStates"]);
    List<vectorField> vectorStates0(vectorStateNames.size());
    List<scalarField> scalarStates0(scalarStateNames.size());
    auto saveStates = [&]() {
        forAll(vectorStateNames, idxI)
        {
            vectorStates0[idxI] = mesh.lookupObject<volVectorField>(vectorStateNames[idxI]).primitiveField();
        }
        forAll(scalarStateNames, idxI)
        {
            scalarStates0[idxI] = mesh.lookupObject<volScalarField>(scalarStateNames[idxI]).primitiveField();
        }
    };
    saveStates();

    // the number of steps for the function value lists (endTime/deltaT)
    const label nSteps = round(runTime.endTime().value() / runTime.deltaT().value());

    // update the BCs, and the conservative and turbulence intermediate
    // variables (rho, rhoU, rhoE, nut, alphat) from p, U, T, nuTilda
    this->updateStateBoundaryConditions();

    // SST and GEKO: set the near wall omega to its wall function value (the near wall constraint of the omega residual),
    // as the primal of the segregated solvers does at its first iteration. Otherwise, the initial near wall
    // omega (e.g., the freestream value) gives a near wall residual many orders of magnitude larger than the
    // others, which distorts the reference residual norm and the CFL ramp of ANK
    if (mesh.foundObject<volScalarField>("omega"))
    {
        mesh.lookupObjectRef<volScalarField>("omega").correctBoundaryConditions();
        daTurbulenceModelPtr_->updateIntermediateVariables();
    }

    // unsteady: dual time stepping, one ANK/NK solve per physical time step
    if (unsteady_)
    {
        return this->solveUnsteady();
    }

    // Restart ANK/NK only after a topology change. Preserve the total
    // iteration budget and the function history across grid changes.
    scalar relResNorm = 1.0;
    label nIters = 0;
    while (true)
    {
        bool changed = false;
        daNewtonKrylovPtr_->setIterCallback(
            [this, &runTime, &changed, nIters, nSteps](label iterI) {
                if (!iterI)
                {
                    return false;
                }
                const label step = nIters + iterI;
                runTime.setTime(scalar(step), step);
                daTurbulenceModelPtr_->printYPlus(true);
                this->calcAllFunctions(true);
                // Leave at least one iteration to solve on the new mesh.
                changed = refineInterval_ && step < nSteps && step % refineInterval_ == 0 && this->refineMesh();
                return changed;
            },
            nIters ? nSteps - nIters : labelMax);

        nIters += daNewtonKrylovPtr_->solve(nkResNormRef_, relResNorm);
        daNewtonKrylovPtr_->setIterCallback(nullptr);
        if (!changed)
        {
            break;
        }

        this->rebuildAfterRefinement();
        // A failed retry must restore fields sized for the current topology.
        saveStates();
    }

    // the primal residual for checkPrimalFailure: the final residual norm
    // relative to the reference residual norm
    daGlobalVarPtr_->primalMaxRes = relResNorm;

    // final functions and solution at the time of the last iteration (at
    // least 1, so that the function value list is not empty)
    const label finalIndex = max(nIters, 1);
    runTime.setTime(scalar(finalIndex), finalIndex);
    Info << "Final functions:" << endl;
    this->calcAllFunctions(1);
    this->printElapsedTime(runTime, 1);

    // Write connectivity beside the final fields, even if refinement was earlier.
    if (refineInterval_)
    {
        mesh.setInstance(runTime.timeName());
    }
    runTime.writeNow();
    prevPrimalSolTime_ = runTime.value();
    primalFinalTimeIndex_ = finalIndex;

    // write the mesh to files
    mesh.write();

    Info << "End\n"
         << endl;

    // A NaN would pass the residual comparison in checkPrimalFailure().
    // If NK stalled, keep the solution, so that its functions are still reported.
    const bool keepStalled = std::isfinite(relResNorm) && daNewtonKrylovPtr_->nkStalled();
    if (keepStalled)
    {
        Info << "********************************************" << nl
             << "WARNING: NK stalled at relative residual " << relResNorm << ". The primal" << nl
             << "solution is NOT converged, but its functions are still reported." << nl
             << "********************************************" << endl;
    }
    const label primalFail = !std::isfinite(relResNorm) || (!keepStalled && this->checkPrimalFailure());
    if (primalFail)
    {
        // Restore all primary fields before rebuilding boundary and conservative fields for the retry.
        Info << "Restoring the saved states on the current mesh" << endl;
        forAll(vectorStateNames, idxI)
        {
            volVectorField& state = mesh.lookupObjectRef<volVectorField>(vectorStateNames[idxI]);
            state.primitiveFieldRef() = vectorStates0[idxI];
        }
        forAll(scalarStateNames, idxI)
        {
            volScalarField& state = mesh.lookupObjectRef<volScalarField>(scalarStateNames[idxI]);
            state.primitiveFieldRef() = scalarStates0[idxI];
        }
        this->updateStateBoundaryConditions();
    }

    return primalFail;
#endif
}

label DARhoJSTFoam::solveForward(Mat dRdWTPC)
{
    /*
    Description:
        Solve R_W W' = -R_x x' at the converged primal solution. The design seed
        x' is already in the mesh and input fields. The adjoint preconditioner
        approximates (R_W S)^T, where S contains the state normalization factors.
    */
#ifdef CODI_ADF
    const label n = daIndexPtr_->nLocalAdjointStates;
    scalarList states(n), residual(n);
    daFieldPtr_->ofField2State(states.begin());
    autoPtr<DAOutput> output = DAOutput::New(
        "residual", "residual", meshPtr_(), daOptionPtr_(), daModelPtr_(), daIndexPtr_(), daResidualPtr_(), daFunctionPtrList_);

    // JST reconstructs phi from the primitive states. Refresh the flux before
    // inletOutlet selects its branches, just as for the adjoint residual.
    this->calcResiduals();
    this->updateStateBoundaryConditions();
    this->calcResiduals();

    // With zero state seeds the residual gradient is the direct input contribution.
    this->updateStateBoundaryConditions();
    output->run(residual);
    Vec rhs, solution;
    VecCreateMPI(PETSC_COMM_WORLD, n, PETSC_DECIDE, &rhs);
    VecDuplicate(rhs, &solution);
    VecSet(solution, 0.0);
    PetscScalar* b;
    VecGetArray(rhs, &b);
    forAll(residual, i)
    {
        b[i] = -residual[i].getGradient();
    }
    VecRestoreArray(rhs, &b);

    // Convert normalized Krylov directions to primitive state sensitivities.
    List<double> scale(n, 1.0);
    this->normalizeGradientVec(scale.begin());
    auto seedStates = [&](Vec direction, double factor) {
        const PetscScalar* v;
        VecGetArrayRead(direction, &v);
        forAll(states, i)
        {
            states[i].setGradient(factor * scale[i] * v[i]);
        }
        VecRestoreArrayRead(direction, &v);
        this->updateOFFields(states.begin());
    };

    // The design seed stays active. Remove its contribution from each directional
    // derivative so that GMRES sees only the linear operator R_W S.
    // A right-preconditioned direction has a residual of order one. Scale its
    // seed relative to the direct residual to avoid cancellation on subtraction.
    PetscReal rhsNorm;
    VecNorm(rhs, NORM_2, &rhsNorm);
    const double factor = std::max(1.0, rhsNorm) / std::sqrt(std::numeric_limits<double>::epsilon());
    auto multiply = [&](Vec x, Vec y) {
        seedStates(x, factor);
        output->run(residual);
        PetscScalar* values;
        VecGetArray(y, &values);
        forAll(residual, i)
        {
            values[i] = residual[i].getGradient();
        }
        VecRestoreArray(y, &values);
        VecAXPY(y, 1.0, rhs);
        VecScale(y, 1.0 / factor);
    };
    Mat jac, pc;
    MatCreateShell(PETSC_COMM_WORLD, n, n, PETSC_DECIDE, PETSC_DECIDE, &multiply, &jac);
    auto matVec = +[](Mat mat, Vec x, Vec y) -> PetscErrorCode {
        decltype(multiply)* action;
        MatShellGetContext(mat, &action);
        (*action)(x, y);
        return 0;
    };
    MatShellSetOperation(jac, MATOP_MULT, (void (*)(void))matVec);
    MatTranspose(dRdWTPC, MAT_INITIAL_MATRIX, &pc);
    KSP ksp;
    KSPCreate(PETSC_COMM_WORLD, &ksp);
    daLinearEqnPtr_->createMLRKSP(jac, pc, ksp);
    label fail = daLinearEqnPtr_->solveLinearEqn(ksp, rhs, solution);
    KSPConvergedReason reason;
    KSPGetConvergedReason(ksp, &reason);
    if (!fail && reason > 0)
    {
        // Accumulate one sample per physical step with both direct and state seeds.
        seedStates(solution, 1.0);
        if (!unsteady_)
        {
            runTimePtr_->setTime(1.0, 1);
        }
        if (unsteady_)
        {
            tangentOldOld_.transfer(tangentOld_);
            tangentOld_ = states;
        }
        primalFinalTimeIndex_ = runTimePtr_->timeIndex();
        this->calcAllFunctions(1);
    }
    KSPDestroy(&ksp);
    MatDestroy(&pc);
    MatDestroy(&jac);
    VecDestroy(&solution);
    VecDestroy(&rhs);
    return fail || reason <= 0;
#else
    FatalErrorInFunction << "The tangent solve requires the ADF build" << abort(FatalError);
    return 1;
#endif
}

label DARhoJSTFoam::solveUnsteady()
{
    /*
    Description:
        Unsteady primal with dual time stepping. For each physical time step (rhoJST.unsteady deltaT, up to
        endTime), DANewtonKrylov::advanceTime stores the current conservative states as the old time level, then
        ANK/NK (DANewtonKrylov::solve) converge the unsteady residuals R(W) + d(V*W)/dt = 0 with the second order
        backward scheme (BDF1 for the first step). The convergence (finalRelTol) of each step is relative to the
        initial residual of that step. The functions are computed at every time step, and the fields are written
        every rhoJST.unsteady writeInterval time steps and at the last step. Moving meshes start at time zero.
        Fixed-grid restart: start from a written time folder copied to 0 (with its _0 files and
        the same deltaT), the first step then uses BDF2. The fields must be at the initial state when called.

    Output:
        return 1 if a time step gives a non-finite residual, otherwise 0
    */

#if defined(CODI_ADF) || defined(CODI_ADR)
    return 1;
#else
    Time& runTime = runTimePtr_();
    dynamicFvMesh& mesh = dynamic_cast<dynamicFvMesh&>(meshPtr_());

    const bool amr = isA<dynamicRefineFvMesh>(mesh);
    const bool motion = mesh.dynamic() && !amr;
    // Do not retain checkpoints for a primal-only simulation.
    const bool save = daOptionPtr_->getAllOptions().subDict("useAD").getWord("mode") != "none";
    if (motion && save)
    {
        // A previous primal solution left the mesh at the end time
        DAMeshMotion::move(mesh, 0);
        this->updateStateBoundaryConditions();
    }

    // deltaT and endTime are set from rhoJST.unsteady in initSolver
    const scalar deltaT = runTime.deltaT().value();
    const label nSteps = round(runTime.endTime().value() / deltaT);

    // the functions are computed once per time step below, not after each nonlinear iteration
    daNewtonKrylovPtr_->setIterCallback(nullptr);

    // the max relative residual and the number of time steps that did not reach finalRelTol (primalMinResTol_)
    const scalar relTol = primalMinResTol_;
    scalar maxRelResNorm = 0.0;
    label nNotConverged = 0;

    const label n = daIndexPtr_->nLocalAdjointStates;
    scalarList previous(n);
    replayStart_ = -1;
    replay_.clear();
    checkpoints_.setSize(save ? (nSteps - 1) / checkpointInterval_ + 2 : 0);
    for (label step = 1; step <= nSteps; step++)
    {
        // Map the two converged time levels before forming the next BDF
        // derivative. No topology changes are allowed inside the inner solve.
        if (amr)
        {
            runTime.setTime(step * deltaT, step);
            if (refineInterval_ && step % refineInterval_ == 0)
            {
                PtrList<volScalarField> old;
                if (step > 1)
                {
                    daNewtonKrylovPtr_->exportOldState(old);
                }
                if (this->refineMesh())
                {
                    this->rebuildAfterRefinement();
                    if (step > 1)
                    {
                        daNewtonKrylovPtr_->importOldState(old, step - 1);
                    }
                }
            }
        }
        // Shift the converged fields into the previous time level.
        daNewtonKrylovPtr_->advanceTime(deltaT, step == 1);
        if (save && (step - 1) % checkpointInterval_ == 0)
        {
            auto& cp = checkpoints_[(step - 1) / checkpointInterval_];
            daNewtonKrylovPtr_->saveCheckpoint(cp);
            cp.primitive.setSize(n);
            daFieldPtr_->ofField2State(cp.primitive.begin());
            cp.previous = step == 1 ? cp.primitive : previous;
        }
        // BDF2 needs the primitive state preceding the next checkpoint too.
        if (save && step % checkpointInterval_ == 0)
        {
            daFieldPtr_->ofField2State(previous.begin());
        }
        if (motion)
        {
            // Advance deltaT0 for backward meshPhi, then use the exact JST time.
            ++runTime;
        }
        if (!amr)
        {
            runTime.setTime(step * deltaT, step);
        }
        if (motion)
        {
            if (save)
            {
                // Differentiable motion, which the adjoint repeats for each step
                DAMeshMotion::move(mesh, step);
            }
            else
            {
                mesh.update();
                // Allocate the second volume level before the next movePoints.
                mesh.V00();
            }
            this->updateStateBoundaryConditions();
        }
        const bool writeStep = (step % writeInterval_ == 0) || (step == nSteps);

        // Courant number at the start of the step, as OpenFOAM's compressibleCourantNo.H (rhoPimpleFoam), with the
        // mass flux of the interpolated momentum: Co = 0.5*deltaT*sum_faces(|phi|)/(rho*V), mean volume weighted
        surfaceScalarField massFlux(linearInterpolate(rhoUPtr_()) & mesh.Sf());
        scalar maxGCLError = 0.0;
        if (motion)
        {
            // Report the Courant number relative to the moving faces.
            const surfaceScalarField meshFlux(fvc::meshPhi(UPtr_()));
            massFlux -= linearInterpolate(rhoPtr_()) * meshFlux;

            // Geometric conservation: the swept face volumes must balance
            // BDF(V) in each cell, including the first (Euler) step.
            const scalarField& V = mesh.V();
            const scalarField& V0 = mesh.V0();
            const scalarField& V00 = mesh.V00();
            const scalarField volumeChange(step == 1 ? V - V0 : 1.5 * (V - V0) - 0.5 * (V0 - V00));
            const scalarField error(volumeChange / V - deltaT * fvc::div(meshFlux)().primitiveField());
            maxGCLError = gMax(mag(error));
        }
        const scalarField sumPhi(fvc::surfaceSum(mag(massFlux))().primitiveField());
        const scalarField& rhoCells = rhoPtr_().primitiveField();
        const scalarField Co(0.5 * deltaT * sumPhi / mesh.V().field() / rhoCells);
        const scalar CoMin = gMin(Co);
        const scalar CoMax = gMax(Co);
        const scalar CoMean = 0.5 * (gSum(sumPhi) / gSum(mesh.V().field() * rhoCells)) * deltaT;

        // the elapsed time and this line leave two empty lines between the steps in the log
        Info << nl << "Time = " << runTime.timeName() << nl
             << "Courant Number mean: " << CoMean << " min: " << CoMin << " max: " << CoMax << endl;
        if (motion)
        {
            Info << "Max relative geometric conservation error = " << maxGCLError << endl;
        }

        // the reference residual of each step is its initial residual
        scalar resNormRef = -1.0;
        scalar relResNorm = 1.0;
        daNewtonKrylovPtr_->solve(resNormRef, relResNorm);

        // Write connectivity alongside both scheduled and diagnostic output.
        if (amr && (writeStep || !std::isfinite(relResNorm)))
        {
            mesh.setInstance(runTime.timeName());
        }
        if (!std::isfinite(relResNorm))
        {
            Info << "Time step " << step << " gave a non-finite residual. Primal solution failed!" << endl;
            daGlobalVarPtr_->primalMaxRes = relResNorm;
            runTime.writeNow();
            mesh.write();
            return 1;
        }
        if (save)
        {
            // Save the boundary phi used by inletOutlet. The AD solvers load it in setJSTStep
            mkDir(runTime.path() / "phiBC");
            OFstream phiFile(runTime.path() / "phiBC" / Foam::name(step));
            phiFile << daNewtonKrylovPtr_->phiBC() << endl;
        }
        maxRelResNorm = max(maxRelResNorm, relResNorm);
        if (relResNorm > relTol)
        {
            nNotConverged++;
        }

        // yPlus, the functions, and the elapsed time at every step
        daTurbulenceModelPtr_->printYPlus(true);
        this->calcAllFunctions(true);
        this->printElapsedTime(runTime, 1);

        if (writeStep)
        {
            // The BDF2 restart format only stores flow history on a fixed grid.
            if (!mesh.dynamic())
            {
                daNewtonKrylovPtr_->writeOldTime();
            }
            runTime.writeNow();
        }
    }

    if (save)
    {
        checkpoints_.last().primitive.setSize(n);
        daFieldPtr_->ofField2State(checkpoints_.last().primitive.begin());
    }
    Info << "Unsteady: max relative residual " << maxRelResNorm << " of " << nSteps << " time steps, "
         << nNotConverged << " time steps did not reach relTol " << relTol << endl;
    daGlobalVarPtr_->primalMaxRes = maxRelResNorm;

    prevPrimalSolTime_ = runTime.value();
    primalFinalTimeIndex_ = runTime.timeIndex();

    // Dynamic meshes report missed convergence to the CFD driver.
    mesh.write();

    Info << "End\n"
         << endl;

    return mesh.dynamic() ? this->checkPrimalFailure() : 0;
#endif
}

label DARhoJSTFoam::getJSTStep(label step, double* levels)
{
#if defined(CODI_ADF) || defined(CODI_ADR)
    FatalErrorInFunction << "Replay requires the primal build" << abort(FatalError);
    return 0;
#else
    // The same interval can be traversed in either direction. Replay only
    // missing interior steps and take its endpoint from the next checkpoint.
    const label block = (step - 1) / checkpointInterval_;
    const label start = block * checkpointInterval_;
    if (step < 1 || step > primalFinalTimeIndex_ || block >= checkpoints_.size())
    {
        FatalErrorInFunction << "No JST checkpoint for step " << step << abort(FatalError);
    }
    const label n = daIndexPtr_->nLocalAdjointStates;
    const scalar dt = runTimePtr_->deltaTValue();
    const bool motion = dynamic_cast<dynamicFvMesh&>(meshPtr_()).dynamic();
    const auto& cp = checkpoints_[block];
    if (replayStart_ != start)
    {
        const label end = min(start + checkpointInterval_, primalFinalTimeIndex_);
        Info << "JST checkpoint " << start << ", replay through " << end - 1 << endl;
        replay_.setSize(end - start + 2);
        replay_[0] = cp.previous;
        replay_[1] = cp.primitive;
        replay_.last() = checkpoints_[block + 1].primitive;
        runTimePtr_->setTime(start * dt, start);
        if (motion)
        {
            DAMeshMotion::move(meshPtr_(), start);
        }
        this->updateOFFields(cp.primitive.begin());
        daNewtonKrylovPtr_->restoreCheckpoint(cp);
        for (label i = start + 1; i < end; i++)
        {
            if (i > start + 1)
            {
                daNewtonKrylovPtr_->advanceTime(dt, false);
            }
            runTimePtr_->setTime(i * dt, i);
            if (motion)
            {
                // the same sequence as in solveUnsteady
                DAMeshMotion::move(meshPtr_(), i);
                this->updateStateBoundaryConditions();
            }
            scalar ref = -1.0, rel = 1.0;
            daNewtonKrylovPtr_->solve(ref, rel);
            if (!std::isfinite(rel))
            {
                replayStart_ = -1;
                return 0;
            }
            auto& state = replay_[i - start + 1];
            state.setSize(n);
            daFieldPtr_->ofField2State(state.begin());
        }
        replayStart_ = start;
    }
    for (label k = 0; k < 3; k++)
    {
        const auto& state = replay_[step - start + 1 - k];
        std::copy(state.begin(), state.end(), levels + k * n);
    }
    // The primal fields are used to assemble the preconditioner at this step.
    runTimePtr_->setTime(step * dt, step);
    if (motion)
    {
        DAMeshMotion::move(meshPtr_(), step);
    }
    this->updateOFFields(levels);
    const label order = step == 1 && cp.steps == 1 ? 1 : 2;
    // Replay ends at the last interior step. The PC must use the order
    // of the requested step, in particular at the BDF1 startup.
    daNewtonKrylovPtr_->setBDFOrder(order);
    if (step == 1 && order == 2)
    {
        // A restart supplies fixed conservative data at t = -dt.
        std::copy(cp.oldOld.begin(), cp.oldOld.end(), levels + 2 * n);
    }
    return order;
#endif
}

void DARhoJSTFoam::setJSTStep(label step, label order, const double* levels)
{
#if defined(CODI_ADF) || defined(CODI_ADR)
    // Set the clock before touching oldTime so OpenFOAM cannot shift the
    // history after we assign it. Both AD modes differentiate the same BDF.
    const label n = daIndexPtr_->nLocalAdjointStates;
    runTimePtr_->setTime(step * runTimePtr_->deltaTValue(), step);
    if (dynamic_cast<dynamicFvMesh&>(meshPtr_()).dynamic())
    {
        DAMeshMotion::move(meshPtr_(), step);
    }
    auto& residual = refCast<DAResidualRhoJSTFoam>(daResidualPtr_());
    residual.bdfOrder = order;
    residual.restartHistory.clear();
    if (step == 1 && order == 2)
    {
        residual.restartHistory.setSize(n);
        std::copy(levels + 2 * n, levels + 3 * n, residual.restartHistory.begin());
    }
    // Load the boundary phi that the primal solver used at this step
    IFstream phiFile(runTimePtr_->path() / "phiBC" / Foam::name(step));
    phiFile() >> residual.phiBC;

    scalarList current(n);
    std::copy(levels, levels + n, current.begin());
    this->updateOFFields(current.begin());

    // Initial data are fixed. At later steps ADF carries both previous
    // solutions' derivatives, while ADR registers each old level separately.
    auto history = [&](label k, label i) -> scalar {
#ifdef CODI_ADF
        if (step > k)
        {
            return k == 1 ? tangentOld_[i] : tangentOldOld_[i];
        }
#endif
        return levels[k * n + i];
    };
    wordList names(stateInfo_["volScalarStates"]);
    names.append(stateInfo_["modelStates"]);
    // oldTime() allocates lazily. Its next access can shift the current
    // field into the old level, so create both levels before assigning either.
    UPtr_->oldTime().oldTime();
    for (const word& name : names)
    {
        meshPtr_->lookupObjectRef<volScalarField>(name).oldTime().oldTime();
    }
    for (label k = 1; k <= 2; k++)
    {
        auto& U = k == 1 ? UPtr_->oldTime() : UPtr_->oldTime().oldTime();
        forAll(U, i)
        {
            for (label d = 0; d < 3; d++)
            {
                U[i][d] = history(k, daIndexPtr_->getLocalAdjointStateIndex("U", i, d));
            }
        }
        for (const word& name : names)
        {
            auto& field = meshPtr_->lookupObjectRef<volScalarField>(name);
            auto& old = k == 1 ? field.oldTime() : field.oldTime().oldTime();
            forAll(old, i)
            {
                old[i] = history(k, daIndexPtr_->getLocalAdjointStateIndex(name, i));
            }
        }
    }
    // Refresh inletOutlet branch decisions before evaluating functions or taping.
    this->calcResiduals();
    this->updateStateBoundaryConditions();
#endif
}

label DARhoJSTFoam::setupEigenOperator(const scalar shift, const scalar linearTol)
{
    /*
    Description:
        Set up the linear stability operator about the converged steady solution. Only
        available for the original (non-AD) steady solver. See
        DANewtonKrylov::setupEigenOperator for details.

    Input:
        shift: real shift in 1/s used in the shift-invert operator (L - shift*I)^-1

        linearTol: relative tolerance of the GMRES solve in each inverse application

    Output:
        return: the local length of the state vectors on this rank
    */

#if defined(CODI_ADF) || defined(CODI_ADR)
    FatalErrorInFunction << "Use the original primal solver for stability analysis" << abort(FatalError);
    return 0;
#else
    if (unsteady_)
    {
        FatalErrorInFunction << "Stability analysis requires a steady base flow" << abort(FatalError);
    }
    return daNewtonKrylovPtr_->setupEigenOperator(shift, linearTol);
#endif
}

label DARhoJSTFoam::applyEigenOperator(Vec x, Vec y, const label inverse)
{
    /*
    Description:
        Apply y = L*x (inverse = 0) or y = (L - shift*I)^-1 * x (inverse = 1), where L is
        the linearized flow operator. See DANewtonKrylov::applyEigenOperator.

    Input:
        x: the input vector in the scaled NK state variables

        inverse: 0 to apply L, 1 to apply the shift-invert operator

    Output:
        y: the output vector

        return: 0 on success, or the negative KSP converged reason if GMRES fails
    */

#if defined(CODI_ADF) || defined(CODI_ADR)
    FatalErrorInFunction << "Use the original primal solver for stability analysis" << abort(FatalError);
    return -1;
#else
    return daNewtonKrylovPtr_->applyEigenOperator(x, y, inverse);
#endif
}

#if !defined(CODI_ADF) && !defined(CODI_ADR)
// Write the central difference (plus - minus)/(2*step) of a field, including its patch
// values, as a new field named <field name><suffix> in the current time folder. The
// written field uses calculated patches, so it is only for visualization.
template<class FieldType>
static void writeModeDifference(
    const FieldType& plus,
    const FieldType& minus,
    const scalar step,
    const word& suffix)
{
    const fvMesh& mesh = plus.mesh();
    FieldType mode(
        IOobject(plus.name() + suffix, mesh.time().timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE, false),
        (plus - minus) / (2 * step));
    if (!mode.write())
    {
        FatalErrorInFunction << "Could not write mode field " << mode.name() << abort(FatalError);
    }
}
#endif

void DARhoJSTFoam::writeEigenMode(Vec direction, const word& suffix)
{
#if defined(CODI_ADF) || defined(CODI_ADR)
    FatalErrorInFunction << "Use the original primal solver for stability analysis" << abort(FatalError);
#else
    /*
    Description:
        Convert one part (real or imaginary) of an eigenvector from the scaled NK state
        variables to perturbations of the primitive variables U, p, T, rho, and the
        turbulence variables, and write them as OpenFOAM fields for visualization.
        The conversion is a central difference about the base flow w0:
            q' = (q(w0 + h*v) - q(w0 - h*v)) / (2*h),  h = 1e-6/max|v|
        where q(w) gives the primitive fields (with boundary values) from the state w,
        using the same thermo model and boundary conditions as the solver.
        The fields are reset to the base flow at the end.

    Input:
        direction: the real or imaginary part of the eigenvector v

        suffix: appended to each field name, e.g., "Mode1Real" gives UMode1Real,
        pMode1Real, TMode1Real, rhoMode1Real, nuTildaMode1Real

    Output:
        The fields written in the current time folder
    */

    PetscReal norm;
    VecNorm(direction, NORM_INFINITY, &norm);
    const scalar step = norm > 0.0 ? 1e-6 / norm : 1.0;
    DANewtonKrylov& nk = daNewtonKrylovPtr_();
    nk.perturbEigenBase(direction, -step);

    const volVectorField uMinus(UPtr_());
    wordList names({"p", "T", "rho"});
    names.append(stateInfo_["modelStates"]);
    PtrList<volScalarField> minus(names.size());
    forAll(names, i)
    {
        minus.set(i, new volScalarField(meshPtr_->lookupObject<volScalarField>(names[i])));
    }

    nk.perturbEigenBase(direction, step);
    writeModeDifference(UPtr_(), uMinus, step, suffix);
    forAll(names, i)
    {
        writeModeDifference(meshPtr_->lookupObject<volScalarField>(names[i]), minus[i], step, suffix);
    }
    nk.restoreEigenBase();
#endif
}

void DARhoJSTFoam::finishEigenOperator()
{
    /*
    Description:
        Reset the fields to the steady base flow and free the PETSc objects created
        in setupEigenOperator.
    */

#if !defined(CODI_ADF) && !defined(CODI_ADR)
    daNewtonKrylovPtr_->finishEigenOperator();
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
