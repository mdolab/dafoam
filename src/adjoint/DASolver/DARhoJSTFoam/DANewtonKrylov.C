/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        ANK/NK primal solver for DARhoJSTFoam, see DANewtonKrylov.H.

\*---------------------------------------------------------------------------*/

#include "DANewtonKrylov.H"

// The ANK/NK solver works with PETSc doubles, so it is only compiled in the
// original (non-AD) mode. The AD libraries never run the primal solver
#if !defined(CODI_ADF) && !defined(CODI_ADR)

#include "IOmanip.H"
#include "turboMixingPlaneFvPatchField.H"
#include "dynamicFvMesh.H"
#include <algorithm>
#include <sstream>
#include <iomanip>

// * * * * * * * * * * * * * * * Local Functions  * * * * * * * * * * * * * //

namespace Foam
{

typedef DAResidualRhoJSTFoam::JacBlock JacBlock;
typedef DAResidualRhoJSTFoam::CellState CellState;

// Number of shift-invert GMRES solves in the current eigenvalue computation, printed by
// applyEigenOperator so the user can follow the progress; reset by setupEigenOperator
static label eigenSolveCount = 0;

// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

DANewtonKrylov::DANewtonKrylov(
    fvMesh& mesh,
    const DAOption& daOption,
    DAModel& daModel,
    const DAIndex& daIndex,
    DAResidual& daResidual,
    const wordList& turbNames)
    : mesh_(mesh),
      daOption_(daOption),
      daModel_(daModel),
      daIndex_(daIndex),
      daResidual_(refCast<DAResidualRhoJSTFoam>(daResidual)),
      thermo_(mesh.thisDb().lookupObjectRef<fluidThermo>("thermophysicalProperties")),
      rho_(mesh.lookupObjectRef<volScalarField>("rho")),
      rhoU_(mesh.lookupObjectRef<volVectorField>("rhoU")),
      rhoE_(mesh.lookupObjectRef<volScalarField>("rhoE")),
      U_(mesh.lookupObjectRef<volVectorField>("U")),
      e_(thermo_.he()),
      p_(mesh.lookupObjectRef<volScalarField>("p")),
      psi_(thermo_.psi()),
      phi_(mesh.lookupObjectRef<surfaceScalarField>("phi")),
      amaxSf_(mesh.lookupObjectRef<surfaceScalarField>("amaxSf")),
      turbulence_(mesh.thisDb().lookupObjectRef<compressible::turbulenceModel>("turbulenceProperties")),
      pRes_(mesh.lookupObject<volScalarField>("pRes")),
      URes_(mesh.lookupObject<volVectorField>("URes")),
      TRes_(mesh.lookupObject<volScalarField>("TRes")),
      turbNames_(turbNames),
      turbVars_(turbNames.size()),
      turbRes_(turbNames.size()),
      turbResPerVol_(turbNames.size(), 0),
      nkDict_(daOption.getAllOptions().subDict("rhoJST").subDict("NewtonKrylov")),
      turbFrozen_(false),
      unsteady_(daOption.getAllOptions().subDict("rhoJST").subDict("unsteady").getOrDefault<label>("active", 0)),
      dtPhys_(1.0),
      bdfCoeffs_(0.0),
      nTimeSteps_(0),
      wOld_(),
      wOldOld_(),
      nTurb_(turbNames.size()),
      nVars_(5 + turbNames.size()),
      nCells_(mesh.nCells()),
      globalCells_(mesh.nCells()),
      nbrGlobalCells_(mesh.boundary().size()),
      adjIdx_(mesh.nCells() * (5 + turbNames.size()), -1),
      nbrAdjIdx_(mesh.boundary().size()),
      WRef_(5 + turbNames.size(), 1.0),
      CFL_(1.0),
      nFuncEvals_(0),
      e0_(mesh.nCells(), 0.0),
      resScale_(mesh.nCells(), 1.0),
      useApproxRes_(false),
      frozenSensor_(nullptr),
      useCTS_(false),
      ctsBlocks_(25 * mesh.nCells(), 0.0),
      iterCallback_(nullptr),
      wVec0_(nullptr),
      wVec1_(nullptr),
      rVec0_(nullptr),
      rVec1_(nullptr),
      rVecBase_(nullptr),
      dWVec_(nullptr),
      dTInv_(nullptr),
      dRdW_(nullptr),
      dRdWPC_(nullptr),
      ksp_(nullptr)
{
    // turbulence variables and their residuals (registered by DAModel)
    forAll(turbNames_, idxI)
    {
        turbVars_.set(idxI, &mesh.lookupObjectRef<volScalarField>(turbNames_[idxI]));
        turbRes_.set(idxI, &mesh.lookupObject<volScalarField>(turbNames_[idxI] + "Res"));
    }

    // the residual fields are per unit volume if they are listed in normalizeResiduals,
    // otherwise they are already multiplied by the cell volume (see the normalizeResiduals macro)
    const wordList normResList = daOption_.getOption<wordList>("normalizeResiduals");
    pResPerVol_ = normResList.found("pRes");
    UResPerVol_ = normResList.found("URes");
    TResPerVol_ = normResList.found("TRes");
    forAll(turbNames_, idxI)
    {
        turbResPerVol_[idxI] = normResList.found(turbNames_[idxI] + "Res");
    }

    this->readOptions();

    // global adjoint state index of each local cell and variable, in the NK
    // variable order: p (mass), U (momentum), T (energy), turbulence
    forAll(rho_, cellI)
    {
        const label i0 = nVars_ * cellI;
        adjIdx_[i0] = daIndex_.getGlobalAdjointStateIndex("p", cellI);
        for (label d = 0; d < 3; d++)
        {
            adjIdx_[i0 + 1 + d] = daIndex_.getGlobalAdjointStateIndex("U", cellI, d);
        }
        adjIdx_[i0 + 4] = daIndex_.getGlobalAdjointStateIndex("T", cellI);
        forAll(turbNames_, idxI)
        {
            adjIdx_[i0 + 5 + idxI] = daIndex_.getGlobalAdjointStateIndex(turbNames_[idxI], cellI);
        }
    }

    this->calcNbrIndices();

    // NOTE: the PETSc objects (vectors, PC matrix, matrix-free Jacobian, KSP)
    // are created at the beginning of solve() and destroyed at its end, so
    // they do not take memory during the adjoint computation
}

// * * * * * * * * * * * * * * * * Destructor  * * * * * * * * * * * * * * * //

DANewtonKrylov::~DANewtonKrylov()
{
    this->destroyPETScObjects();
}

// * * * * * * * * * * * * * Private Member Functions  * * * * * * * * * * * //

void DANewtonKrylov::createPETScObjects()
{
    /*
    Description:
        Create the PETSc vectors, the PC matrix dRdWPC_, and the matrix-free
        Jacobian dRdW_ for solve(). The KSP is created by createKSP. Call
        destroyPETScObjects to free them
    */

    // create the vectors. Each processor owns the nVars_ states of its
    // local cells, in the same order as the global cell index
    const label localSize = nVars_ * nCells_;
    VecCreate(PETSC_COMM_WORLD, &wVec0_);
    VecSetSizes(wVec0_, localSize, PETSC_DETERMINE);
    VecSetFromOptions(wVec0_);
    VecDuplicate(wVec0_, &wVec1_);
    VecDuplicate(wVec0_, &rVec0_);
    VecDuplicate(wVec0_, &rVec1_);
    VecDuplicate(wVec0_, &rVecBase_);
    VecDuplicate(wVec0_, &dWVec_);
    VecDuplicate(wVec0_, &dTInv_);

    // create the PC matrix (block AIJ, nVars_ x nVars_ blocks). Preallocate
    // one block for the cell itself plus one per neighbour cell, split into
    // the local (diagonal) and off-processor parts
    List<PetscInt> dnnz(nCells_, 1);
    List<PetscInt> onnz(nCells_, 0);
    forAll(mesh_.owner(), faceI)
    {
        dnnz[mesh_.owner()[faceI]]++;
        dnnz[mesh_.neighbour()[faceI]]++;
    }
    forAll(mesh_.boundary(), patchI)
    {
        if (mesh_.boundary()[patchI].coupled())
        {
            const labelUList& faceCells = mesh_.boundary()[patchI].faceCells();
            forAll(faceCells, faceI)
            {
                if (globalCells_.isLocal(nbrGlobalCells_[patchI][faceI]))
                {
                    dnnz[faceCells[faceI]]++;
                }
                else
                {
                    onnz[faceCells[faceI]]++;
                }
            }
        }
    }
    MatCreateBAIJ(
        PETSC_COMM_WORLD,
        nVars_,
        localSize,
        localSize,
        PETSC_DETERMINE,
        PETSC_DETERMINE,
        0,
        dnnz.begin(),
        0,
        onnz.begin(),
        &dRdWPC_);
    MatSetOption(dRdWPC_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);

    // create the matrix-free Jacobian (finite difference of FormFunction)
    MatCreateMFFD(
        PETSC_COMM_WORLD,
        localSize,
        localSize,
        PETSC_DETERMINE,
        PETSC_DETERMINE,
        &dRdW_);
    MatMFFDSetFunction(dRdW_, FormFunction, this);
}

void DANewtonKrylov::destroyPETScObjects()
{
    /*
    Description:
        Destroy the PETSc objects of solve() to free their memory, e.g., the
        PC matrix and its ASM/ILU factorization are not needed by the adjoint.
        PETSc Destroy functions do nothing for null objects and set the
        pointers to null, so this can be called more than once
    */

    KSPDestroy(&ksp_);
    MatDestroy(&dRdW_);
    MatDestroy(&dRdWPC_);
    VecDestroy(&wVec0_);
    VecDestroy(&wVec1_);
    VecDestroy(&rVec0_);
    VecDestroy(&rVec1_);
    VecDestroy(&rVecBase_);
    VecDestroy(&dWVec_);
    VecDestroy(&dTInv_);
}

void DANewtonKrylov::readOptions()
{
    /*
    Description:
        Read the NewtonKrylov subdictionary of the rhoJST option.
        ANK defaults are from
        Yildirim et al. 2019 Table 2 and ADflow
    */

    // --- modes: ANKD, ANK, ANKE, then NK. A mode ends at maxIters or exitTol (relative to the reference
    // residual norm), whichever comes first; maxIters 0 skips it
    const wordList ankModes({"ANKD", "ANK", "ANKE"});
    const FixedList<scalar, 3> defaultExitTol({1e-2, 1e-4, 0.0});
    forAll(ankModes, modeI)
    {
        ankModeMaxIters_[modeI] = nkDict_.getOrDefault<label>(ankModes[modeI] + "_maxIters", modeI == 1 ? 200 : 0);
        ankModeExitTol_[modeI] = nkDict_.getOrDefault<scalar>(ankModes[modeI] + "_exitTol", defaultExitTol[modeI]);
    }
    nkMaxIters_ = nkDict_.getOrDefault<label>("NK_maxIters", 100);
    // CFD convergence in any mode: finalRelTol is relative to the reference residual norm
    finalRelTol_ = nkDict_.getOrDefault<scalar>("finalRelTol", 1e-8);
    finalAbsTol_ = nkDict_.getOrDefault<scalar>("finalAbsTol", 1e-16);

    // --- GMRES and PC, same names as adjEqnOption
    kspOpts_.GMRESRelTol = nkDict_.getOrDefault<scalar>("gmresRelTol", 0.01);
    kspOpts_.GMRESMaxIters = nkDict_.getOrDefault<label>("gmresMaxIters", 100);
    kspOpts_.GMRESRestart = nkDict_.getOrDefault<label>("gmresRestart", kspOpts_.GMRESMaxIters);
    kspOpts_.ASMOverlap = nkDict_.getOrDefault<label>("asmOverlap", 2);
    kspOpts_.globalPCIters = nkDict_.getOrDefault<label>("globalPCIters", 2);
    kspOpts_.localPCIters = nkDict_.getOrDefault<label>("localPCIters", 3);
    kspOpts_.PCFillLevel = nkDict_.getOrDefault<label>("pcFillLevel", 2);
    // natural keeps the OpenFOAM cell order, which is more robust for the
    // ILU of boundary layer meshes than rcm
    kspOpts_.matOrdering = nkDict_.getOrDefault<word>("jacMatReOrdering", "natural");

    // --- NK: max pseudo-time CFL, recompute the PC matrix every PCLag iterations
    nkCFLMax_ = nkDict_.getOrDefault<scalar>("NK_CFLMax", 1e8);
    nkPCLag_ = nkDict_.getOrDefault<label>("NK_PCLag", 1);
    nkMaxItersToHalveRes_ = nkDict_.getOrDefault<label>("NK_maxItersToHalveRes", 50);

    // --- ANK (ANKD, ANK, ANKE)
    // CFL: initial, SER minimum base, max, mRDM factor, SER exponent, cutback
    ankCFL0_ = nkDict_.getOrDefault<scalar>("ANK_CFL0", 5.0);
    ankCFLMin0_ = nkDict_.getOrDefault<scalar>("ANK_CFLMin0", 1.0);
    ankCFLMax_ = nkDict_.getOrDefault<scalar>("ANK_CFLMax", 1e5);
    ankCFLFactor_ = nkDict_.getOrDefault<scalar>("ANK_CFLFactor", 10.0);
    ankCFLExponent_ = nkDict_.getOrDefault<scalar>("ANK_CFLExponent", 0.5);
    ankCFLCutback_ = nkDict_.getOrDefault<scalar>("ANK_CFLCutback", 0.5);
    // step size: min step, CFL ramp step, physicality and line search tols
    ankStepMin_ = nkDict_.getOrDefault<scalar>("ANK_stepMin", 0.01);
    ankConstCFLStep_ = nkDict_.getOrDefault<scalar>("ANK_constCFLStep", 0.4);
    ankPhysicalLSTol_ = nkDict_.getOrDefault<scalar>("ANK_physicalLSTol", 0.2);
    // max relative decrease of the turbulence variables
    ankPhysicalLSTolTurb_ = nkDict_.getOrDefault<scalar>("ANK_physicalLSTolTurb", 0.99);
    ankUnsteadyLSTol_ = nkDict_.getOrDefault<scalar>("ANK_unsteadyLSTol", 1.0);
    // adaptive PC lagging and the max linear residual
    ankPCUpdateTol_ = nkDict_.getOrDefault<scalar>("ANK_PCUpdateTol", 0.5);
    ankPCLag_ = nkDict_.getOrDefault<label>("ANK_PCLag", 10);
    ankLinResMax_ = nkDict_.getOrDefault<scalar>("ANK_linResMax", 0.1);
    ankCharTimeStepPhi_ = nkDict_.getOrDefault<scalar>("ANK_charTimeStepPhi", 0.1);
    ankMachInf_ = nkDict_.getOrDefault<scalar>("ANK_MachInf", daResidual_.machRef());

    Info << "NewtonKrylov mode controls (maxIters, exitTol):" << nl
         << "    ANKD " << ankModeMaxIters_[0] << ", " << ankModeExitTol_[0] << nl
         << "    ANK " << ankModeMaxIters_[1] << ", " << ankModeExitTol_[1] << nl
         << "    ANKE " << ankModeMaxIters_[2] << ", " << ankModeExitTol_[2] << nl
         << "    NK " << nkMaxIters_ << ", NK_maxItersToHalveRes " << nkMaxItersToHalveRes_ << nl
         << "    finalRelTol " << finalRelTol_ << ", finalAbsTol " << finalAbsTol_ << nl
         << "    gmresRelTol " << kspOpts_.GMRESRelTol
         << ", gmresMaxIters " << kspOpts_.GMRESMaxIters
         << ", gmresRestart " << kspOpts_.GMRESRestart << nl
         << "    asmOverlap " << kspOpts_.ASMOverlap
         << ", globalPCIters " << kspOpts_.globalPCIters
         << ", localPCIters " << kspOpts_.localPCIters
         << ", pcFillLevel " << kspOpts_.PCFillLevel
         << ", jacMatReOrdering " << kspOpts_.matOrdering << nl
         << "Advanced ANK controls:" << nl
         << "    ANK_CFL0 " << ankCFL0_ << ", ANK_CFLMin0 " << ankCFLMin0_
         << ", ANK_CFLMax " << ankCFLMax_
         << ", ANK_CFLFactor " << ankCFLFactor_
         << ", ANK_CFLExponent " << ankCFLExponent_
         << ", ANK_CFLCutback " << ankCFLCutback_ << nl
         << "    ANK_stepMin " << ankStepMin_
         << ", ANK_constCFLStep " << ankConstCFLStep_
         << ", ANK_physicalLSTol " << ankPhysicalLSTol_
         << ", ANK_physicalLSTolTurb " << ankPhysicalLSTolTurb_
         << ", ANK_unsteadyLSTol " << ankUnsteadyLSTol_ << nl
         << "    ANK_PCUpdateTol " << ankPCUpdateTol_
         << ", ANK_PCLag " << ankPCLag_
         << ", ANK_linResMax " << ankLinResMax_ << nl
         << "    VLR time stepping " << (daResidual_.machRef() > 0 ? "on" : "off")
         << ", ANK_MachInf " << ankMachInf_
         << ", ANK_charTimeStepPhi " << ankCharTimeStepPhi_ << endl;
    if (nkMaxIters_ > 0)
    {
        Info << "Advanced NK controls:" << nl
             << "    NK_CFLMax " << nkCFLMax_ << ", NK_PCLag " << nkPCLag_ << endl;
    }

    // warn if a turbulence variable has no equation relaxation factor in fvSolution: then
    // fvMatrix::relax() does nothing, so the ANKD turbulence solve is not relaxed and the
    // turbulence block of the ANK/ANKE/NK and adjoint preconditioners loses its diagonal dominance
    forAll(turbNames_, idxI)
    {
        if (!mesh_.relaxEquation(turbNames_[idxI]))
        {
            Info << nl
                 << "**************************************************************************" << nl
                 << "WARNING: no equation relaxation factor for " << turbNames_[idxI] << " found in" << nl
                 << "system/fvSolution relaxationFactors/equations! The ANKD turbulence solve" << nl
                 << "is NOT relaxed and the turbulence preconditioner of ANKD/ANK/ANKE/NK and" << nl
                 << "the adjoint is NOT made diagonally dominant. This may hurt convergence." << nl
                 << "Add e.g. \"(nuTilda|k|omega)\" 0.7; to relaxationFactors/equations." << nl
                 << "**************************************************************************" << nl
                 << endl;
        }
    }
}

void DANewtonKrylov::calcNbrIndices()
{
    /*
    Description:
        Store the global cell index and the global adjoint state indices in
        vol fields and use the coupled patch fields (processor, cyclic) to
        get the indices of the cell on the other side of each coupled face
    */

    // one field for the global cell index plus one per variable for the
    // adjoint state indices. The indices are exact in double precision
    PtrList<volScalarField> idxFields(1 + nVars_);
    forAll(idxFields, idxI)
    {
        idxFields.set(
            idxI,
            new volScalarField(
                IOobject(
                    "nkGlobalIdx" + Foam::name(idxI),
                    mesh_.time().timeName(),
                    mesh_,
                    IOobject::NO_READ,
                    IOobject::NO_WRITE,
                    false),
                mesh_,
                dimensionedScalar("idx", dimless, 0.0)));
    }
    forAll(rho_, cellI)
    {
        idxFields[0][cellI] = globalCells_.toGlobal(cellI);
        for (label v = 0; v < nVars_; v++)
        {
            idxFields[1 + v][cellI] = adjIdx_[nVars_ * cellI + v];
        }
    }
    forAll(idxFields, idxI)
    {
        idxFields[idxI].correctBoundaryConditions();
    }

    forAll(mesh_.boundary(), patchI)
    {
        if (mesh_.boundary()[patchI].coupled())
        {
            const label nFaces = mesh_.boundary()[patchI].size();
            labelList& nbrCells = nbrGlobalCells_[patchI];
            labelList& nbrAdj = nbrAdjIdx_[patchI];
            nbrCells.setSize(nFaces);
            nbrAdj.setSize(nVars_ * nFaces);

            const scalarField nbrIdx(idxFields[0].boundaryField()[patchI].patchNeighbourField());
            forAll(nbrIdx, faceI)
            {
                nbrCells[faceI] = label(std::round(nbrIdx[faceI]));
            }
            for (label v = 0; v < nVars_; v++)
            {
                const scalarField nbrAdjV(idxFields[1 + v].boundaryField()[patchI].patchNeighbourField());
                forAll(nbrAdjV, faceI)
                {
                    nbrAdj[nVars_ * faceI + v] = label(std::round(nbrAdjV[faceI]));
                }
            }
        }
    }
}

void DANewtonKrylov::calcWRef()
{
    /*
    Description:
        Reference values to scale the states and residuals so that all
        equations have similar magnitudes in GMRES and in the norms:
        the averages of rho, |rhoU|, rhoE, and for the turbulence variables
        <name>Ref from the ANK or NK dict. Defaults: nuTilda 1000
        times the laminar viscosity; k 0.01*U^2 with U = |rhoU|/rho, the
        peak k of turbulent boundary layers (k_max ~ 4.5*u_tau^2 with
        u_tau ~ 0.05*U);
        omega its maximum, which is the near wall value ~6*nu/(beta1*y^2),
        so the scaled omega is in (0, 1] although omega spans many orders of
        magnitude; others the average of |var|
    */
    WRef_[0] = gAverage(rho_.primitiveField());
    WRef_[1] = max(gAverage(mag(rhoU_.primitiveField())), SMALL);
    WRef_[2] = WRef_[1];
    WRef_[3] = WRef_[1];
    WRef_[4] = gAverage(rhoE_.primitiveField());
    forAll(turbNames_, idxI)
    {
        const word& name = turbNames_[idxI];
        scalar defaultRef = max(gAverage(mag(turbVars_[idxI].primitiveField())), SMALL);
        if (name == "nuTilda")
        {
            defaultRef = 1000.0 * gAverage(thermo_.mu()().primitiveField() / rho_.primitiveField());
        }
        else if (name == "k")
        {
            defaultRef = 0.01 * sqr(WRef_[1] / WRef_[0]);
        }
        else if (name == "omega")
        {
            defaultRef = max(gMax(turbVars_[idxI].primitiveField()), SMALL);
        }
        WRef_[5 + idxI] = nkDict_.getOrDefault<scalar>(name + "Ref", defaultRef);
    }

    // unsteady: not printed at every time step to keep the log compact
    if (unsteady_)
    {
        return;
    }
    Info << "NK state scaling (rho, rhoU, rhoE";
    forAll(turbNames_, idxI)
    {
        Info << ", " << turbNames_[idxI];
    }
    Info << "): " << WRef_[0] << " " << WRef_[1] << " " << WRef_[4];
    forAll(turbNames_, idxI)
    {
        Info << " " << WRef_[5 + idxI];
    }
    Info << endl;
}

/// Mark a field's patch coefficients for recomputation at their next evaluation.
template<class FieldType>
static void resetFieldBoundaryCoeffs(FieldType& field)
{
    auto& patches = field.boundaryFieldRef(false);
    forAll(patches, patchI)
    {
        patches[patchI].setUpdated(false);
    }
}

void DANewtonKrylov::resetBoundaryCoeffs()
{
    // fvMatrix assembly calls updateCoeffs() and can leave updated() true.
    // ANK/NK can then change the trial state or restore the frozen boundary phi.
    // A patch that still appears current can skip updateCoeffs() at its next
    // evaluation. For example, inletOutlet can reuse the previous inflow/outflow
    // choice and make the residual depend on which trial state was evaluated last.
    // Clear only the flag here so each patch recomputes its coefficients when
    // its inputs are ready (e.g., G for the omega wall function).
    resetFieldBoundaryCoeffs(U_);
    resetFieldBoundaryCoeffs(p_);
    resetFieldBoundaryCoeffs(thermo_.T());
    resetFieldBoundaryCoeffs(e_);
    forAll(turbVars_, t)
    {
        resetFieldBoundaryCoeffs(turbVars_[t]);
    }
}

void DANewtonKrylov::calcResiduals()
{
    /*
    Description:
        Compute the residuals from the current interior conservative and
        turbulence variables: the primitive variables and BCs from W, then
        nut/alphat (DAModel), then the JST residual (R_1 if useApproxRes_)
        and the turbulence residuals. These are the same residuals as the
        adjoint
    */

    daResidual_.setFrozenSensor(useApproxRes_ ? frozenSensor_.get() : nullptr);

    // restore the boundary mass flux used by the flux-dependent BCs (e.g.,
    // inletOutlet), frozen at the base state, see freezeBCFlux
    if (phiBC_.size())
    {
        forAll(phi_.boundaryField(), patchI)
        {
            phi_.boundaryFieldRef()[patchI] = phiBC_[patchI];
        }
    }

    this->resetBoundaryCoeffs();
    daResidual_.updatePrimitiveFromConservative();
    // bound the turbulence variables (primalVarBounds, e.g., nuTildaMin, kMin, omegaMin) so that the turbulence
    // model functions stay finite if a Newton update gives a negative value
    forAll(turbVars_, t)
    {
        DAUtility::boundVar(daOption_.getAllOptions(), turbVars_[t], 0);
    }
    daModel_.correctBoundaryConditions();
    daModel_.updateIntermediateVariables();

    dictionary options;
    options.set("isPC", 0);
    daResidual_.calcResiduals(options);
    daModel_.calcResiduals(options);
    // the time-spectral source, if set. The BDF term is added in getResidualVec
    daResidual_.addTimeResidual(turbNames_);

    daResidual_.setFrozenSensor(nullptr);
}

void DANewtonKrylov::freezeBCFlux()
{
    /*
    Description:
        Freeze the boundary mass flux phi (from the last residual evaluation,
        which must be at the base state) for the flux-dependent BCs such as
        inletOutlet. Otherwise, these BCs use the phi of the previous
        evaluation, so the residual is not a function of W only: at a far
        field face with phi ~ 0, the inflow/outflow switch can flip at every
        evaluation, which breaks the finite-difference Jacobian-vector
        products. The flux is updated at the start of each nonlinear
        iteration, so the converged solution uses its own flux
    */
    phiBC_.setSize(phi_.boundaryField().size());
    forAll(phi_.boundaryField(), patchI)
    {
        phiBC_[patchI] = phi_.boundaryField()[patchI];
    }
}

void DANewtonKrylov::setStateVec(Vec wVec, const word option)
{
    /*
    Description:
        The nVars_ states of local cell i are stored at nVars_*i, ...,
        nVars_*i + nVars_ - 1 (rho, rhoU, rhoE, turbulence), scaled by WRef_.
        option: "Var2Vec" fields -> vec, "Vec2Var" vec -> fields.
        Vec2Var sets only the cell values, calcResiduals updates the BCs
    */
    if (option == "Var2Vec")
    {
        PetscScalar* wArray;
        VecGetArray(wVec, &wArray);
        forAll(rho_, cellI)
        {
            const label i0 = nVars_ * cellI;
            wArray[i0] = rho_[cellI] / WRef_[0];
            for (label d = 0; d < 3; d++)
            {
                wArray[i0 + 1 + d] = rhoU_[cellI][d] / WRef_[1 + d];
            }
            wArray[i0 + 4] = rhoE_[cellI] / WRef_[4];
            for (label t = 0; t < nTurb_; t++)
            {
                wArray[i0 + 5 + t] = turbVars_[t][cellI] / WRef_[5 + t];
            }
        }
        VecRestoreArray(wVec, &wArray);
    }
    else if (option == "Vec2Var")
    {
        const PetscScalar* wArray;
        VecGetArrayRead(wVec, &wArray);
        forAll(rho_, cellI)
        {
            const label i0 = nVars_ * cellI;
            rho_[cellI] = wArray[i0] * WRef_[0];
            for (label d = 0; d < 3; d++)
            {
                rhoU_[cellI][d] = wArray[i0 + 1 + d] * WRef_[1 + d];
            }
            rhoE_[cellI] = wArray[i0 + 4] * WRef_[4];
            for (label t = 0; t < nTurb_; t++)
            {
                turbVars_[t][cellI] = wArray[i0 + 5 + t] * WRef_[5 + t];
            }
        }
        VecRestoreArrayRead(wVec, &wArray);
    }
    else
    {
        FatalErrorInFunction
            << "option " << option << " not valid! Use Var2Vec or Vec2Var"
            << abort(FatalError);
    }
}

scalar DANewtonKrylov::cellConsState(const label cellI, const label k) const
{
    /*
    Description:
        Unsteady: the unscaled conservative state k of a cell from the current fields, in the NK variable order:
        rho, rhoU (3), rhoE, rho*turbulence. The turbulence variables are multiplied by rho because the
        turbulence residuals are in the conservative form d(rho*var)/dt + div(rho*phi*var) + ...
    */
    if (k == 0)
    {
        return rho_[cellI];
    }
    else if (k < 4)
    {
        return rhoU_[cellI][k - 1];
    }
    else if (k == 4)
    {
        return rhoE_[cellI];
    }
    return rho_[cellI] * turbVars_[k - 5][cellI];
}

void DANewtonKrylov::getResidualVec(Vec rVec)
{
    /*
    Description:
        Cell-integrated residuals R*V multiplied by the local pseudo time
        step per unit CFL (resScale_ = 1/sum(amaxSf)), scaled by WRef_, so
        that every cell has a similar weight in GMRES and the line searches.
        The turbulence residuals (rho*d(var)/dt + R = 0) are divided by rho
        so that their pseudo-time term is the same as the flow variables'.
        If turbFrozen_ (decoupled ANK flow update), the turbulence entries are
        zero, so the matrix-free products and the line search norms exclude
        the turbulence and the turbulence variables are not updated
    */
    const scalarField& V = mesh_.V();
    PetscScalar* rArray;
    VecGetArray(rVec, &rArray);
    forAll(rho_, cellI)
    {
        const label i0 = nVars_ * cellI;
        const scalar s = resScale_[cellI];
        // R*V from the DAFoam residual fields
        const scalar vP = pResPerVol_ ? V[cellI] : 1.0;
        const scalar vU = UResPerVol_ ? V[cellI] : 1.0;
        const scalar vT = TResPerVol_ ? V[cellI] : 1.0;
        rArray[i0] = pRes_[cellI] * vP * s / WRef_[0];
        for (label d = 0; d < 3; d++)
        {
            rArray[i0 + 1 + d] = URes_[cellI][d] * vU * s / WRef_[1 + d];
        }
        rArray[i0 + 4] = TRes_[cellI] * vT * s / WRef_[4];
        for (label t = 0; t < nTurb_; t++)
        {
            const scalar vt = turbResPerVol_[t] ? V[cellI] : 1.0;
            rArray[i0 + 5 + t] = turbFrozen_ ? 0.0 : turbRes_[t][cellI] * vt / rho_[cellI] * s / WRef_[5 + t];
        }

        // Add the physical time term BDF(V*W)/dt with the same
        // scaling as the residuals. The turbulence rows are divided by rho as above
        if (unsteady_ && nTimeSteps_ > 0)
        {
            // Each old conservative state belongs to its own control volume.
            // V is factored out below, preserving the fixed-grid scaling.
            const scalar c1 = mesh_.moving() ? bdfCoeffs_[1] * mesh_.V0()[cellI] / V[cellI] : bdfCoeffs_[1];
            const scalar c2 = mesh_.moving() ? bdfCoeffs_[2] * mesh_.V00()[cellI] / V[cellI] : bdfCoeffs_[2];
            for (label k = 0; k < nVars_; k++)
            {
                if (k >= 5 && turbFrozen_)
                {
                    continue;
                }
                const scalar dWdt =
                    (bdfCoeffs_[0] * this->cellConsState(cellI, k) + c1 * wOld_[i0 + k]
                     + c2 * wOldOld_[i0 + k])
                    / dtPhys_;
                const scalar rhoDiv = k >= 5 ? rho_[cellI] : 1.0;
                rArray[i0 + k] += V[cellI] * dWdt / rhoDiv * s / WRef_[k];
            }
        }
    }
    VecRestoreArray(rVec, &rArray);
}

void DANewtonKrylov::calcResidualVec(Vec wVec, Vec rVec)
{
    /*
    Description:
        Given the scaled states wVec, compute the scaled residuals rVec. The
        solver variables are left at the wVec state. A non-finite wVec (e.g.,
        from a failed preconditioner) gives a NaN residual and leaves the
        solver variables unchanged, because T and the wall functions start
        from their previous values and would stay NaN
    */
    PetscReal wNorm = 0.0;
    VecNorm(wVec, NORM_2, &wNorm);
    if (!std::isfinite(wNorm))
    {
        VecSet(rVec, std::numeric_limits<PetscReal>::quiet_NaN());
        return;
    }
    this->setStateVec(wVec, "Vec2Var");
    this->calcResiduals();
    this->getResidualVec(rVec);
    nFuncEvals_++;
}

void DANewtonKrylov::updateResScale()
{
    // resScale_ = 1/sum(amaxSf), from the last residual evaluation
    const volScalarField sumAmaxSf(fvc::surfaceSum(amaxSf_));
    resScale_ = 1.0 / max(sumAmaxSf.primitiveField(), VSMALL);
}

void DANewtonKrylov::setdTInv(const bool turbSource)
{
    /*
    Description:
        V/dTau = sum(amaxSf)/(2*CFL): with the residual scaling resScale_ it
        becomes 1/(2*CFL) in every cell.
        Turbulence source term limit (turbSource, ANK only): max(dS/dvar, 0)
        augments the local inverse time scale. Apply the same CFL to the
        transport and source scales, so both pseudo-time terms vanish in
        the large-CFL limit.
    */
    List<scalarField> dSdVar(nTurb_);
    if (turbSource)
    {
        DATurbulenceModel& daTurb = const_cast<DATurbulenceModel&>(daModel_.getDATurbulenceModel());
        forAll(turbNames_, t)
        {
            dSdVar[t].setSize(nCells_, 0.0);
            daTurb.getTurbSourceJacobian(turbNames_[t], dSdVar[t]);
        }
    }

    PetscScalar* dTInvArray;
    VecGetArray(dTInv_, &dTInvArray);
    forAll(resScale_, cellI)
    {
        const scalar val = 1.0 / (2.0 * CFL_);
        for (label k = 0; k < nVars_; k++)
        {
            dTInvArray[nVars_ * cellI + k] = val;
        }
        if (turbSource)
        {
            for (label t = 0; t < nTurb_; t++)
            {
                dTInvArray[nVars_ * cellI + 5 + t] +=
                    max(dSdVar[t][cellI], 0.0) * mesh_.V()[cellI] * resScale_[cellI] / (rho_[cellI] * CFL_);
            }
        }
    }
    VecRestoreArray(dTInv_, &dTInvArray);

    // characteristic time stepping: preconditioned blocks of the flow equations
    if (useCTS_)
    {
        this->setCTSBlocks();
    }
}

void DANewtonKrylov::setCTSBlocks()
{
    /*
    Description:
        Characteristic time stepping with the van Leer-Lee-Roe (VLR)
        preconditioner (Seraj et al. 2023, ADflow's computeTimeStepBlock).
        The pseudo-time term of the flow equations of a cell becomes
        V/dTau*P^-1*dQ, with the blended inverse preconditioner
        P^-1 = b*P_VLR^-1 + (1 - b)*I, b = CFL/CFLLimit, and
        P_VLR^-1 = S*Pbar^-1*S^-1 in conservative variables. The solver variables must be at the base state
    */

    const scalar b = min(CFL_ / ankCFLMax_, 1.0);
    const scalar phi = ankCharTimeStepPhi_;
    const scalar eps = 1e-4;
    const scalar dtInv = 1.0 / (2.0 * CFL_);

    const volScalarField gamma(thermo_.gamma());
    // energy offset e0 = e - Cv*T
    const volScalarField e0(e_ - thermo_.Cv() * thermo_.T());
    // speed of sound (without the acoustic scaling)
    const volScalarField c(sqrt(gamma / psi_));

    forAll(rho_, cellI)
    {
        const scalar rho = rho_[cellI];
        const vector& U = U_[cellI];
        const scalar ci = c[cellI];
        const scalar c2 = sqr(ci);
        const scalar gm1 = gamma[cellI] - 1.0;
        const scalar h0 = e0[cellI] + 0.5 * magSqr(U);

        // truncated Mach number, beta and tau
        const scalar magU = mag(U);
        const scalar M2 = max(sqr(magU / ci), phi * sqr(ankMachInf_));
        const scalar M = Foam::sqrt(M2);
        scalar beta, tau;
        if (M2 < 1.0)
        {
            beta = Foam::sqrt(1.0 - M2);
            tau = max(beta, eps);
        }
        else
        {
            beta = Foam::sqrt(M2 - 1.0);
            tau = Foam::sqrt(1.0 - 1.0 / M2) + eps;
        }
        // flow direction, zero if U = 0
        const vector e = U / max(magU, VSMALL);

        // blended VLR matrix in symmetrizing variables
        JacBlock Pbar;
        daResidual_.zeroBlock(Pbar);
        Pbar[0][0] = b * (sqr(beta) + tau) / (M2 * tau) + (1.0 - b);
        for (label i = 0; i < 3; i++)
        {
            Pbar[0][1 + i] = b * e[i] / M;
            Pbar[1 + i][0] = b * e[i] / M;
            for (label j = 0; j < 3; j++)
            {
                const scalar eij = e[i] * e[j];
                Pbar[1 + i][1 + j] = eij + (b / tau + 1.0 - b) * ((i == j ? 1.0 : 0.0) - eij);
            }
        }
        Pbar[4][4] = 1.0;

        // S = dQ/dQs
        JacBlock S;
        daResidual_.zeroBlock(S);
        S[0][0] = rho / ci;
        S[0][4] = -1.0 / c2;
        for (label i = 0; i < 3; i++)
        {
            S[1 + i][0] = rho * U[i] / ci;
            S[1 + i][1 + i] = rho;
            S[1 + i][4] = -U[i] / c2;
            S[4][1 + i] = rho * U[i];
        }
        S[4][0] = h0 * rho / ci + rho * ci / gm1;
        S[4][4] = -h0 / c2;

        // S^-1 = dQs/dQ
        JacBlock Si;
        daResidual_.zeroBlock(Si);
        const scalar dpdRho = gm1 * (0.5 * magSqr(U) - e0[cellI]);
        Si[0][0] = dpdRho / (rho * ci);
        Si[0][4] = gm1 / (rho * ci);
        Si[4][0] = dpdRho - c2;
        Si[4][4] = gm1;
        for (label i = 0; i < 3; i++)
        {
            Si[0][1 + i] = -gm1 * U[i] / (rho * ci);
            Si[1 + i][0] = -U[i] / rho;
            Si[1 + i][1 + i] = 1.0 / rho;
            Si[4][1 + i] = -gm1 * U[i];
        }

        // P^-1 = S*Pbar*S^-1, then the scaled pseudo-time block
        JacBlock SP;
        for (label k = 0; k < 5; k++)
        {
            for (label l = 0; l < 5; l++)
            {
                SP[k][l] = 0.0;
                for (label m = 0; m < 5; m++)
                {
                    SP[k][l] += S[k][m] * Pbar[m][l];
                }
            }
        }
        scalar* blk = &ctsBlocks_[25 * cellI];
        for (label k = 0; k < 5; k++)
        {
            for (label l = 0; l < 5; l++)
            {
                scalar Pkl = 0.0;
                for (label m = 0; m < 5; m++)
                {
                    Pkl += SP[k][m] * Si[m][l];
                }
                blk[5 * k + l] = dtInv * Pkl * WRef_[l] / WRef_[k];
            }
        }
    }
}

PetscErrorCode DANewtonKrylov::mixingPlaneMatMult(Mat mat, Vec x, Vec y)
{
    /*
    Description:
        Apply the Richardson operator between global ASM sweeps. Multiply
        by the sparse matrix first, then sum perturbations across MPI ranks
        in each band and add the opposite row's flux response. Both maps
        remain frozen until the next preconditioner assembly.

    Input:
        mat: PETSc shell matrix whose context points to DANewtonKrylov.
        x: scaled state perturbations.

    Output:
        y: combined sparse and mixing-plane Jacobian-vector product.
        Return zero on success or a PETSc error code.
    */
    DANewtonKrylov* nk = nullptr;
    PetscCall(MatShellGetContext(mat, &nk));
    PetscCall(MatMult(nk->dRdWPC_, x, y));
    scalarField band(5 * nk->mixingBands_, Zero);
    const PetscScalar* input;
    PetscCall(VecGetArrayRead(x, &input));
    for (const auto& patch : nk->mixingFaces_)
    {
        for (const auto& face : patch)
        {
            for (label k = 0; k < 5; k++)
            {
                for (label l = 0; l < 5; l++)
                {
                    band[5 * face.band + k] += face.gather[k][l] * input[nk->nVars_ * face.cell + l];
                }
            }
        }
    }
    PetscCall(VecRestoreArrayRead(x, &input));
    PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, band.begin(), band.size(), MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD));
    PetscScalar* output;
    PetscCall(VecGetArray(y, &output));
    for (const auto& patch : nk->mixingFaces_)
    {
        for (const auto& face : patch)
        {
            for (label k = 0; k < 5; k++)
            {
                for (label l = 0; l < 5; l++)
                {
                    output[nk->nVars_ * face.cell + k] += face.scatter[k][l] * band[5 * face.band + l];
                }
            }
        }
    }
    PetscCall(VecRestoreArray(y, &output));
    return 0;
}

void DANewtonKrylov::calcApproxJacobianWithMixingPlane(
    const DAResidualRhoJSTFoam::AddJacBlockFunc& addBlock)
{
    /*
    Description:
        Assemble the steady primal flow preconditioner for multiple global
        sweeps. Pair each velocity inlet with its neighbour pressure outlet
        and reuse the boundary derivatives from calcApproxJacobian.

    Input:
        addBlock: callback for inserting signed flow Jacobian blocks.

    Output:
        The callback fills the sparse matrix. mixingBands_ counts the shared
        bands and mixingFaces_ stores the maps used by mixingPlaneMatMult.
    */
    const volScalarField& T = thermo_.T();
    // The local sparse matrix contains only the owner derivative of a
    // non-coupled patch. Add the cross-row Euler terms in factored form
    // to the Richardson operator, leaving the ASM subdomain graphs sparse.
    const auto& patches = mesh_.boundary();
    List<label> offset(patches.size(), -1);
    mixingFaces_.setSize(patches.size());
    forAll(patches, i)
    {
        const auto* plane = dynamic_cast<const turboMixingPlaneFvPatchField<vector>*>(&U_.boundaryField()[i]);
        if (!plane)
        {
            continue;
        }
        const label j = patches.findPatchID(plane->neighbourPatch());
        const auto* pressure = dynamic_cast<const turboMixingPlaneFvPatchField<scalar>*>(&p_.boundaryField()[j]);
        if (!pressure || pressure->neighbourPatch() != patches[i].name()
            || pressure->nBands() != plane->nBands() || T.boundaryField()[i].type() != "turboMixingPlane")
        {
            continue;
        }
        offset[i] = offset[j] = mixingBands_;
        mixingBands_ += plane->nBands();
        mixingFaces_[i].reserve(patches[i].size());
        mixingFaces_[j].reserve(patches[j].size());
    }

    // Sum the actual overlapping face areas on the upstream and downstream sides.
    scalarField sums(2 * mixingBands_, Zero);
    forAll(offset, i)
    {
        if (offset[i] < 0 || U_.boundaryField()[i].type() != "turboMixingPlane")
        {
            continue;
        }
        const auto& plane = refCast<const turboMixingPlaneFvPatchField<vector>>(U_.boundaryField()[i]);
        const label j = patches.findPatchID(plane.neighbourPatch());
        forAll(plane.localWeights(), face)
        {
            for (const auto& w : plane.localWeights()[face])
            {
                sums[2 * (offset[i] + w.band) + 1] += w.fraction * patches[i].magSf()[face];
            }
        }
        forAll(plane.neighbourWeights(), face)
        {
            for (const auto& w : plane.neighbourWeights()[face])
            {
                sums[2 * (offset[i] + w.band)] += w.fraction * patches[j].magSf()[face];
            }
        }
    }
    if (mixingBands_)
    {
        MPI_Allreduce(MPI_IN_PLACE, sums.begin(), sums.size(), MPI_DOUBLE, MPI_SUM, PETSC_COMM_WORLD);
    }

    // Gather owner-cell perturbations into bands with dPrimdW and scatter
    // band perturbations into boundary fluxes with dFdPrim on the opposite row.
    auto addMixingPlaneJacobian = [&](
                                      label patchI, label faceI, const JacBlock& dFdPrim, const JacBlock& dPrimdW) {
        if (offset[patchI] < 0)
        {
            return;
        }
        const bool downstream = U_.boundaryField()[patchI].type() == "turboMixingPlane";
        const label inlet = downstream ? patchI : patches.findPatchID(refCast<const turboMixingPlaneFvPatchField<scalar>>(p_.boundaryField()[patchI]).neighbourPatch());
        const auto& plane = refCast<const turboMixingPlaneFvPatchField<vector>>(U_.boundaryField()[inlet]);
        const auto& weights = downstream ? plane.localWeights() : plane.neighbourWeights();
        for (const auto& w : weights[faceI])
        {
            MixingFace map;
            const label cell = map.cell = patches[patchI].faceCells()[faceI];
            const label b = map.band = offset[patchI] + w.band;
            const scalar area = w.fraction * patches[patchI].magSf()[faceI];
            const vector& centre = patches[patchI].Cf()[faceI];
            const scalar a = sums[2 * b], d = sums[2 * b + 1];
            const scalar temp = T[cell];
            const scalar axial = plane.cylindrical(U_[cell], centre, false).z();
            daResidual_.zeroBlock(map.gather);
            daResidual_.zeroBlock(map.scatter);
            for (label k = 0; k < 5; k++)
            {
                const scalar scale = w.fraction * resScale_[cell] / WRef_[k];
                if (downstream)
                {
                    map.gather[0][k] = area / d * dPrimdW[0][k] * WRef_[k];
                    const vector df = plane.cylindrical(vector(dFdPrim[k][1], dFdPrim[k][2], dFdPrim[k][3]), centre, false);
                    for (label l = 0; l < 3; l++)
                    {
                        map.scatter[k][1 + l] = scale * df[l];
                    }
                    // Uax = T * projected(Uax/T) on the local face.
                    const scalar tb = T.boundaryField()[patchI][faceI];
                    const scalar ub = plane.cylindrical(plane[faceI], centre, false).z();
                    map.scatter[k][3] *= tb;
                    map.scatter[k][4] = scale * (dFdPrim[k][4] + df.z() * ub / tb);
                }
                else
                {
                    const vector du = plane.cylindrical(vector(dPrimdW[1][k], dPrimdW[2][k], dPrimdW[3][k]), centre, false);
                    const scalar dt = dPrimdW[4][k];
                    const scalar weight = area / a * WRef_[k];
                    map.gather[1][k] = weight * du.x();
                    map.gather[2][k] = weight * du.y();
                    // The fourth band variable is Uax/T.
                    map.gather[3][k] = area * WRef_[k] * plane.pitchRatio() / d
                        * (du.z() - axial * dt / temp) / temp;
                    map.gather[4][k] = weight * dt;
                    map.scatter[k][0] = scale * dFdPrim[k][0];
                }
            }
            mixingFaces_[patchI].append(map);
        }
    };
    daResidual_.calcApproxJacobian(addBlock, 0.0, addMixingPlaneJacobian);
}

void DANewtonKrylov::calcPCMat(const bool adjointMode, Mat adjPCMat)
{
    /*
    Description:
        Assemble the approximate Jacobian of the residuals:
        - flow: the blocks of DAResidualRhoJSTFoam::calcApproxJacobian
        - turbulence: the fvMatrix coefficients of the turbulence model
        The solver variables must be at the base state.

    Input:
        adjointMode = false: NK preconditioner in dRdWPC_, in the scaled
        conservative variables (resScale_, WRef_), plus the pseudo-time term

        adjointMode = true: the transposed approximate Jacobian [dR/dW]^T for
        the adjoint in adjPCMat, with the DAFoam adjoint states (p, U, T,
        turbulence, normalized by normalizeStates) and residuals (per unit
        volume if listed in normalizeResiduals), and without the pseudo-time
        term. Each block dF/dW_cons is multiplied by dW_cons/dW_prim of its
        column cell
    */

    if (!adjointMode)
    {
        MatZeroEntries(dRdWPC_);
    }

    // energy offset e0 = e - Cv*T of OpenFOAM's thermo, for the physicality check
    e0_ = (e_ - thermo_.Cv() * thermo_.T())().primitiveField();

    const scalarField& V = mesh_.V();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();

    // adjoint mode: the state normalization (normalizeStates) of the
    // adjoint variables p, U, T, turbulence (NK variable order)
    scalarList sState(nVars_, 1.0);
    if (adjointMode)
    {
        const dictionary& normStateDict = daOption_.getAllOptions().subDict("normalizeStates");
        sState[0] = normStateDict.lookupOrDefault<scalar>("p", 1.0);
        sState[1] = normStateDict.lookupOrDefault<scalar>("U", 1.0);
        sState[2] = sState[1];
        sState[3] = sState[1];
        sState[4] = normStateDict.lookupOrDefault<scalar>("T", 1.0);
        forAll(turbNames_, t)
        {
            sState[5 + t] = normStateDict.lookupOrDefault<scalar>(turbNames_[t], 1.0);
        }
    }
    // adjoint mode: residual row scaling. The blocks are derivatives of R*V,
    // the DAFoam residual is R (divide by V) if listed in normalizeResiduals
    auto rowFac = [&](label rowLocal, label k) {
        label perVol = 0;
        if (k == 0)
        {
            perVol = pResPerVol_;
        }
        else if (k < 4)
        {
            perVol = UResPerVol_;
        }
        else if (k == 4)
        {
            perVol = TResPerVol_;
        }
        else
        {
            perVol = turbResPerVol_[k - 5];
        }
        return perVol ? 1.0 / V[rowLocal] : 1.0;
    };

    // add sign*blk (the derivative of the face flux of the row cell wrt the
    // conservative variables of the column cell) to the matrix.
    // rowLocal: local row cell, colLocal: local column cell, or -1 for the
    // neighbour cell across face faceI of the coupled patch patchI, colS:
    // the state of the column cell (see DAResidualRhoJSTFoam::calcApproxJacobian)
    auto addBlock = [&](
                        label rowLocal,
                        label colLocal,
                        label patchI,
                        label faceI,
                        const CellState& colS,
                        const JacBlock& blk,
                        scalar sign) {
        // global cell indices (NK) and the nVars_ global adjoint indices of the column cell
        const label rowCell = globalCells_.toGlobal(rowLocal);
        const label colCell = colLocal >= 0 ? globalCells_.toGlobal(colLocal) : nbrGlobalCells_[patchI][faceI];
        const label* colAdj = colLocal >= 0 ? &adjIdx_[nVars_ * colLocal] : &nbrAdjIdx_[patchI][nVars_ * faceI];
        if (!adjointMode)
        {
            // scaled block blk[k][l]*WRef[l]/WRef[k]*resScale_ (turbulence
            // rows and columns are zero here)
            const scalar rV = resScale_[rowLocal];
            List<PetscScalar> vals(nVars_ * nVars_, 0.0);
            for (label k = 0; k < 5; k++)
            {
                for (label l = 0; l < 5; l++)
                {
                    vals[k * nVars_ + l] = sign * rV * blk[k][l] * WRef_[l] / WRef_[k];
                }
            }
            PetscInt row = rowCell;
            PetscInt col = colCell;
            MatSetValuesBlocked(dRdWPC_, 1, &row, 1, &col, vals.begin(), ADD_VALUES);
        }
        else
        {
            // M = dW_cons/dW_prim of the column cell, W_prim = (p, U, T), with
            // rho = p/(R*T), rhoU = rho*U, rhoE = rho*(Cv*T + e0 + 0.5*|U|^2)
            JacBlock M;
            daResidual_.zeroBlock(M);
            M[0][0] = colS.rho / colS.p;
            M[0][4] = -colS.rho / colS.T;
            for (label i = 0; i < 3; i++)
            {
                M[1 + i][0] = colS.m[i] / colS.p;
                M[1 + i][1 + i] = colS.rho;
                M[1 + i][4] = -colS.m[i] / colS.T;
                M[4][1 + i] = colS.m[i];
            }
            M[4][0] = colS.E / colS.p;
            M[4][4] = -colS.E / colS.T + colS.rho * colS.Cv;

            for (label k = 0; k < 5; k++)
            {
                const PetscInt resIdx = adjIdx_[nVars_ * rowLocal + k];
                const scalar fk = sign * rowFac(rowLocal, k);
                for (label l = 0; l < 5; l++)
                {
                    scalar val = 0.0;
                    for (label m = 0; m < 5; m++)
                    {
                        val += blk[k][m] * M[m][l];
                    }
                    // transposed: row = state (column cell), col = residual (row cell)
                    PetscScalar v = val * fk * sState[l];
                    PetscInt stateIdx = colAdj[l];
                    MatSetValues(adjPCMat, 1, &stateIdx, 1, &resIdx, &v, ADD_VALUES);
                }
            }
        }
    };

    // flow equations: the approximate Jacobian of the JST residual
    // The primal PC adds its own time diagonal below. For the adjoint,
    // transform the mass block to primitive variables with the spatial blocks.
    const scalar mass = adjointMode && unsteady_ ? bdfCoeffs_[0] / dtPhys_ : 0.0;
    // Only the steady primal Richardson iteration uses cross-row coupling.
    // Check patch types even on ranks with no local mixing-plane faces.
    mixingFaces_.clear();
    mixingBands_ = 0;
    bool hasMixingPlane = false;
    if (!adjointMode && !unsteady_ && kspOpts_.globalPCIters > 1)
    {
        forAll(U_.boundaryField(), patchI)
        {
            if (U_.boundaryField()[patchI].type() == "turboMixingPlane")
            {
                hasMixingPlane = true;
                break;
            }
        }
    }
    if (hasMixingPlane)
    {
        calcApproxJacobianWithMixingPlane(addBlock);
    }
    else
    {
        daResidual_.calcApproxJacobian(addBlock, mass);
    }

    // --- turbulence: approximate Jacobian of the turbulence residuals from
    // the coefficients of their fvMatrix (DATurbulenceModel::
    // getFvMatrixFields, the diagonal includes the boundary contributions).
    // The flow/turbulence couplings are only in the matrix-free Jacobian.
    // The processor-boundary coefficients are from getFvMatrixCoupledCoeffs
    DATurbulenceModel& daTurb = const_cast<DATurbulenceModel&>(daModel_.getDATurbulenceModel());
    forAll(turbNames_, t)
    {
        const label vI = 5 + t;
        scalarField D(nCells_, 0.0);
        scalarField upper(owner.size(), 0.0);
        scalarField lower(owner.size(), 0.0);
        // Each extraction assembles its own matrix and can leave patches marked updated.
        if (!adjointMode)
        {
            this->resetBoundaryCoeffs();
        }
        daTurb.getFvMatrixFields(turbNames_[t], D, upper, lower);

        // add val = d(R*V)_row/d(var)_col to the matrix
        auto addTurb = [&](label rowLocal, label colLocal, scalar val) {
            if (!adjointMode)
            {
                // the NK residual is divided by rho and scaled by resScale_,
                // the state scaling WRef cancels
                PetscInt row = nVars_ * globalCells_.toGlobal(rowLocal) + vI;
                PetscInt col = nVars_ * globalCells_.toGlobal(colLocal) + vI;
                PetscScalar v = val * resScale_[rowLocal] / rho_[rowLocal];
                MatSetValues(dRdWPC_, 1, &row, 1, &col, &v, ADD_VALUES);
            }
            else
            {
                // transposed: row = state (column cell), col = residual (row cell)
                PetscInt stateIdx = adjIdx_[nVars_ * colLocal + vI];
                PetscInt resIdx = adjIdx_[nVars_ * rowLocal + vI];
                PetscScalar v = val * rowFac(rowLocal, vI) * sState[vI];
                MatSetValues(adjPCMat, 1, &stateIdx, 1, &resIdx, &v, ADD_VALUES);
            }
        };

        forAll(D, cellI)
        {
            addTurb(cellI, cellI, D[cellI] + mass * V[cellI] * rho_[cellI]);
        }
        // upper: (owner row, neighbour column), lower: (neighbour row, owner column)
        forAll(owner, faceI)
        {
            addTurb(owner[faceI], neighbour[faceI], upper[faceI]);
            addTurb(neighbour[faceI], owner[faceI], lower[faceI]);
        }

        // coupled (processor) faces: the neighbour cell coefficient is -boundaryCoeffs
        List<scalarField> coupledCoeffs;
        if (!adjointMode)
        {
            this->resetBoundaryCoeffs();
        }
        daTurb.getFvMatrixCoupledCoeffs(turbNames_[t], coupledCoeffs);
        forAll(mesh_.boundary(), patchI)
        {
            if (mesh_.boundary()[patchI].coupled())
            {
                const labelUList& faceCells = mesh_.boundary()[patchI].faceCells();
                const scalarField& bc = coupledCoeffs[patchI];
                forAll(bc, faceI)
                {
                    const label P = faceCells[faceI];
                    if (!adjointMode)
                    {
                        PetscInt row = nVars_ * globalCells_.toGlobal(P) + vI;
                        PetscInt col = nVars_ * nbrGlobalCells_[patchI][faceI] + vI;
                        PetscScalar v = -bc[faceI] * resScale_[P] / rho_[P];
                        MatSetValues(dRdWPC_, 1, &row, 1, &col, &v, ADD_VALUES);
                    }
                    else
                    {
                        PetscInt stateIdx = nbrAdjIdx_[patchI][nVars_ * faceI + vI];
                        PetscInt resIdx = adjIdx_[nVars_ * P + vI];
                        PetscScalar v = -bc[faceI] * rowFac(P, vI) * sState[vI];
                        MatSetValues(adjPCMat, 1, &stateIdx, 1, &resIdx, &v, ADD_VALUES);
                    }
                }
            }
        }
    }

    if (adjointMode)
    {
        MatAssemblyBegin(adjPCMat, MAT_FINAL_ASSEMBLY);
        MatAssemblyEnd(adjPCMat, MAT_FINAL_ASSEMBLY);
        return;
    }

    // characteristic time stepping: the preconditioned pseudo-time blocks
    // of the flow equations, and the diagonal term of the turbulence
    if (useCTS_)
    {
        const PetscScalar* dTInvArray;
        VecGetArrayRead(dTInv_, &dTInvArray);
        forAll(rho_, cellI)
        {
            List<PetscScalar> vals(nVars_ * nVars_, 0.0);
            for (label k = 0; k < 5; k++)
            {
                for (label l = 0; l < 5; l++)
                {
                    vals[k * nVars_ + l] = ctsBlocks_[25 * cellI + 5 * k + l];
                }
            }
            for (label t = 0; t < nTurb_; t++)
            {
                vals[(5 + t) * nVars_ + 5 + t] = dTInvArray[nVars_ * cellI + 5 + t];
            }
            PetscInt row = globalCells_.toGlobal(cellI);
            MatSetValuesBlocked(dRdWPC_, 1, &row, 1, &row, vals.begin(), ADD_VALUES);
        }
        VecRestoreArrayRead(dTInv_, &dTInvArray);
    }

    MatAssemblyBegin(dRdWPC_, MAT_FINAL_ASSEMBLY);
    MatAssemblyEnd(dRdWPC_, MAT_FINAL_ASSEMBLY);

    // pseudo-time term 1/dTau on the diagonal
    if (!useCTS_)
    {
        MatDiagonalSet(dRdWPC_, dTInv_, ADD_VALUES);
    }

    // unsteady: the diagonal of the physical time term, d(scaled residual)/d(scaled state) = c0*V*resScale_/dt
    // for all variables (the WRef_ scaling and the 1/rho of the turbulence rows cancel)
    if (unsteady_ && nTimeSteps_ > 0)
    {
        Vec dtPhysDiag;
        VecDuplicate(dTInv_, &dtPhysDiag);
        PetscScalar* diagArray;
        VecGetArray(dtPhysDiag, &diagArray);
        forAll(rho_, cellI)
        {
            const scalar val = bdfCoeffs_[0] * V[cellI] * resScale_[cellI] / dtPhys_;
            for (label k = 0; k < nVars_; k++)
            {
                diagArray[nVars_ * cellI + k] = val;
            }
        }
        VecRestoreArray(dtPhysDiag, &diagArray);
        MatDiagonalSet(dRdWPC_, dtPhysDiag, ADD_VALUES);
        VecDestroy(&dtPhysDiag);
    }
}

void DANewtonKrylov::createKSP(const KSPOptions& opt)
{
    /*
    Description:
        GMRES with the ASM + ILU preconditioner, same setup as DAFoam's
        DALinearEqn::createMLRKSP
    */

    KSPDestroy(&ksp_);

    KSPCreate(PETSC_COMM_WORLD, &ksp_);
    KSPSetOperators(ksp_, dRdW_, dRdWPC_);
    KSPSetFromOptions(ksp_);

    KSPSetType(ksp_, KSPGMRES);
    KSPGMRESSetRestart(ksp_, opt.GMRESRestart);
    KSPGMRESSetCGSRefinementType(ksp_, KSP_GMRES_CGS_REFINE_IFNEEDED);
    KSPSetPCSide(ksp_, PC_RIGHT);

    PC globalPC;
    if (opt.globalPCIters > 1)
    {
        PC masterPC;
        KSP masterPCKSP;
        KSPGetPC(ksp_, &masterPC);
        PCSetType(masterPC, PCKSP);
        PCKSPGetKSP(masterPC, &masterPCKSP);
        KSPSetType(masterPCKSP, KSPRICHARDSON);
        KSPSetNormType(masterPCKSP, KSP_NORM_NONE);
        KSPSetTolerances(masterPCKSP, PETSC_DEFAULT, PETSC_DEFAULT, PETSC_DEFAULT, opt.globalPCIters);
        KSPGetPC(masterPCKSP, &globalPC);
    }
    else
    {
        KSPGetPC(ksp_, &globalPC);
    }

    PCSetType(globalPC, PCASM);
    PCASMSetOverlap(globalPC, opt.ASMOverlap);

    // setup the main ksp before extracting the subdomains
    KSPSetUp(ksp_);

    PetscInt nLocal, first;
    KSP* subKSP;
    PCASMGetSubKSP(globalPC, &nLocal, &first, &subKSP);

    MatOrderingType ordering = MATORDERINGRCM;
    if (opt.matOrdering == "natural")
    {
        ordering = MATORDERINGNATURAL;
    }
    else if (opt.matOrdering == "nd")
    {
        ordering = MATORDERINGND;
    }
    else if (opt.matOrdering == "1wd")
    {
        ordering = MATORDERING1WD;
    }
    else if (opt.matOrdering == "qmd")
    {
        ordering = MATORDERINGQMD;
    }

    for (PetscInt i = 0; i < nLocal; i++)
    {
        if (opt.localPCIters > 1)
        {
            KSPSetType(subKSP[i], KSPRICHARDSON);
            KSPSetTolerances(subKSP[i], PETSC_DEFAULT, PETSC_DEFAULT, PETSC_DEFAULT, opt.localPCIters);
            KSPSetNormType(subKSP[i], KSP_NORM_NONE);
        }
        else
        {
            KSPSetType(subKSP[i], KSPPREONLY);
        }

        PC subPC;
        KSPGetPC(subKSP[i], &subPC);
        PCSetType(subPC, PCILU);
        PCFactorSetPivotInBlocks(subPC, PETSC_TRUE);
        PCFactorSetShiftType(subPC, MAT_SHIFT_NONZERO);
        PCFactorSetShiftAmount(subPC, PETSC_DECIDE);
        PCFactorSetMatOrderingType(subPC, ordering);
        PCFactorSetLevels(subPC, opt.PCFillLevel);
    }

    if (mixingBands_ && opt.globalPCIters > 1)
    {
        // Replace only the inner Richardson operator after PCKSP setup.
        // ASM keeps the original sparse matrix for overlap and ILU.
        PC master;
        KSP inner;
        KSPGetPC(ksp_, &master);
        PCKSPGetKSP(master, &inner);
        PetscInt n;
        VecGetLocalSize(wVec0_, &n);
        Mat op;
        MatCreateShell(PETSC_COMM_WORLD, n, n, PETSC_DETERMINE, PETSC_DETERMINE, this, &op);
        MatShellSetOperation(op, MATOP_MULT, (void (*)())mixingPlaneMatMult);
        KSPSetOperators(inner, op, dRdWPC_);
        MatDestroy(&op);
    }

    KSPSetNormType(ksp_, KSP_NORM_UNPRECONDITIONED);
    KSPSetTolerances(ksp_, opt.GMRESRelTol, 1e-30, PETSC_DEFAULT, opt.GMRESMaxIters);
}

void DANewtonKrylov::readStateBounds()
{
    const dictionary& bounds = daOption_.getAllOptions().subDict("rhoJST").subDict("stateBounds");
    if (bounds.size() != 3)
    {
        FatalIOErrorInFunction(bounds) << "Expected rho, U and T ranges" << exit(FatalIOError);
    }
    const auto range = [&](const word& name) {
        const auto limits = bounds.get<FixedList<scalar, 2>>(name);
        if (!std::isfinite(limits[0]) || !std::isfinite(limits[1]) || limits[0] >= limits[1]
            || (name != "U" && limits[0] <= 0))
        {
            FatalIOErrorInFunction(bounds) << "Invalid range for " << name << ": " << limits << exit(FatalIOError);
        }
        return limits;
    };
    rhoBounds_ = range("rho");
    velocityBounds_ = range("U");
    const auto temperatures = range("T");
    // Convert both temperature limits using the case's thermodynamic energy reference.
    forAll(temperatures, i)
    {
        const auto T = volScalarField::New("boundTemperature", mesh_, dimensionedScalar(dimTemperature, temperatures[i]));
        internalEnergyBounds_[i] = thermo_.he(p_, T())().primitiveField();
    }
}

bool DANewtonKrylov::boundFlowState(Vec wVec)
{
    // Clip the nonlinear candidate in place so its residual and accepted state agree.
    PetscScalar* w;
    VecGetArray(wVec, &w);
    label clipped = 0;
    for (label c = 0; c < nCells_; ++c)
    {
        PetscScalar* cell = w + nVars_ * c;
        const scalar oldRho = cell[0] * WRef_[0];
        const scalar rho = min(max(oldRho, rhoBounds_[0]), rhoBounds_[1]);
        bool changed = rho != oldRho;
        if (changed)
        {
            cell[0] = rho / WRef_[0];
        }

        // Bounding momentum to rho*[Umin,Umax] bounds velocity without dividing by the trial density.
        vector momentum;
        for (label d = 0; d < 3; ++d)
        {
            const scalar oldMomentum = cell[1 + d] * WRef_[1 + d];
            momentum[d] = min(max(oldMomentum, rho * velocityBounds_[0]), rho * velocityBounds_[1]);
            if (momentum[d] != oldMomentum)
            {
                cell[1 + d] = momentum[d] / WRef_[1 + d];
                changed = true;
            }
        }
        const scalar kinetic = 0.5 * magSqr(momentum) / rho;
        const scalar oldEnergy = cell[4] * WRef_[4];
        const scalar energy = min(max(oldEnergy, rho * internalEnergyBounds_[0][c] + kinetic), rho * internalEnergyBounds_[1][c] + kinetic);
        if (energy != oldEnergy)
        {
            cell[4] = energy / WRef_[4];
            changed = true;
        }
        clipped += changed;
    }
    VecRestoreArray(wVec, &w);
    reduce(clipped, sumOp<label>());
    if (clipped)
    {
        Info << "rhoJST bounded the flow state in " << clipped << " cells (rho, U or T)" << endl;
    }
    return clipped > 0;
}

scalar DANewtonKrylov::physicalityCheck()
{
    /*
    Description:
        Yildirim et al. 2019 Algorithm 1 (ADflow physicalityCheckANK): the
        largest step omega <= 1 such that |omega*dQ| <= theta_phys*|Q| for
        the density and the total energy E_tot = rhoE - rho*e0 in every cell.
        Turbulence variables except omega: only the updates that decrease
        them limit the step (by physicalLSTolTurb); if a cell would limit the
        step below stepMin, its update is clipped instead. Omega updates are
        only clipped locally (by physicalLSTolTurb)
    */
    const PetscScalar* wArray;
    PetscScalar* dArray;
    VecGetArrayRead(wVec0_, &wArray);
    VecGetArray(dWVec_, &dArray);

    scalar omega = 1.0;
    for (label cellI = 0; cellI < nCells_; cellI++)
    {
        const label i0 = nVars_ * cellI;

        // density
        const scalar rho = wArray[i0] * WRef_[0];
        const scalar dRho = dArray[i0] * WRef_[0];
        omega = min(omega, ankPhysicalLSTol_ * mag(rho) / (mag(dRho) + VSMALL));

        // total energy
        const scalar Etot = wArray[i0 + 4] * WRef_[4] - rho * e0_[cellI];
        const scalar dEtot = dArray[i0 + 4] * WRef_[4] - dRho * e0_[cellI];
        omega = min(omega, ankPhysicalLSTol_ * mag(Etot) / (mag(dEtot) + VSMALL));

        // turbulence variables: only the updates that decrease them limit the step; if a cell would limit
        // the step below stepMin, its update is clipped instead. Omega does not limit the step (same as
        // ADflow, which checks only the first turbulence variable): it may need large relative decreases,
        // e.g., from the freestream value to the wake values. Its update is only clipped locally so that it
        // does not decrease by more than physicalLSTolTurb, which keeps omega positive
        for (label t = 0; t < nTurb_; t++)
        {
            const scalar wt = wArray[i0 + 5 + t];
            scalar& d = dArray[i0 + 5 + t];
            if (turbNames_[t] == "omega")
            {
                d = min(d, wt * ankPhysicalLSTolTurb_);
                continue;
            }
            scalar ratio = wt / (d + VSMALL) * ankPhysicalLSTolTurb_;
            if (ratio < ankStepMin_)
            {
                if (ratio > 0)
                {
                    d = wt * ankPhysicalLSTolTurb_;
                }
                ratio = 1.0;
            }
            omega = min(omega, ratio);
        }
    }

    VecRestoreArrayRead(wVec0_, &wArray);
    VecRestoreArray(dWVec_, &dArray);

    if (!std::isfinite(omega))
    {
        omega = 0.0;
    }

    return returnReduce(omega, minOp<scalar>());
}

void DANewtonKrylov::solveTurbStep()
{
    /*
    Description:
        Decoupled ANK turbulence update (Yildirim et al. 2019 Algorithm 3,
        nonlinear block Gauss-Seidel): after the flow update, solve the
        turbulence model equations once with the flow variables frozen, using
        the turbulence model's own implicit solve (DATurbulenceModel::correct,
        the same update as DARhoSimpleFoam): the fvMatrix of each turbulence
        variable, under-relaxed and solved with the solver and relaxation
        factor of fvSolution, then bounded. It drives the same residuals as
        ANK, NK, and the adjoint to zero. The solver variables must be at the
        state wVec1_ (calcResidualVec(wVec1_, rVec1_) was called)

    Output:
        wVec1_, rVec1_: the state and steady residuals after the update
    */

    DATurbulenceModel& daTurb = const_cast<DATurbulenceModel&>(daModel_.getDATurbulenceModel());
    daTurb.correct(0);

    // copy the updated turbulence variables to the state vector, and compute
    // the steady residuals at the new state
    this->setStateVec(wVec1_, "Var2Vec");
    this->calcResidualVec(wVec1_, rVec1_);
}

scalar DANewtonKrylov::lineSearch()
{
    /*
    Description:
        NK backtracking line search: wVec1 = wVec0 - alpha*dWVec, accept
        alpha if the unsteady residual is smaller than R(w0). Steps that give
        out-of-range flow states are bounded before computing R. On return,
        wVec1_, rVec1_ (steady residuals), and the solver variables are at
        the accepted state (wVec0_ if no step is accepted)
    */

    const scalar gamma = 0.999; // sufficient decrease coefficient
    const scalar sigma = 0.5; // step reduce factor
    scalar alpha = 1.0;

    scalar rNorm0 = 0.0;
    VecNorm(rVec0_, NORM_2, &rNorm0);

    bool accepted = false;
    for (label i = 0; i < 10; i++)
    {
        VecWAXPY(wVec1_, -alpha, dWVec_, wVec0_);

        this->boundFlowState(wVec1_);
        FormFunction(this, wVec1_, rVec1_);
        scalar rNorm1 = 0.0;
        VecNorm(rVec1_, NORM_2, &rNorm1);

        if (std::isfinite(rNorm1) && rNorm1 <= gamma * rNorm0)
        {
            accepted = true;
            break;
        }
        alpha *= sigma;
    }

    if (!accepted)
    {
        // no step accepted, stay at w0
        VecCopy(wVec0_, wVec1_);
        alpha = 0.0;
    }

    // steady residuals at the accepted state (also sets the variables)
    this->calcResidualVec(wVec1_, rVec1_);

    return alpha;
}

scalar DANewtonKrylov::updateCFL(
    const scalar CFL0,
    const scalar resNorm,
    const scalar resNormOld,
    const scalar stepSize)
{
    /*
    Description:
        NK CFL update: large step, increase the CFL by 10^(relative residual
        drop); medium step, keep it; small step, halve it
    */
    const scalar stepRamp = 0.4;
    const scalar stepMin = 0.01;

    if (stepSize > stepRamp)
    {
        const scalar gamma = max((resNormOld - resNorm) / resNormOld, 0.0);
        return min(CFL0 * Foam::pow(10.0, gamma), nkCFLMax_);
    }
    else if (stepSize > stepMin)
    {
        return CFL0;
    }
    else
    {
        return max(0.5 * CFL0, 1e-3 * ankCFL0_);
    }
}

void DANewtonKrylov::printConvergenceInfo(
    const word& solverType,
    const label iterI,
    const scalar stepSize,
    const scalar linRes,
    const scalar linRelTol,
    const scalar totalResNorm,
    const bool updatePC)
{
    /*
    Description:
        Print the convergence information of one nonlinear iteration: the
        L2 norms of each variable's part of the scaled residual vector
        (rVec0_), then call iterCallback_ (e.g., to print the functions)
    */

    // scientific format with nDigits decimals
    auto sci = [](const scalar val, const label nDigits) {
        std::ostringstream os;
        os << std::scientific << std::setprecision(nDigits) << val;
        return os.str();
    };

    // sumSqr: rho, rhoU (3 components), rhoE, turbulence variables
    scalarList sumSqr(3 + nTurb_, 0.0);
    {
        const PetscScalar* rArray;
        VecGetArrayRead(rVec0_, &rArray);
        for (label cellI = 0; cellI < nCells_; cellI++)
        {
            const label i0 = nVars_ * cellI;
            sumSqr[0] += sqr(rArray[i0]);
            for (label d = 0; d < 3; d++)
            {
                sumSqr[1] += sqr(rArray[i0 + 1 + d]);
            }
            sumSqr[2] += sqr(rArray[i0 + 4]);
            for (label t = 0; t < nTurb_; t++)
            {
                sumSqr[3 + t] += sqr(rArray[i0 + 5 + t]);
            }
        }
        VecRestoreArrayRead(rVec0_, &rArray);
    }
    forAll(sumSqr, i)
    {
        reduce(sumSqr[i], sumOp<scalar>());
    }

    // Right-align each heading and value within their shared width. Write the
    // separator explicitly so wide labels or numbers cannot merge columns.
    std::ostringstream headings, values;
    auto column = [&](const std::string& heading, const std::string& value, const size_t minWidth = 0) {
        if (headings.tellp() > 0)
        {
            headings << "  ";
            values << "  ";
        }
        const auto width = static_cast<int>(std::max({heading.size(), value.size(), minWidth}));
        headings << std::setw(width) << heading;
        values << std::setw(width) << value;
    };

    // a star before the iteration number marks a PC update
    column("Iter", (updatePC ? "*" : "") + std::to_string(iterI), 5);
    column("Type", solverType);
    column("REval", std::to_string(nFuncEvals_));
    column("CFL", sci(CFL_, 1));
    column("Step", sci(stepSize, 1));
    // Mark missed linear tolerances before rounding and reserve the same width on success.
    column("LinRes", (linRes <= linRelTol ? "  " : "!!") + sci(linRes, 1));
    column("Res-rho", sci(Foam::sqrt(sumSqr[0]), 3));
    column("Res-rhoU", sci(Foam::sqrt(sumSqr[1]), 3));
    column("Res-rhoE", sci(Foam::sqrt(sumSqr[2]), 3));
    forAll(turbNames_, t)
    {
        // Retain the residual and ordering of each transported turbulence state.
        const std::string heading = nTurb_ == 1 ? "Res-Turb" : "Res-Turb" + std::to_string(t + 1);
        column(heading, sci(Foam::sqrt(sumSqr[3 + t]), 3));
    }
    column("Res-All", sci(totalResNorm, 3));
    column("ExecTime", sci(mesh_.time().elapsedCpuTime(), 3));
    // unsteady (compact log): the headings only with the Init row of each time step
    if (!unsteady_ || iterI == 0)
    {
        Info << headings.str().c_str() << endl;
    }
    Info << values.str().c_str() << endl;

    if (iterCallback_)
    {
        meshChanged_ = iterCallback_(iterI);
    }

    if (!unsteady_)
    {
        Info << endl;
    }
}

bool DANewtonKrylov::solveANK(const scalar resNormRef, label& iter, const bool warmStart)
{
    /*
    Description:
        Approximate Newton-Krylov solver, Yildirim et al. 2019 Algorithm 3
        and ADflow's ANKStep. It runs the modes ANKD, ANK, and ANKE in order.
        A mode ends at its maxIters or once the relative residual is <= its
        exitTol, whichever comes first (one way). ANKD is turbulence
        decoupled: the flow variables are updated with the turbulence frozen,
        then the turbulence variables with the flow frozen (solveTurbStep).
        ANK is coupled with the Jacobian-vector products of the approximate
        residual R_1, ANKE (ANK exact) with the exact ones of R_0, as in NK. Return true if NK should start: the CFD
        tolerances are not met. It does not matter whether the last mode
        ended at its exitTol or maxIters.
    */

    if (!unsteady_)
    {
        Info << nl << "********* Solving the flow using the approximate "
             << "Newton-Krylov (ANK) solver *********" << nl << endl;
    }

    // characteristic time stepping in ANK only
    useCTS_ = daResidual_.machRef() > 0;

    // base states and steady residuals R_0
    this->setStateVec(wVec0_, "Var2Vec");
    this->calcResidualVec(wVec0_, rVec0_);
    scalar resNorm = 0.0;
    VecNorm(rVec0_, NORM_2, &resNorm);

    // initialize the CFL, step, and PC lagging variables
    // Resume the pseudo-time scale learned by ANK together with the converged flow.
    // Resetting only the CFL restarts a low-CFL transient after each design change.
    CFL_ = warmStart ? min(lastConvergedANKCFL_, ankCFLMax_) : ankCFL0_;
    if (warmStart && !unsteady_)
    {
        Info << "Resuming ANK at the last converged CFL " << CFL_ << endl;
    }
    scalar CFLMinBase = ankCFLMin0_;
    scalar CFLMin = ankCFLMin0_;
    scalar lambda = 1.0;
    scalar resNormPC = resNorm;
    scalar linResOld = 0.0;
    label iterPC = 0;

    // GMRES residual history
    List<PetscReal> linResHist(kspOpts_.GMRESMaxIters + 1, 0.0);

    // ANK modes: 0 ANKD, 1 ANK, 2 ANKE. ANKD is skipped for laminar and unsteady cases, because the
    // decoupled turbulence update (solveTurbStep) has no physical time term
    const wordList modeNames({"ANKD", "ANK", "ANKE"});
    FixedList<label, 3> modeMaxIters = ankModeMaxIters_;
    if (nTurb_ == 0 || unsteady_)
    {
        modeMaxIters[0] = 0;
    }
    // exitTol only applies if a later mode runs, so the last mode runs to finalRelTol
    FixedList<scalar, 3> exitTol = ankModeExitTol_;
    bool laterMode = nkMaxIters_ > 0;
    for (label modeI = 2; modeI >= 0; modeI--)
    {
        if (!laterMode)
        {
            exitTol[modeI] = 0.0;
        }
        laterMode = laterMode || modeMaxIters[modeI] > 0;
    }
    label mode = 0;
    label modeIters = 0;
    bool converged = false;

    const label iterStart = iter;
    if (iterStart == 0)
    {
        this->printConvergenceInfo("Init", iter, 0.0, 0.0, kspOpts_.GMRESRelTol, resNorm);
    }

    for (label iterI = iterStart + 1;; iterI++)
    {
        // freeze the BC flux at the base state (the last evaluation), and
        // recompute the base residuals with it
        this->freezeBCFlux();
        this->calcResidualVec(wVec0_, rVec0_);

        // residual scaling at the current base state
        this->updateResScale();
        this->getResidualVec(rVec0_);
        VecNorm(rVec0_, NORM_2, &resNorm);

        if (resNorm <= finalRelTol_ * resNormRef || resNorm < finalAbsTol_)
        {
            converged = true;
            if (!unsteady_)
            {
                Info << "ANK: relative residual " << resNorm / resNormRef
                     << " <= finalRelTol " << finalRelTol_ << ". CFD converged!" << endl;
            }
            break;
        }

        // --- one-way switch to the next mode at its maxIters or exitTol
        while (mode < 3 && (modeIters >= modeMaxIters[mode] || resNorm <= exitTol[mode] * resNormRef))
        {
            if (modeMaxIters[mode] > 0 && resNorm > exitTol[mode] * resNormRef && !unsteady_)
            {
                Info << modeNames[mode] << " ended at its maxIters at relative residual " << resNorm / resNormRef
                     << endl;
            }
            mode++;
            modeIters = 0;
            if (mode < 3 && modeMaxIters[mode] > 0 && !unsteady_)
            {
                Info << "Switching to " << modeNames[mode] << " at relative residual " << resNorm / resNormRef << endl;
            }
        }
        if (mode == 3)
        {
            break;
        }

        iter = iterI;
        modeIters++;
        const bool decoupled = (mode == 0);

        // --- adaptive PC lagging
        const bool updatePC =
            (iterPC % ankPCLag_ == 0)
            || (resNorm / resNormPC < ankPCUpdateTol_);

        if (updatePC)
        {
            // SER minimum CFL
            CFLMin = min(ankCFLMax_, CFLMinBase * Foam::pow(resNormRef / resNorm, ankCFLExponent_));

            // mRDM CFL update
            if (lambda < ankStepMin_)
            {
                CFL_ = max(CFL_ * ankCFLCutback_, CFLMin);
            }
            else if (resNorm < resNormPC && lambda >= ankConstCFLStep_)
            {
                CFL_ = max(
                    min(
                        CFL_ * Foam::pow(ankCFLFactor_, (resNormPC - resNorm) / resNormPC),
                        ankCFLMax_),
                    CFLMin);
            }
            else
            {
                CFL_ = max(CFL_, CFLMin);
            }

            resNormPC = resNorm;

            // time step and PC with the new CFL and states
            this->setdTInv(true);
            this->calcPCMat(false, nullptr);
            this->createKSP(kspOpts_);
            iterPC = 0;
        }
        else
        {
            // update the time step terms of the matrix-free operator
            this->setdTInv(true);
        }

        // --- linear solve with the approximate residual R_1 (frozen shock
        // sensor at the base state), or the exact residual R_0 in ANKE
        useApproxRes_ = (mode != 2);
        if (useApproxRes_)
        {
            frozenSensor_.reset(new surfaceScalarField(daResidual_.calcJSTDissipationSwitch()));
        }
        // decoupled: update the flow variables only. With turbFrozen_, the
        // residual vectors have zero turbulence entries, so the matrix-free
        // products and the line search norms exclude the turbulence. The
        // right-hand side is R_0 without its turbulence entries
        turbFrozen_ = decoupled;
        FormFunction(this, wVec0_, rVecBase_);
        MatMFFDSetBase(dRdW_, wVec0_, rVecBase_);

        Vec rhs = rVec0_;
        if (decoupled)
        {
            VecDuplicate(rVec0_, &rhs);
            VecCopy(rVec0_, rhs);
            PetscScalar* rhsArray;
            VecGetArray(rhs, &rhsArray);
            for (label cellI = 0; cellI < nCells_; cellI++)
            {
                for (label t = 0; t < nTurb_; t++)
                {
                    rhsArray[nVars_ * cellI + 5 + t] = 0.0;
                }
            }
            VecRestoreArray(rhs, &rhsArray);
        }
        // residual norm of the updated variables for the line search
        scalar resNormLS = 0.0;
        VecNorm(rhs, NORM_2, &resNormLS);

        KSPSetResidualHistory(ksp_, linResHist.begin(), linResHist.size(), PETSC_TRUE);
        KSPSolve(ksp_, rhs, dWVec_);
        if (decoupled)
        {
            VecDestroy(&rhs);
        }
        useApproxRes_ = false;

        PetscInt linIters = 0;
        KSPGetIterationNumber(ksp_, &linIters);
        scalar linRes = linResHist[linIters] / max(linResHist[0], VSMALL);
        if (!std::isfinite(linRes))
        {
            linRes = GREAT;
        }

        // --- physicality check
        // the decoupled flow update has no turbulence entries, so only rho and E limit its step
        lambda = this->physicalityCheck();
        if (CFL_ > CFLMin && lambda < ankStepMin_)
        {
            lambda = 0.0;
        }

        // --- backtracking line search on the unsteady residual norm
        if (lambda > 0)
        {
            bool LSFailed = true;
            for (label lsI = 0; lsI < 12; lsI++)
            {
                VecWAXPY(wVec1_, -lambda, dWVec_, wVec0_);
                this->boundFlowState(wVec1_);
                FormFunction(this, wVec1_, rVec1_);
                scalar unsteadyNorm = 0.0;
                VecNorm(rVec1_, NORM_2, &unsteadyNorm);
                if (std::isfinite(unsteadyNorm) && unsteadyNorm <= ankUnsteadyLSTol_ * resNormLS)
                {
                    LSFailed = false;
                    break;
                }
                lambda *= 0.7;
            }
            if (LSFailed)
            {
                if (CFL_ > CFLMin)
                {
                    lambda = 0.0;
                }
                else
                {
                    VecWAXPY(wVec1_, -lambda, dWVec_, wVec0_);
                    this->boundFlowState(wVec1_);
                }
            }
        }

        if (lambda == 0)
        {
            VecCopy(wVec0_, wVec1_);
        }
        turbFrozen_ = false;
        this->calcResidualVec(wVec1_, rVec1_);

        // decoupled: then update the turbulence with the new flow frozen
        if (decoupled)
        {
            this->solveTurbStep();
        }

        VecCopy(wVec1_, wVec0_);
        VecCopy(rVec1_, rVec0_);
        VecNorm(rVec0_, NORM_2, &resNorm);

        this->printConvergenceInfo(modeNames[mode], iterI, lambda, linRes, kspOpts_.GMRESRelTol, resNorm, updatePC);
        // Leave this mesh before another residual or preconditioner evaluation.
        if (meshChanged_ || iterI >= iterationLimit_)
        {
            useCTS_ = false;
            return false;
        }

        // --- update the PC in the next iteration if the linear solve failed
        // with a lagged PC or the step was rejected
        if ((linRes >= kspOpts_.GMRESRelTol && linResOld <= kspOpts_.GMRESRelTol) || lambda == 0)
        {
            iterPC = -1;
        }
        linResOld = linRes;

        // A failed solve at high CFL must never raise the floor. Otherwise
        // subsequent rejected line searches cannot cut the CFL any further.
        if (linRes > ankLinResMax_)
        {
            CFLMinBase = min(CFLMinBase, ankCFLCutback_ * CFL_ * Foam::pow(resNorm / resNormRef, ankCFLExponent_));
            iterPC = -1;
            lambda = 0.0;
        }

        iterPC++;
    }

    useCTS_ = false;
    if (converged)
    {
        return false;
    }
    const bool readyForNK = std::isfinite(resNorm) && nkMaxIters_ > 0;
    if (readyForNK)
    {
        // NK handoff floor. ANK-only solves keep the CFL actually used so the next design can resume it
        CFL_ = max(CFL_, min(ankCFLMax_, CFLMinBase * Foam::pow(resNormRef / max(resNorm, VSMALL), ankCFLExponent_)));
    }
    else
    {
        Info << "ANK: relative residual " << resNorm / resNormRef << " > finalRelTol " << finalRelTol_
             << (nkMaxIters_ > 0 ? " and not finite. NK skipped," : ".")
             << " CFD not converged!" << endl;
    }
    return readyForNK;
}

void DANewtonKrylov::solveNK(
    const scalar resNormRef,
    label& iter)
{
    /*
    Description:
        Newton-Krylov solver with the exact residual, PC updated every
        PCLag iterations and the CFL ramped up to CFLMax. It stops if it
        cannot halve its residual within NK_maxItersToHalveRes iterations. The
        residual may rise in between
    */

    if (!unsteady_)
    {
        Info << nl << "********* Solving the flow using the Newton-Krylov (NK) "
             << "solver *********" << nl << endl;
    }

    // base states and residuals, then freeze the BC flux at the NK
    // starting state for all the NK iterations. Updating it at every
    // iteration (as in ANK) can give a 2-cycle near convergence: at a far
    // field face with phi ~ 0, the inflow/outflow switch of the converged
    // state of one BC flux flips that flux, and vice versa
    this->setStateVec(wVec0_, "Var2Vec");
    this->calcResidualVec(wVec0_, rVec0_);
    this->freezeBCFlux();
    this->calcResidualVec(wVec0_, rVec0_);

    scalar resNorm = 0.0;
    VecNorm(rVec0_, NORM_2, &resNorm);
    scalar resNormOld = resNorm;
    scalar stepSize = 1.0;
    // residual and number of NK iterations when the residual was last halved
    scalar resNormHalf = resNorm;
    label itersHalf = 0;

    List<PetscReal> linResHist(kspOpts_.GMRESMaxIters + 1, 0.0);

    const label iterStart = iter;
    if (iterStart == 0)
    {
        this->printConvergenceInfo("Init", iter, 0.0, 0.0, kspOpts_.GMRESRelTol, resNorm);
    }

    for (label iterI = iterStart + 1; iterI <= iterStart + nkMaxIters_; iterI++)
    {
        // residual scaling at the current base state
        this->updateResScale();
        this->getResidualVec(rVec0_);
        VecNorm(rVec0_, NORM_2, &resNorm);

        if (resNorm < finalAbsTol_)
        {
            if (!unsteady_)
            {
                Info << "NK: residual " << resNorm << " < finalAbsTol "
                     << finalAbsTol_ << ". CFD converged!" << endl;
            }
            break;
        }
        if (resNorm / resNormRef < finalRelTol_)
        {
            if (!unsteady_)
            {
                Info << "NK: relative residual " << resNorm / resNormRef
                     << " < finalRelTol " << finalRelTol_ << ". CFD converged!" << endl;
            }
            break;
        }

        // --- stall check
        const label nkIters = iterI - iterStart - 1;
        if (resNorm <= 0.5 * resNormHalf)
        {
            resNormHalf = resNorm;
            itersHalf = nkIters;
        }
        else if (nkMaxItersToHalveRes_ > 0 && nkIters - itersHalf >= nkMaxItersToHalveRes_ && !unsteady_)
        {
            nkStalled_ = true;
            Info << "NK stalled: the residual was not halved in " << nkMaxItersToHalveRes_
                 << " iterations (NK_maxItersToHalveRes). Relative residual " << resNorm / resNormRef
                 << " > finalRelTol " << finalRelTol_ << ". CFD not converged!" << endl;
            break;
        }

        iter = iterI;

        if (iterI > iterStart + 1)
        {
            CFL_ = this->updateCFL(CFL_, resNorm, resNormOld, stepSize);
        }

        this->setdTInv(false);

        const bool updatePC = ((iterI - iterStart - 1) % nkPCLag_ == 0);
        if (updatePC)
        {
            this->calcPCMat(false, nullptr);
            this->createKSP(kspOpts_);
        }

        MatMFFDSetBase(dRdW_, wVec0_, rVec0_);

        KSPSetResidualHistory(ksp_, linResHist.begin(), linResHist.size(), PETSC_TRUE);
        KSPSolve(ksp_, rVec0_, dWVec_);
        PetscInt linIters = 0;
        KSPGetIterationNumber(ksp_, &linIters);
        const scalar linRes = linResHist[linIters] / max(linResHist[0], VSMALL);

        stepSize = this->lineSearch();

        VecCopy(wVec1_, wVec0_);
        VecCopy(rVec1_, rVec0_);

        resNormOld = resNorm;
        VecNorm(rVec0_, NORM_2, &resNorm);

        this->printConvergenceInfo("NK", iterI, stepSize, linRes, kspOpts_.GMRESRelTol, resNorm, updatePC);
        // Leave this mesh before another residual or preconditioner evaluation.
        if (meshChanged_ || iterI >= iterationLimit_)
        {
            return;
        }
    }
}

// * * * * * * * * * * * * * * * Member Functions  * * * * * * * * * * * * * //

PetscErrorCode DANewtonKrylov::FormFunction(void* ctx, Vec wVec, Vec rVec)
{
    /*
    Description:
        rVec = R(wVec) + V/dTau*(wVec - wVec0), the pseudo-transient
        residual. Its finite difference Jacobian is dR/dW + V/dTau
    */
    DANewtonKrylov* nk = static_cast<DANewtonKrylov*>(ctx);

    nk->calcResidualVec(wVec, rVec);

    Vec dW;
    VecDuplicate(wVec, &dW);
    VecWAXPY(dW, -1.0, nk->wVec0_, wVec);
    if (nk->useCTS_)
    {
        // characteristic time stepping: 5x5 blocks of the flow equations,
        // diagonal terms of the turbulence variables
        const label nVars = nk->nVars_;
        const PetscScalar* dTInvArray;
        VecGetArrayRead(nk->dTInv_, &dTInvArray);
        PetscScalar* dWArray;
        VecGetArray(dW, &dWArray);
        forAll(nk->rho_, cellI)
        {
            PetscScalar* dWi = &dWArray[nVars * cellI];
            const scalar* blk = &nk->ctsBlocks_[25 * cellI];
            scalar tdW[5];
            for (label k = 0; k < 5; k++)
            {
                tdW[k] = 0.0;
                for (label l = 0; l < 5; l++)
                {
                    tdW[k] += blk[5 * k + l] * dWi[l];
                }
            }
            for (label k = 0; k < 5; k++)
            {
                dWi[k] = tdW[k];
            }
            for (label k = 5; k < nVars; k++)
            {
                dWi[k] *= dTInvArray[nVars * cellI + k];
            }
        }
        VecRestoreArray(dW, &dWArray);
        VecRestoreArrayRead(nk->dTInv_, &dTInvArray);
    }
    else
    {
        VecPointwiseMult(dW, dW, nk->dTInv_);
    }
    VecAXPY(rVec, 1.0, dW);
    VecDestroy(&dW);

    return 0;
}

label DANewtonKrylov::solve(scalar& resNormRef, scalar& relResNorm)
{
    /*
    Description:
        Run ANK and optionally NK from the current conservative and turbulence
        fields. NK inherits the final ANK CFL after a successful handoff.

    Input/Output:
        resNormRef: the reference residual norm for finalRelTol and exitTol. If <= 0, the
        residual norm of the current fields is used and returned. This
        allows to keep the reference of the first (cold start) primal
        solution for the later warm starts in optimization

        relResNorm: the final residual norm relative to resNormRef

    Return:
        the number of nonlinear iterations across all active stages
    */

    meshChanged_ = false;
    nkStalled_ = false;
    const bool nkActive = nkMaxIters_ > 0;

    nFuncEvals_ = 0;
    this->readStateBounds();

    // create the PETSc objects for this solution, they are destroyed at the end
    this->createPETScObjects();

    // scaling of the states and residuals from the current fields
    this->calcWRef();

    // energy offset e0 = e - Cv*T for the physicality checks
    e0_ = (e_ - thermo_.Cv() * thermo_.T())().primitiveField();

    const bool firstPrimal = resNormRef <= 0;
    // residual norm of the initial fields. The BC flux is not frozen for
    // this first evaluation, then it is frozen at the initial state
    phiBC_.clear();
    this->setStateVec(wVec0_, "Var2Vec");
    if (this->boundFlowState(wVec0_))
    {
        this->setStateVec(wVec0_, "Vec2Var");
    }
    this->calcResiduals();
    this->freezeBCFlux();
    this->calcResiduals();
    this->updateResScale();
    this->getResidualVec(rVec0_);
    scalar resNormInit = 0.0;
    VecNorm(rVec0_, NORM_2, &resNormInit);
    if (firstPrimal)
    {
        resNormRef = max(resNormInit, VSMALL);
        // unsteady: each time step uses its own initial residual as the reference, but the ANK CFL carries over
        // from the previous time step (except for the first step)
        if (!unsteady_ || nTimeSteps_ <= 1)
        {
            lastConvergedANKCFL_ = 0.0;
            Info << "A star before Iter indicates a PC update. A double exclamation mark before LinRes indicates a missed GMRES relative tolerance." << endl;
        }
    }
    if (!unsteady_)
    {
        Info << "DANewtonKrylov: initial residual norm " << resNormInit
             << ", reference residual norm " << resNormRef << endl;
    }

    label iter = 0;

    // NK inherits the final ANK state and CFL.
    const bool resumeANK = (!firstPrimal || unsteady_) && !nkActive && lastConvergedANKCFL_ > 0;
    if (this->solveANK(resNormRef, iter, resumeANK))
    {
        // a warm start that is close enough to skip ANK: resume the last converged CFL instead of ramping it up again
        if (!firstPrimal && iter == 0)
        {
            CFL_ = max(CFL_, min(lastConvergedANKCFL_, ankCFLMax_));
        }
        this->solveNK(resNormRef, iter);
    }

    // The caller will rebuild the solver and evaluate the mapped state.
    if (meshChanged_)
    {
        this->destroyPETScObjects();
        return iter;
    }

    // make sure the solver variables are at the final state
    this->calcResidualVec(wVec0_, rVec0_);
    this->updateResScale();
    this->getResidualVec(rVec0_);
    scalar resNorm = 0.0;
    VecNorm(rVec0_, NORM_2, &resNorm);
    relResNorm = resNorm / resNormRef;

    if (relResNorm <= finalRelTol_)
    {
        lastConvergedANKCFL_ = CFL_;
    }

    // free the PETSc objects (PC matrix, its factorization, KSP, and vectors)
    // because they are not needed after the primal solution
    this->destroyPETScObjects();

    return iter;
}

void DANewtonKrylov::applyEigenMass(Vec x, Vec y, bool inverse) const
{
    /*
    Description:
        Apply the mass matrix M (or its inverse) of the linearized time-dependent equations
            M * dq/dt + J * q = 0
        in the NK state variables. J is the Jacobian of the scaled NK residual, so M is
        the cell volume times resScale_ (the same scaling as the residual). The flow
        variables are conservative, but the turbulence variables are primitive (e.g.,
        nuTilda), while their transport equations are written for rho*nuTilda. Therefore,
        each turbulence row has an extra coupling term with the density (state 0):
            d(rho*nuTilda) = rho*d(nuTilda) + nuTilda*d(rho)
        M is block lower-triangular, so its inverse is computed directly cell by cell.

    Input:
        x: the input vector in the scaled NK state variables

        inverse: false: y = M*x; true: y = M^-1*x

    Output:
        y: the output vector (must not be x)
    */

    const PetscScalar *in, *base;
    PetscScalar* out;
    VecGetArrayRead(wVec0_, &base);
    VecGetArrayRead(x, &in);
    VecGetArray(y, &out);
    forAll(rho_, cellI)
    {
        const label i = nVars_ * cellI;
        const scalar m = mesh_.V()[cellI] * resScale_[cellI];
        const scalar factor = inverse ? 1.0 / m : m;
        for (label k = 0; k < nVars_; k++)
        {
            scalar value = in[i + k];
            if (k >= 5)
            {
                const scalar coupling = base[i + k] / base[i] * in[i];
                value += inverse ? -coupling : coupling;
            }
            out[i + k] = factor * value;
        }
    }
    VecRestoreArray(y, &out);
    VecRestoreArrayRead(x, &in);
    VecRestoreArrayRead(wVec0_, &base);
}

PetscErrorCode DANewtonKrylov::eigenMatMult(Mat mat, Vec x, Vec y)
{
    /*
    Description:
        Matrix-free product for the PETSc shell matrix dRdW_ used in the eigenanalysis:
            y = (J + shift*M) * x
        J*x is computed by a central finite difference of the NK residual about the base
        flow wVec0_, with step h = 1e-6/max|x|:
            J*x = (R(w0 + h*x) - R(w0 - h*x)) / (2*h)
        Central differencing is second-order accurate, which matters here because the
        eigensolver calls this many times for the same fixed linearization (the
        one-sided difference in the regular NK solve is only first-order).

    Input:
        mat: the shell matrix; its context is the DANewtonKrylov object

        x: the input vector in the scaled NK state variables

    Output:
        y: the matrix-vector product
    */

    DANewtonKrylov* nk;
    MatShellGetContext(mat, &nk);
    PetscReal norm;
    VecNorm(x, NORM_INFINITY, &norm);
    if (norm == 0)
    {
        return VecSet(y, 0);
    }
    const scalar h = 1e-6 / norm;
    VecWAXPY(nk->wVec1_, h, x, nk->wVec0_);
    nk->calcResidualVec(nk->wVec1_, y);
    VecWAXPY(nk->wVec1_, -h, x, nk->wVec0_);
    nk->calcResidualVec(nk->wVec1_, nk->rVec1_);
    VecAXPY(y, -1.0, nk->rVec1_);
    VecScale(y, 0.5 / h);
    if (nk->eigenShift_ != 0)
    {
        nk->applyEigenMass(x, nk->rVec1_, false);
        VecAXPY(y, nk->eigenShift_, nk->rVec1_);
    }
    return 0;
}

label DANewtonKrylov::setupEigenOperator(scalar shift, scalar linearTol)
{
    /*
    Description:
        Prepare the linear operators for the shift-invert eigenanalysis about the current
        fields, which must be the converged steady solution (base flow). This:
        1. Creates the PETSc vectors and stores the base flow in wVec0_
        2. Uses the exact second-order residual (no approximate residual, frozen
           turbulence, or CTS) and the frozen inflow/outflow boundary choices from NK
        3. Builds the NK preconditioner of (J + shift*M), with shift*M on the diagonal
        4. Replaces dRdW_ with a matrix-free shell matrix (eigenMatMult) and creates the
           GMRES solver with the NK KSP options and relative tolerance linearTol
        Call finishEigenOperator when done.

    Input:
        shift: real shift in 1/s; applyEigenOperator(inverse=1) applies (L - shift*I)^-1

        linearTol: relative tolerance of the GMRES solve in each inverse application

    Output:
        return: the local length of the state vectors (nVars*nCells on this rank)
    */

    if (unsteady_ || wVec0_)
    {
        FatalErrorInFunction << "Eigenanalysis requires an idle, steady DARhoJSTFoam solver"
                             << abort(FatalError);
    }
    this->createPETScObjects();
    this->calcWRef();
    useApproxRes_ = false;
    turbFrozen_ = false;
    useCTS_ = false;
    eigenShift_ = shift;
    eigenSolveCount = 0;
    this->setStateVec(wVec0_, "Var2Vec");
    // A completed NK solve has already frozen its inflow/outflow decisions.
    if (!phiBC_.size())
    {
        this->calcResiduals();
        this->freezeBCFlux();
    }
    this->restoreEigenBase();
    this->updateResScale();

    // Assemble the usual NK preconditioner with the physical shift on its diagonal.
    PetscScalar* diag;
    VecGetArray(dTInv_, &diag);
    forAll(rho_, cellI)
    {
        for (label k = 0; k < nVars_; k++)
        {
            diag[nVars_ * cellI + k] = shift * mesh_.V()[cellI] * resScale_[cellI];
        }
    }
    VecRestoreArray(dTInv_, &diag);
    this->calcPCMat(false, nullptr);

    const label n = nVars_ * nCells_;
    MatDestroy(&dRdW_);
    MatCreateShell(PETSC_COMM_WORLD, n, n, PETSC_DETERMINE, PETSC_DETERMINE, this, &dRdW_);
    MatShellSetOperation(dRdW_, MATOP_MULT, reinterpret_cast<void (*)()>(eigenMatMult));
    KSPOptions opts = kspOpts_;
    opts.GMRESRelTol = linearTol;
    this->createKSP(opts);
    return n;
}

label DANewtonKrylov::applyEigenOperator(Vec x, Vec y, label inverse)
{
    /*
    Description:
        Apply the linearized flow operator L or its shift-invert form. From
            M * dq/dt + J * q = 0
        the operator is L = -M^-1 * J, so that dq/dt = L*q and the eigenvalues of L
        are the growth rates/frequencies of the perturbations. Then:
            inverse = 1: y = (L - shift*I)^-1 * x, i.e., solve (J + shift*M)*y = -M*x
                         with preconditioned GMRES
            inverse = 0: y = L*x = -M^-1 * (J + shift*M)*x + shift*x

    Input:
        x: the input vector in the scaled NK state variables

        inverse: 0 to apply L, 1 to apply (L - shift*I)^-1

    Output:
        y: the output vector

        return: 0 on success, or the negative KSP converged reason if GMRES fails
    */

    if (inverse)
    {
        this->applyEigenMass(x, rVecBase_, false);
        VecScale(rVecBase_, -1);
        // initial residual of GMRES (zero initial guess) is the norm of the right-hand side
        PetscReal residual0;
        VecNorm(rVecBase_, NORM_2, &residual0);
        double startTime = MPI_Wtime();
        KSPSolve(ksp_, rVecBase_, y);
        KSPConvergedReason reason;
        KSPGetConvergedReason(ksp_, &reason);
        PetscInt its;
        PetscReal residual;
        KSPGetIterationNumber(ksp_, &its);
        KSPGetResidualNorm(ksp_, &residual);
        eigenSolveCount++;
        std::ostringstream os;
        os << "Eigen GMRES solve " << std::setw(4) << eigenSolveCount
           << ": iterations " << std::setw(4) << its
           << ", initial residual " << std::scientific << std::setprecision(3) << residual0
           << ", final residual " << residual
           << ", time " << std::fixed << std::setprecision(2) << MPI_Wtime() - startTime << " s";
        Info << os.str().c_str() << endl;
        if (reason < 0)
        {
            Info << "Eigenanalysis GMRES failed, reason " << reason << endl;
            return reason;
        }
    }
    else
    {
        // Undo the spectral shift to return the original physical generator.
        MatMult(dRdW_, x, rVecBase_);
        this->applyEigenMass(rVecBase_, y, true);
        VecScale(y, -1);
        VecAXPY(y, eigenShift_, x);
    }
    return 0;
}

void DANewtonKrylov::perturbEigenBase(Vec direction, scalar amplitude)
{
    /*
    Description:
        Set the OpenFOAM fields to the perturbed state w0 + amplitude*direction. The
        residual evaluation is used to do this so that the same conservative-to-primitive
        conversion and boundary condition updates as in the Jacobian product are applied.
        Used by DARhoJSTFoam::writeEigenMode to compute the primitive-variable mode shapes.
        Call restoreEigenBase afterward.

    Input:
        direction: perturbation direction in the scaled NK state variables

        amplitude: perturbation size
    */

    VecWAXPY(wVec1_, amplitude, direction, wVec0_);
    this->calcResidualVec(wVec1_, rVec1_);
}

void DANewtonKrylov::restoreEigenBase()
{
    /*
    Description:
        Reset the OpenFOAM fields (including boundary values) to the base flow wVec0_.
    */

    this->calcResidualVec(wVec0_, rVec0_);
}

void DANewtonKrylov::finishEigenOperator()
{
    /*
    Description:
        End the eigenanalysis: reset the fields to the base flow and destroy the PETSc
        objects created in setupEigenOperator.
    */

    this->restoreEigenBase();
    this->destroyPETScObjects();
}

void DANewtonKrylov::exportOldState(PtrList<volScalarField>& fields) const
{
    // Only the older level needs temporary fields. The current solution
    // already lives in the mesh registry. Pack rho*turbulence, as in BDF2.
    fields.setSize(nVars_);
    forAll(fields, k)
    {
        fields.set(k, new volScalarField(IOobject("jstOld" + Foam::name(k), mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE), mesh_, dimensionedScalar(dimless, Zero)));
        forAll(rho_, cellI)
        {
            fields[k][cellI] = wOld_[nVars_ * cellI + k];
        }
    }
}

void DANewtonKrylov::importOldState(const PtrList<volScalarField>& fields, label completedSteps)
{
    // The reconstructed solver has no time history until the mapped level
    // is unpacked. advanceTime fills the other slot from the current fields.
    nTimeSteps_ = completedSteps;
    wOld_.setSize(nCells_ * nVars_);
    forAll(fields, k)
    {
        forAll(rho_, cellI)
        {
            wOld_[nVars_ * cellI + k] = fields[k][cellI];
        }
    }
}

void DANewtonKrylov::saveCheckpoint(Checkpoint& cp) const
{
    // Called after advanceTime, before any pseudo-time updates.
    cp.old = wOld_;
    cp.oldOld = wOldOld_;
    cp.cfl = lastConvergedANKCFL_;
    cp.steps = nTimeSteps_;
    cp.flux.setSize(phi_.boundaryField().size());
    forAll(cp.flux, patchI)
    {
        cp.flux[patchI] = phi_.boundaryField()[patchI];
    }
}

void DANewtonKrylov::restoreCheckpoint(const Checkpoint& cp)
{
    // The primitive turbulence fields were restored separately. Preserve the
    // exact conservative flow state used by the first ANK residual evaluation.
    wOld_ = cp.old;
    wOldOld_ = cp.oldOld;
    lastConvergedANKCFL_ = cp.cfl;
    nTimeSteps_ = cp.steps;
    forAll(rho_, i)
    {
        const label k = nVars_ * i;
        rho_[i] = wOld_[k];
        rhoU_[i] = vector(wOld_[k + 1], wOld_[k + 2], wOld_[k + 3]);
        rhoE_[i] = wOld_[k + 4];
    }
    forAll(cp.flux, patchI)
    {
        phi_.boundaryFieldRef()[patchI] = cp.flux[patchI];
    }
    this->setBDFOrder(nTimeSteps_ == 1 ? 1 : 2);
}

void DANewtonKrylov::advanceTime(const scalar deltaT, const bool firstStep)
{
    /*
    Description:
        Unsteady (dual time stepping): start a new physical time step. The current conservative states become
        time level n and the old level n becomes n-1. The first step uses BDF1 (backward Euler), unless the
        start folder has the old time level (readOldTime, restart), the later steps the second order backward
        scheme (BDF2, constant deltaT):
            BDF1: dW/dt = (W - W^n)/dt
            BDF2: dW/dt = (1.5*W - 2*W^n + 0.5*W^(n-1))/dt
        The fields must be at the converged state of the previous step (or the initial state).

    Input:
        deltaT: the physical time step
        firstStep: true for the first step of a time integration

    Example:
        for each time step: advanceTime(dt, step == 1); then solve(resNormRef, relResNorm)
    */

    const label nStates = nVars_ * nCells_;
    if (wOld_.size() != nStates)
    {
        wOld_.setSize(nStates, 0.0);
        wOldOld_.setSize(nStates, 0.0);
    }
    if (firstStep)
    {
        nTimeSteps_ = 0;
        // restart: if the start folder has the old time level (written by writeOldTime), load W^(n-1) into wOld_;
        // the shift below moves it to wOldOld_ and nTimeSteps_ = 2 gives BDF2 from the first step
        // Mesh motion starts from time zero with the first swept volume.
        if (!dynamic_cast<dynamicFvMesh&>(mesh_).dynamic() && this->readOldTime())
        {
            nTimeSteps_ = 1;
            Info << "Unsteady restart: old time level read, BDF2 from the first step" << endl;
        }
        else
        {
            Info << "Unsteady: no old time level found, BDF1 for the first step" << endl;
        }
    }

    // shift the time levels: n -> n-1, current -> n
    wOldOld_ = wOld_;
    forAll(rho_, cellI)
    {
        for (label k = 0; k < nVars_; k++)
        {
            wOld_[nVars_ * cellI + k] = this->cellConsState(cellI, k);
        }
    }

    nTimeSteps_++;
    dtPhys_ = deltaT;
    this->setBDFOrder(nTimeSteps_ == 1 ? 1 : 2);
}

void DANewtonKrylov::setBDFOrder(label order)
{
    // Use the same coefficients for ANK and the tangent/adjoint PC.
    if (order == 1)
    {
        bdfCoeffs_[0] = 1.0;
        bdfCoeffs_[1] = -1.0;
        bdfCoeffs_[2] = 0.0;
    }
    else
    {
        bdfCoeffs_[0] = 1.5;
        bdfCoeffs_[1] = -2.0;
        bdfCoeffs_[2] = 0.5;
    }
}

void DANewtonKrylov::writeOldTime() const
{
    /*
    Description:
        Unsteady restart: write the old time level W^(n-1) (wOld_ after step n converged) to the current time
        folder, as OpenFOAM's _0 fields: rho_0, rhoU_0, rhoE_0 (conservative) and <turb>_0 (the turbulence
        variable itself, i.e., (rho*var)/rho). readOldTime reads them back when a run starts from this folder.
        The fields have calculated patches (only the cell values are used).

    Example:
        after the step converged, at the write steps: writeOldTime(); runTime.writeNow();
    */

    const word timeName = mesh_.time().timeName();

    // temporary (unregistered) fields filled with the cell values of wOld_
    volScalarField rho0(
        IOobject("rho_0", timeName, mesh_, IOobject::NO_READ, IOobject::NO_WRITE, false),
        mesh_,
        dimensionedScalar(rho_.dimensions(), Zero),
        calculatedFvPatchScalarField::typeName);
    volVectorField rhoU0(
        IOobject("rhoU_0", timeName, mesh_, IOobject::NO_READ, IOobject::NO_WRITE, false),
        mesh_,
        dimensionedVector(rhoU_.dimensions(), Zero),
        calculatedFvPatchVectorField::typeName);
    volScalarField rhoE0(
        IOobject("rhoE_0", timeName, mesh_, IOobject::NO_READ, IOobject::NO_WRITE, false),
        mesh_,
        dimensionedScalar(rhoE_.dimensions(), Zero),
        calculatedFvPatchScalarField::typeName);
    forAll(rho0, cellI)
    {
        const label i0 = nVars_ * cellI;
        rho0[cellI] = wOld_[i0];
        for (label d = 0; d < 3; d++)
        {
            rhoU0[cellI][d] = wOld_[i0 + 1 + d];
        }
        rhoE0[cellI] = wOld_[i0 + 4];
    }
    rho0.write();
    rhoU0.write();
    rhoE0.write();

    // turbulence variables: wOld_ stores rho*var
    forAll(turbVars_, t)
    {
        volScalarField turb0(
            IOobject(turbNames_[t] + "_0", timeName, mesh_, IOobject::NO_READ, IOobject::NO_WRITE, false),
            mesh_,
            dimensionedScalar(turbVars_[t].dimensions(), Zero),
            calculatedFvPatchScalarField::typeName);
        forAll(turb0, cellI)
        {
            turb0[cellI] = wOld_[nVars_ * cellI + 5 + t] / rho0[cellI];
        }
        turb0.write();
    }
}

bool DANewtonKrylov::readOldTime()
{
    /*
    Description:
        Unsteady restart: read the old time level W^(n-1) written by writeOldTime (rho_0, rhoU_0, rhoE_0,
        <turb>_0) from the current time folder (the start time) into wOld_ (turbulence: rho_0*<turb>_0).
        The time step must be the same as in the run that wrote them.

    Output:
        Return true if all the files exist (checked on all processors) and were read, false otherwise
        (wOld_ unchanged, the first step then uses BDF1)

    Example:
        in advanceTime for the first step: if (readOldTime()) nTimeSteps_ = 1;
    */

    // all the old time fields must exist on all processors
    label found = DAUtility::isFieldReadable(mesh_, "rho_0", "volScalarField")
        * DAUtility::isFieldReadable(mesh_, "rhoU_0", "volVectorField")
        * DAUtility::isFieldReadable(mesh_, "rhoE_0", "volScalarField");
    forAll(turbNames_, t)
    {
        found *= DAUtility::isFieldReadable(mesh_, turbNames_[t] + "_0", "volScalarField");
    }
    reduce(found, minOp<label>());
    if (!found)
    {
        return false;
    }

    const word timeName = mesh_.time().timeName();
    const volScalarField rho0(
        IOobject("rho_0", timeName, mesh_, IOobject::MUST_READ, IOobject::NO_WRITE, false), mesh_);
    const volVectorField rhoU0(
        IOobject("rhoU_0", timeName, mesh_, IOobject::MUST_READ, IOobject::NO_WRITE, false), mesh_);
    const volScalarField rhoE0(
        IOobject("rhoE_0", timeName, mesh_, IOobject::MUST_READ, IOobject::NO_WRITE, false), mesh_);
    forAll(rho0, cellI)
    {
        const label i0 = nVars_ * cellI;
        wOld_[i0] = rho0[cellI];
        for (label d = 0; d < 3; d++)
        {
            wOld_[i0 + 1 + d] = rhoU0[cellI][d];
        }
        wOld_[i0 + 4] = rhoE0[cellI];
    }

    // turbulence variables: the conservative state is rho*var
    forAll(turbNames_, t)
    {
        const volScalarField turb0(
            IOobject(turbNames_[t] + "_0", timeName, mesh_, IOobject::MUST_READ, IOobject::NO_WRITE, false), mesh_);
        forAll(turb0, cellI)
        {
            wOld_[nVars_ * cellI + 5 + t] = rho0[cellI] * turb0[cellI];
        }
    }

    return true;
}

void DANewtonKrylov::calcAdjointPCMat(Mat adjPCMat)
{
    /*
    Description:
        Assemble the adjoint preconditioner matrix [dR/dW]^T from the NK
        approximate Jacobian (see calcPCMat). The residuals must have been
        computed at the current state, so that the BC coefficients and the
        JST fluxes are up to date. adjPCMat must be created (MatCreate) but
        not sized; this function sets its size and preallocation
    */

    const label nLocalAdj = daIndex_.nLocalAdjointStates;
    if (nLocalAdj != nVars_ * nCells_)
    {
        FatalErrorInFunction
            << "nLocalAdjointStates " << nLocalAdj << " != nVars*nCells "
            << nVars_ * nCells_ << abort(FatalError);
    }

    // preallocation: the row of a state at cell c has the residuals of c and
    // its neighbour cells (all nVars_ variables of each)
    labelList nLocalNbrs(nCells_, 1);
    labelList nOffNbrs(nCells_, 0);
    forAll(mesh_.owner(), faceI)
    {
        nLocalNbrs[mesh_.owner()[faceI]]++;
        nLocalNbrs[mesh_.neighbour()[faceI]]++;
    }
    forAll(mesh_.boundary(), patchI)
    {
        if (mesh_.boundary()[patchI].coupled())
        {
            const labelUList& faceCells = mesh_.boundary()[patchI].faceCells();
            forAll(faceCells, faceI)
            {
                if (globalCells_.isLocal(nbrGlobalCells_[patchI][faceI]))
                {
                    nLocalNbrs[faceCells[faceI]]++;
                }
                else
                {
                    nOffNbrs[faceCells[faceI]]++;
                }
            }
        }
    }
    List<PetscInt> dnnz(nLocalAdj, 0);
    List<PetscInt> onnz(nLocalAdj, 0);
    const label adjStart = daIndex_.globalAdjointStateNumbering.localStart();
    forAll(rho_, cellI)
    {
        for (label v = 0; v < nVars_; v++)
        {
            const label localRow = adjIdx_[nVars_ * cellI + v] - adjStart;
            dnnz[localRow] = min(nVars_ * nLocalNbrs[cellI], nLocalAdj);
            onnz[localRow] = nVars_ * nOffNbrs[cellI];
        }
    }

    MatSetSizes(adjPCMat, nLocalAdj, nLocalAdj, PETSC_DETERMINE, PETSC_DETERMINE);
    MatSetFromOptions(adjPCMat);
    MatMPIAIJSetPreallocation(adjPCMat, 0, dnnz.begin(), 0, onnz.begin());
    MatSeqAIJSetPreallocation(adjPCMat, 0, dnnz.begin());
    MatSetOption(adjPCMat, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE);
    MatSetUp(adjPCMat);
    MatZeroEntries(adjPCMat);

    this->calcPCMat(true, adjPCMat);
}

} // End namespace Foam

#else

// AD modes: only the destructor is needed (the AD solvers never create a
// DANewtonKrylov object)
namespace Foam
{
DANewtonKrylov::~DANewtonKrylov()
{
}
}

#endif

// ************************************************************************* //
