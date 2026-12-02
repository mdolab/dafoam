/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        ANK/NK primal solver for DARhoJSTFoam, see DANewtonKrylov.H.
        The preconditioner follows HiSA's approximate Jacobian.

\*---------------------------------------------------------------------------*/

#include "DANewtonKrylov.H"

// The ANK/NK solver works with PETSc doubles, so it is only compiled in the
// original (non-AD) mode. The AD libraries never run the primal solver
#if !defined(CODI_ADF) && !defined(CODI_ADR)

#include "emptyFvPatch.H"
#include "cyclicFvPatch.H"
#include "IOmanip.H"
#include <algorithm>
#include <sstream>
#include <iomanip>

// * * * * * * * * * * * * * * * Local Functions  * * * * * * * * * * * * * //

namespace Foam
{

/// 5x5 Jacobian block, ordering: rho, rhoUx, rhoUy, rhoUz, rhoE
typedef scalar JacBlock[5][5];

/// set all the entries of blk to zero
static void zeroBlock(JacBlock& blk)
{
    for (label i = 0; i < 5; i++)
    {
        for (label j = 0; j < 5; j++)
        {
            blk[i][j] = 0.0;
        }
    }
}

/*
    Euler flux Jacobian A = d(F.S)/dW for the inviscid flux through the face
    area vector S, evaluated at the cell state W = (rho, m = rhoU, E = rhoE).
    Same as HiSA laxFriedrichs::addFluxTerms, but the pressure includes the
    energy offset e0 = e - Cv*T used by OpenFOAM's thermo:
        p = (gamma-1)*(E - 0.5*|m|^2/rho - rho*e0)
    Example: eulerFluxJacobian(rho[i], rhoU[i], rhoE[i], g[i], e0[i], Sf, A)
*/
static void eulerFluxJacobian(
    const scalar rho,
    const vector& m,
    const scalar E,
    const scalar gamma,
    const scalar e0,
    const vector& S,
    JacBlock& A)
{
    const vector u = m / rho;
    const scalar Un = u & S;
    const scalar q2 = magSqr(u);
    const scalar gm1 = gamma - 1.0;
    // pressure and its derivative wrt rho at constant m and E
    const scalar p = gm1 * (E - 0.5 * rho * q2 - rho * e0);
    const scalar dpdRho = gm1 * (0.5 * q2 - e0);
    // total enthalpy
    const scalar H = (E + p) / rho;

    // continuity flux m.S
    A[0][0] = 0.0;
    for (label j = 0; j < 3; j++)
    {
        A[0][1 + j] = S[j];
    }
    A[0][4] = 0.0;

    // momentum flux m*Un + p*S
    for (label i = 0; i < 3; i++)
    {
        A[1 + i][0] = -u[i] * Un + S[i] * dpdRho;
        for (label j = 0; j < 3; j++)
        {
            A[1 + i][1 + j] = u[i] * S[j] - gm1 * S[i] * u[j];
        }
        A[1 + i][1 + i] += Un;
        A[1 + i][4] = gm1 * S[i];
    }

    // energy flux (E + p)*Un
    A[4][0] = Un * (dpdRho - H);
    for (label j = 0; j < 3; j++)
    {
        A[4][1 + j] = H * S[j] - gm1 * Un * u[j];
    }
    A[4][4] = gamma * Un;
}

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
      nkDict_(daOption.getAllOptions().subDict("rhoJST").subDict("NK")),
      ankDict_(daOption.getAllOptions().subDict("rhoJST").subDict("ANK")),
      turbFrozen_(false),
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
        Read the NK and ANK subdictionaries of the rhoJST option.
        ANK defaults are from
        Yildirim et al. 2019 Table 2 and ADflow
    */

    // --- NK
    // convergence: relTol is relative to the reference residual norm
    nkMaxIters_ = nkDict_.getOrDefault<label>("maxIters", 100);
    nkRelTol_ = nkDict_.getOrDefault<scalar>("relTol", 1e-8);
    nkAbsTol_ = nkDict_.getOrDefault<scalar>("absTol", 1e-16);
    // pseudo-time CFL: reference for the cutback floor and maximum value
    nkCFL0_ = nkDict_.getOrDefault<scalar>("CFL0", 10.0);
    nkCFLMax_ = nkDict_.getOrDefault<scalar>("CFLMax", 1e8);
    // recompute the PC matrix every PCLag iterations
    nkPCLag_ = nkDict_.getOrDefault<label>("PCLag", 1);
    nkKSP_ = this->readKSPOptions(nkDict_, 100, 1);

    // --- ANK
    ankMaxIters_ = ankDict_.getOrDefault<label>("maxIters", 200);
    // relative tolerance to stop ANK (and switch to NK if active)
    ankRelTol_ = ankDict_.getOrDefault<scalar>("relTol", 1e-8);
    // CFL: initial, SER minimum base, max, mRDM factor, SER exponent, cutback
    ankCFL0_ = ankDict_.getOrDefault<scalar>("CFL0", 5.0);
    ankCFLMin0_ = ankDict_.getOrDefault<scalar>("CFLMin0", 1.0);
    ankCFLLimit_ = ankDict_.getOrDefault<scalar>("CFLLimit", 1e5);
    ankCFLFactor_ = ankDict_.getOrDefault<scalar>("CFLFactor", 10.0);
    ankCFLExponent_ = ankDict_.getOrDefault<scalar>("CFLExponent", 0.5);
    ankCFLCutback_ = ankDict_.getOrDefault<scalar>("CFLCutback", 0.5);
    // step size: min step, CFL ramp step, physicality and line search tols
    ankStepMin_ = ankDict_.getOrDefault<scalar>("stepMin", 0.01);
    ankConstCFLStep_ = ankDict_.getOrDefault<scalar>("constCFLStep", 0.4);
    ankPhysicalLSTol_ = ankDict_.getOrDefault<scalar>("physicalLSTol", 0.2);
    // max relative decrease of the turbulence variables
    ankPhysicalLSTolTurb_ = ankDict_.getOrDefault<scalar>("physicalLSTolTurb", 0.99);
    ankUnsteadyLSTol_ = ankDict_.getOrDefault<scalar>("unsteadyLSTol", 1.0);
    // adaptive PC lagging and the max linear residual
    ankPCUpdateTol_ = ankDict_.getOrDefault<scalar>("PCUpdateTol", 0.5);
    ankJacobianLag_ = ankDict_.getOrDefault<label>("JacobianLag", 10);
    ankLinResMax_ = ankDict_.getOrDefault<scalar>("linResMax", 0.1);
    // use the exact residual R_0 below this relative tolerance
    ankSecondOrdSwitchTol_ = ankDict_.getOrDefault<scalar>("secondOrdSwitchTol", 0.0);
    ankCharTimeStepPhi_ = ankDict_.getOrDefault<scalar>("charTimeStepPhi", 0.1);
    ankMachInf_ = ankDict_.getOrDefault<scalar>("MachInf", daResidual_.machRef());
    ankKSP_ = this->readKSPOptions(ankDict_, 40, 2);
    // turbulence decoupled ANK (Yildirim et al. 2019 Algorithm 3, ADflow's
    // decoupled ANK) until turbDecoupledIters iterations or the relative
    // residual turbDecoupledTol, then coupled. The default -1 runs the
    // coupled ANK from the first iteration
    ankTurbDecoupledIters_ = ankDict_.getOrDefault<label>("turbDecoupledIters", -1);
    ankTurbDecoupledTol_ = ankDict_.getOrDefault<scalar>("turbDecoupledTol", 1e-3);

    auto printKSP = [](const KSPOptions& opt) {
        Info << "    GMRESRelTol " << opt.GMRESRelTol
             << ", GMRESMaxIters " << opt.GMRESMaxIters
             << ", GMRESRestart " << opt.GMRESRestart << nl
             << "    ASMOverlap " << opt.ASMOverlap
             << ", GlobalPCIters " << opt.globalPCIters
             << ", LocalPCIters " << opt.localPCIters
             << ", PCFillLevel " << opt.PCFillLevel
             << ", JacMatReOrdering " << opt.matOrdering << endl;
    };

    Info << "ANK convergence controls:" << nl
         << "    maxIters " << ankMaxIters_ << ", relTol " << ankRelTol_ << nl
         << "    turbDecoupledIters " << ankTurbDecoupledIters_
         << ", turbDecoupledTol " << ankTurbDecoupledTol_ << nl
         << "Advanced ANK controls:" << nl
         << "    handoffTolFactor " << ankDict_.getOrDefault<scalar>("handoffTolFactor", 10.0) << nl
         << "    CFL0 " << ankCFL0_ << ", CFLMin0 " << ankCFLMin0_
         << ", CFLLimit " << ankCFLLimit_
         << ", CFLFactor " << ankCFLFactor_
         << ", CFLExponent " << ankCFLExponent_
         << ", CFLCutback " << ankCFLCutback_ << nl
         << "    stepMin " << ankStepMin_
         << ", constCFLStep " << ankConstCFLStep_
         << ", physicalLSTol " << ankPhysicalLSTol_
         << ", physicalLSTolTurb " << ankPhysicalLSTolTurb_
         << ", unsteadyLSTol " << ankUnsteadyLSTol_ << nl
         << "    PCUpdateTol " << ankPCUpdateTol_
         << ", JacobianLag " << ankJacobianLag_
         << ", linResMax " << ankLinResMax_
         << ", secondOrdSwitchTol " << ankSecondOrdSwitchTol_ << nl
         << "    VLR time stepping " << (daResidual_.machRef() > 0 ? "on" : "off")
         << ", MachInf " << ankMachInf_
         << ", charTimeStepPhi " << ankCharTimeStepPhi_ << endl;
    printKSP(ankKSP_);

    if (nkDict_.getOrDefault<label>("active", 0))
    {
        Info << "NK convergence controls:" << nl
             << "    active 1, maxIters " << nkMaxIters_ << ", relTol " << nkRelTol_
             << nl << "Advanced NK controls:" << nl
             << "    absTol " << nkAbsTol_ << nl
             << "    CFL0 " << nkCFL0_ << ", CFLMax " << nkCFLMax_
             << ", PCLag " << nkPCLag_ << endl;
        printKSP(nkKSP_);
    }
}

DANewtonKrylov::KSPOptions DANewtonKrylov::readKSPOptions(
    const dictionary& dict,
    const label defaultMaxIters,
    const label defaultFillLevel) const
{
    /*
    Description:
        Read the GMRES and PC options from dict
    */
    KSPOptions opt;
    opt.GMRESRelTol = dict.getOrDefault<scalar>("GMRESRelTol", 0.05);
    opt.GMRESMaxIters = dict.getOrDefault<label>("GMRESMaxIters", defaultMaxIters);
    opt.GMRESRestart = dict.getOrDefault<label>("GMRESRestart", opt.GMRESMaxIters);
    opt.ASMOverlap = dict.getOrDefault<label>("ASMOverlap", 1);
    opt.globalPCIters = dict.getOrDefault<label>("GlobalPCIters", 1);
    opt.localPCIters = dict.getOrDefault<label>("LocalPCIters", 1);
    opt.PCFillLevel = dict.getOrDefault<label>("PCFillLevel", defaultFillLevel);
    // natural keeps the OpenFOAM cell order, which is more robust for the
    // ILU of boundary layer meshes than rcm
    opt.matOrdering = dict.getOrDefault<word>("JacMatReOrdering", "natural");
    return opt;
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
        WRef_[5 + idxI] = ankDict_.getOrDefault<scalar>(
            name + "Ref",
            nkDict_.getOrDefault<scalar>(name + "Ref", defaultRef));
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

    const scalar b = min(CFL_ / ankCFLLimit_, 1.0);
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
        zeroBlock(Pbar);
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
        zeroBlock(S);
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
        zeroBlock(Si);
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

void DANewtonKrylov::calcPCMat(const bool adjointMode, Mat adjPCMat)
{
    /*
    Description:
        Assemble the approximate Jacobian of the residuals (based on HiSA):
        - inviscid: central Euler flux Jacobian with the JST scalar
          dissipation lumped to 2nd order, eps = jst_k2*sensor + epsW +
          jst_sigma*jst_k4 (the R_2 approximation of Yildirim et al. 2019),
          plus the low Mach number preconditioned dissipation if jst_zeta < 1
        - viscous: thin layer Jacobian of laplacian(muEff, U) and
          laplacian(alphaEff, e)
        - boundaries: chained through the BC valueInternalCoeffs (inviscid)
          and gradientInternalCoeffs (viscous)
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

    // cell quantities
    const volScalarField gamma(thermo_.gamma());
    const volScalarField Cv(thermo_.Cv());
    const volScalarField& T = thermo_.T();
    // speed of sound, same as in the JST fluxes (without zeta)
    const volScalarField c(sqrt(gamma / psi_));
    // energy offset e0 = e - Cv*T of OpenFOAM's thermo
    const volScalarField e0(e_ - Cv * T);
    e0_ = e0.primitiveField();
    // JST shock sensor at faces for the dissipation coefficient
    const surfaceScalarField sensor(daResidual_.calcJSTShockSensor());

    const label inviscid = daResidual_.inviscid();
    const scalar jst_k2 = daResidual_.jstK2();
    const scalar jst_k4 = daResidual_.jstK4();
    const scalar jst_sigma = daResidual_.jstSigma();
    const scalar jst_zeta = daResidual_.jstZeta();

    // effective viscosity and thermal diffusivity (zero for inviscid flows)
    const volScalarField muEff(
        inviscid
            ? volScalarField(
                IOobject("muEffPC", mesh_.time().timeName(), mesh_),
                mesh_,
                dimensionedScalar("muEffPC", dimDynamicViscosity, 0.0))
            : turbulence_.muEff()());
    const volScalarField alphaEff(
        inviscid
            ? volScalarField(
                IOobject("alphaEffPC", mesh_.time().timeName(), mesh_),
                mesh_,
                dimensionedScalar("alphaEffPC", dimDynamicViscosity, 0.0))
            : turbulence_.alphaEff()());

    const surfaceScalarField& w = mesh_.weights();
    // central flux weights wC = 0.5 + zeta*(w - 0.5), as in the JST fluxes
    const surfaceScalarField wC(jst_zeta < 1.0 ? (0.5 + jst_zeta * (w - 0.5))() : w);
    const surfaceVectorField& Sf = mesh_.Sf();
    const surfaceScalarField& magSf = mesh_.magSf();
    const surfaceScalarField& deltaCoeffs = mesh_.deltaCoeffs();
    const scalarField& V = mesh_.V();

    // MRF: frame volume flux (Omega x r) & Sf, zero outside the rotating zones
    const MRFZoneListDF& MRF = mesh_.lookupObject<IOMRFZoneListDF>("MRFProperties");
    const surfaceScalarField Vf(MRF.frameFlux());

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

    // state of the cell on one side of a face
    struct CellState
    {
        scalar rho, E, gamma, e0, c, mu, alpha, p, T, Cv;
        vector m, U;
    };
    auto cellState = [&](label cellI) {
        return CellState {
            rho_[cellI], rhoE_[cellI], gamma[cellI], e0[cellI], c[cellI], muEff[cellI], alphaEff[cellI], p_[cellI], T[cellI], Cv[cellI], rhoU_[cellI], U_[cellI]};
    };

    // add sign*blk (the derivative of the face flux of the row cell wrt the
    // conservative variables of the column cell) to the matrix.
    // rowLocal: local row cell, rowCell/colCell: global cell indices (NK),
    // colAdj: the nVars_ global adjoint indices of the column cell, colS:
    // the state of the column cell
    auto addBlock = [&](
                        label rowLocal,
                        label rowCell,
                        label colCell,
                        const label* colAdj,
                        const CellState& colS,
                        const JacBlock& blk,
                        scalar sign) {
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
            zeroBlock(M);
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

    // viscous flux Jacobian of one cell (HiSA jacobianViscous/laplacian):
    // D = d(cMu*U, cAlpha*e)/dW
    auto viscousBlock = [](const CellState& s, scalar cMu, scalar cAlpha, JacBlock& D) {
        zeroBlock(D);
        for (label i = 0; i < 3; i++)
        {
            D[1 + i][0] = -cMu * s.U[i] / s.rho;
            D[1 + i][1 + i] = cMu / s.rho;
            D[4][1 + i] = -cAlpha * s.U[i] / s.rho;
        }
        D[4][0] = cAlpha * (-s.E / sqr(s.rho) + magSqr(s.U) / s.rho);
        D[4][4] = cAlpha / s.rho;
    };

    // derivatives of the face flux F_f (out of the owner cell) wrt the owner
    // (P) and neighbour (N) states. vf is the MRF frame volume flux: the
    // relative flux F - vf*W subtracts vf from the diagonal
    auto faceJacobian = [&](
                            scalar wf, const vector& S, scalar magS, scalar vf, scalar dCoeff, scalar eps, const CellState& sP, const CellState& sN, JacBlock& dFdWP, JacBlock& dFdWN) {
        JacBlock AP, AN;
        eulerFluxJacobian(sP.rho, sP.m, sP.E, sP.gamma, sP.e0, S, AP);
        eulerFluxJacobian(sN.rho, sN.m, sN.E, sN.gamma, sN.e0, S, AN);

        // scalar dissipation with the face spectral radius
        const vector Uf = wf * sP.U + (1.0 - wf) * sN.U;
        const scalar cf = jst_zeta * (wf * sP.c + (1.0 - wf) * sN.c);
        const scalar diss = eps * (cf + mag((Uf & S) - vf) / magS) * magS;

        // The energy difference in the JST flux is delta(rhoE + p).
        // Differentiate pressure in the conservative variables on each side.
        auto pressureGradient = [](const CellState& s, scalar(&dp)[5]) {
            const scalar gm1 = s.gamma - 1.0;
            dp[0] = gm1 * (0.5 * magSqr(s.U) - s.e0);
            for (label j = 0; j < 3; j++)
            {
                dp[1 + j] = -gm1 * s.U[j];
            }
            dp[4] = gm1;
        };
        scalar dpP[5], dpN[5];
        pressureGradient(sP, dpP);
        pressureGradient(sN, dpN);
        for (label k = 0; k < 5; k++)
        {
            for (label l = 0; l < 5; l++)
            {
                dFdWP[k][l] = wf * AP[k][l];
                dFdWN[k][l] = (1.0 - wf) * AN[k][l];
            }
            dFdWP[k][k] += diss - wf * vf;
            dFdWN[k][k] -= diss + (1.0 - wf) * vf;
        }
        for (label l = 0; l < 5; l++)
        {
            dFdWP[4][l] += diss * dpP[l];
            dFdWN[4][l] -= diss * dpN[l];
        }

        // low Mach number preconditioned dissipation
        if (jst_zeta < 1.0)
        {
            const scalar c2 = sqr(cf / jst_zeta);
            const scalar gm1 = wf * sP.gamma + (1.0 - wf) * sN.gamma - 1.0;
            const scalar e0f = wf * sP.e0 + (1.0 - wf) * sN.e0;
            const scalar q2 = magSqr(Uf);
            const scalar fMr = 1.0 / min(max(q2 / c2, sqr(jst_zeta)), 1.0) - 1.0;
            const scalar r[5] = {gm1 * (0.5 * q2 - e0f), -gm1 * Uf.x(), -gm1 * Uf.y(), -gm1 * Uf.z(), gm1};
            const scalar sv[5] = {
                1.0 / c2, Uf.x() / c2, Uf.y() / c2, Uf.z() / c2, (e0f + 0.5 * q2) / c2 + 1.0 / gm1};
            for (label k = 0; k < 5; k++)
            {
                for (label l = 0; l < 5; l++)
                {
                    // Chain the face pressure projection through each cell's rhoH jump.
                    const scalar scale = diss * fMr * sv[k] / (1.0 + gm1);
                    dFdWP[k][l] += scale * (r[l] + gm1 * dpP[l]);
                    dFdWN[k][l] -= scale * (r[l] + gm1 * dpN[l]);
                }
            }
        }

        if (!inviscid)
        {
            const scalar cMu = (wf * sP.mu + (1.0 - wf) * sN.mu) * magS * dCoeff;
            const scalar cAlpha = (wf * sP.alpha + (1.0 - wf) * sN.alpha) * magS * dCoeff;
            JacBlock DP, DN;
            viscousBlock(sP, cMu, cAlpha, DP);
            viscousBlock(sN, cMu, cAlpha, DN);
            for (label k = 0; k < 5; k++)
            {
                for (label l = 0; l < 5; l++)
                {
                    dFdWP[k][l] += DP[k][l];
                    dFdWN[k][l] -= DN[k][l];
                }
            }
        }
    };

    // JST dissipation coefficient with the lumped 4th order term, plus the
    // weight dissipation of the residual
    const surfaceScalarField epsW(daResidual_.calcJSTWeightDissipation());
    auto dissCoeff = [&](scalar sensorf, scalar epsWf) {
        return jst_k2 * sensorf + epsWf + jst_sigma * jst_k4;
    };

    // --- interior faces
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    forAll(owner, faceI)
    {
        const label P = owner[faceI];
        const label N = neighbour[faceI];
        const CellState sP = cellState(P);
        const CellState sN = cellState(N);

        JacBlock dFdWP, dFdWN;
        faceJacobian(
            wC[faceI], Sf[faceI], magSf[faceI], Vf[faceI], deltaCoeffs[faceI], dissCoeff(sensor[faceI], epsW[faceI]), sP, sN, dFdWP, dFdWN);

        // F_f leaves P and enters N
        const label gP = globalCells_.toGlobal(P);
        const label gN = globalCells_.toGlobal(N);
        const label* adjP = &adjIdx_[nVars_ * P];
        const label* adjN = &adjIdx_[nVars_ * N];
        addBlock(P, gP, gP, adjP, sP, dFdWP, 1.0);
        addBlock(P, gP, gN, adjN, sN, dFdWN, 1.0);
        addBlock(N, gN, gP, adjP, sP, dFdWP, -1.0);
        addBlock(N, gN, gN, adjN, sN, dFdWN, -1.0);
    }

    // --- boundary faces
    forAll(mesh_.boundary(), patchI)
    {
        const fvPatch& patch = mesh_.boundary()[patchI];
        const labelUList& faceCells = patch.faceCells();

        if (isA<emptyFvPatch>(patch) || patch.size() == 0)
        {
            continue;
        }

        const scalarField& wP = w.boundaryField()[patchI];
        const vectorField& SfP = Sf.boundaryField()[patchI];
        const scalarField& magSfP = magSf.boundaryField()[patchI];

        if (patch.coupled())
        {
            // coupled faces (processor, cyclic) are treated as interior
            // faces. Only the row of the local cell is added here
            const scalarField rhoN(rho_.boundaryField()[patchI].patchNeighbourField());
            const vectorField mN(rhoU_.boundaryField()[patchI].patchNeighbourField());
            const scalarField EN(rhoE_.boundaryField()[patchI].patchNeighbourField());
            const scalarField gN(gamma.boundaryField()[patchI].patchNeighbourField());
            const scalarField e0N(e0.boundaryField()[patchI].patchNeighbourField());
            const vectorField UN(U_.boundaryField()[patchI].patchNeighbourField());
            const scalarField cN(c.boundaryField()[patchI].patchNeighbourField());
            const scalarField muN(muEff.boundaryField()[patchI].patchNeighbourField());
            const scalarField alphaN(alphaEff.boundaryField()[patchI].patchNeighbourField());
            const scalarField pN(p_.boundaryField()[patchI].patchNeighbourField());
            const scalarField TN(T.boundaryField()[patchI].patchNeighbourField());
            const scalarField CvN(Cv.boundaryField()[patchI].patchNeighbourField());
            const scalarField& dCoeffP = deltaCoeffs.boundaryField()[patchI];
            const scalarField& sensorP = sensor.boundaryField()[patchI];
            const scalarField& epsWP = epsW.boundaryField()[patchI];

            // rotational cyclic: patchNeighbourField rotates the neighbour
            // vectors by Tc (forwardT), so the momentum columns of the
            // neighbour block are chained with d(Tc & m_N)/dm_N = Tc
            tensor Tc = tensor::I;
            if (isA<cyclicFvPatch>(patch) && !refCast<const cyclicFvPatch>(patch).parallel())
            {
                Tc = refCast<const cyclicFvPatch>(patch).forwardT()[0];
            }

            forAll(faceCells, faceI)
            {
                const label P = faceCells[faceI];
                const CellState sP = cellState(P);
                const CellState sN {
                    rhoN[faceI], EN[faceI], gN[faceI], e0N[faceI], cN[faceI], muN[faceI], alphaN[faceI], pN[faceI], TN[faceI], CvN[faceI], mN[faceI], UN[faceI]};

                JacBlock dFdWP, dFdWN;
                faceJacobian(
                    wC.boundaryField()[patchI][faceI], SfP[faceI], magSfP[faceI], Vf.boundaryField()[patchI][faceI], dCoeffP[faceI], dissCoeff(sensorP[faceI], epsWP[faceI]), sP, sN, dFdWP, dFdWN);

                // neighbour block wrt the unrotated neighbour states, and the
                // unrotated neighbour state for the adjoint dW/dW_prim
                JacBlock dFdWNRaw;
                for (label k = 0; k < 5; k++)
                {
                    dFdWNRaw[k][0] = dFdWN[k][0];
                    dFdWNRaw[k][4] = dFdWN[k][4];
                    for (label j = 0; j < 3; j++)
                    {
                        dFdWNRaw[k][1 + j] = 0.0;
                        for (label i = 0; i < 3; i++)
                        {
                            dFdWNRaw[k][1 + j] += dFdWN[k][1 + i] * Tc[3 * i + j];
                        }
                    }
                }
                CellState sNRaw = sN;
                sNRaw.m = Tc.T() & sN.m;
                sNRaw.U = Tc.T() & sN.U;

                const label gP = globalCells_.toGlobal(P);
                addBlock(P, gP, gP, &adjIdx_[nVars_ * P], sP, dFdWP, 1.0);
                addBlock(
                    P, gP, nbrGlobalCells_[patchI][faceI], &nbrAdjIdx_[patchI][nVars_ * faceI], sNRaw, dFdWNRaw, 1.0);
            }
        }
        else
        {
            // physical boundaries (HiSA laxFriedrichs::boundaryJacobian and
            // laplacian::boundaryJacobian): the boundary flux depends on the
            // cell state through the BCs, d(p,U,T)_b/d(p,U,T)_P =
            // valueInternalCoeffs (inviscid) and gradientInternalCoeffs
            // (viscous). The BC coefficients were updated by the last
            // residual evaluation at the base state. The JST residual has no
            // dissipation through physical boundaries
            const scalarField& rhoB = rho_.boundaryField()[patchI];
            const vectorField& UB = U_.boundaryField()[patchI];
            const scalarField& pB = p_.boundaryField()[patchI];
            const scalarField& TB = T.boundaryField()[patchI];
            const scalarField& rhoEB = rhoE_.boundaryField()[patchI];
            const scalarField& cvB = Cv.boundaryField()[patchI];
            const scalarField& muB = muEff.boundaryField()[patchI];
            const scalarField& alphaB = alphaEff.boundaryField()[patchI];

            const scalarField vicP(p_.boundaryField()[patchI].valueInternalCoeffs(wP));
            const vectorField vicU(U_.boundaryField()[patchI].valueInternalCoeffs(wP));
            const scalarField vicT(T.boundaryField()[patchI].valueInternalCoeffs(wP));
            const vectorField gicU(U_.boundaryField()[patchI].gradientInternalCoeffs());
            const scalarField gicT(T.boundaryField()[patchI].gradientInternalCoeffs());

            forAll(faceCells, faceI)
            {
                const label P = faceCells[faceI];
                const vector& S = SfP[faceI];
                const scalar Un = UB[faceI] & S;
                // relative normal velocity in the MRF zones (zero on rotating walls)
                const scalar UnR = Un - Vf.boundaryField()[patchI][faceI];

                // dF/d(p, Ux, Uy, Uz, T) at the boundary face (perfect gas)
                JacBlock dFdPrim;
                zeroBlock(dFdPrim);
                const scalar rb = rhoB[faceI];
                const vector& ub = UB[faceI];
                const scalar pb = pB[faceI];
                const scalar tb = TB[faceI];
                const scalar Eb = rhoEB[faceI];
                // continuity
                dFdPrim[0][0] = rb / pb * UnR;
                for (label j = 0; j < 3; j++)
                {
                    dFdPrim[0][1 + j] = rb * S[j];
                }
                dFdPrim[0][4] = -rb / tb * UnR;
                // momentum
                for (label i = 0; i < 3; i++)
                {
                    dFdPrim[1 + i][0] = rb / pb * ub[i] * UnR + S[i];
                    for (label j = 0; j < 3; j++)
                    {
                        dFdPrim[1 + i][1 + j] = rb * ub[i] * S[j];
                    }
                    dFdPrim[1 + i][1 + i] += rb * UnR;
                    dFdPrim[1 + i][4] = -rb / tb * ub[i] * UnR;
                }
                // energy, rhoE*UnR + p*Un
                dFdPrim[4][0] = Eb / pb * UnR + Un;
                for (label j = 0; j < 3; j++)
                {
                    dFdPrim[4][1 + j] = S[j] * (Eb + pb) + rb * UnR * ub[j];
                }
                dFdPrim[4][4] = UnR * (rb * cvB[faceI] - Eb / tb);

                // chain rule through the BCs
                const scalar vic[5] = {
                    vicP[faceI],
                    vicU[faceI].x(),
                    vicU[faceI].y(),
                    vicU[faceI].z(),
                    vicT[faceI]};
                JacBlock dFdPrimInt;
                for (label k = 0; k < 5; k++)
                {
                    for (label m = 0; m < 5; m++)
                    {
                        dFdPrimInt[k][m] = dFdPrim[k][m] * vic[m];
                    }
                }
                if (!inviscid)
                {
                    for (label i = 0; i < 3; i++)
                    {
                        dFdPrimInt[1 + i][1 + i] -= muB[faceI] * magSfP[faceI] * gicU[faceI][i];
                    }
                    dFdPrimInt[4][4] -= alphaB[faceI] * cvB[faceI] * magSfP[faceI] * gicT[faceI];
                }

                // d(p, U, T)_P/dW_P at the cell
                const scalar rI = rho_[P];
                const vector uI = rhoU_[P] / rI;
                const scalar EI = rhoE_[P];
                const scalar gm1 = gamma[P] - 1.0;
                const scalar cvI = Cv[P];
                const scalar q2 = magSqr(uI);
                JacBlock dPrimdW;
                zeroBlock(dPrimdW);
                dPrimdW[0][0] = gm1 * (0.5 * q2 - e0[P]);
                for (label j = 0; j < 3; j++)
                {
                    dPrimdW[0][1 + j] = -gm1 * uI[j];
                    dPrimdW[1 + j][0] = -uI[j] / rI;
                    dPrimdW[1 + j][1 + j] = 1.0 / rI;
                    dPrimdW[4][1 + j] = -uI[j] / (cvI * rI);
                }
                dPrimdW[0][4] = gm1;
                dPrimdW[4][0] = -(EI / rI - q2) / (cvI * rI);
                dPrimdW[4][4] = 1.0 / (cvI * rI);

                // dF/dW_P = dF/dPrim_P*dPrim/dW
                JacBlock dFdWP;
                for (label k = 0; k < 5; k++)
                {
                    for (label l = 0; l < 5; l++)
                    {
                        scalar val = 0.0;
                        for (label m = 0; m < 5; m++)
                        {
                            val += dFdPrimInt[k][m] * dPrimdW[m][l];
                        }
                        dFdWP[k][l] = val;
                    }
                }

                const label gP = globalCells_.toGlobal(P);
                addBlock(P, gP, gP, &adjIdx_[nVars_ * P], cellState(P), dFdWP, 1.0);
            }
        }
    }

    // --- MRF: the momentum source V*(Omega x rhoU) of the rotating zones
    forAll(MRF, zoneI)
    {
        const MRFZoneDF& zone = MRF[zoneI];
        if (zone.cellZoneID() < 0)
        {
            continue;
        }
        // d(Omega x rhoU)/d(rhoU)
        const vector omega = zone.Omega();
        JacBlock rotation;
        zeroBlock(rotation);
        rotation[1][2] = -omega.z();
        rotation[1][3] = omega.y();
        rotation[2][1] = omega.z();
        rotation[2][3] = -omega.x();
        rotation[3][1] = -omega.y();
        rotation[3][2] = omega.x();
        for (const label P : mesh_.cellZones()[zone.cellZoneID()])
        {
            const label gP = globalCells_.toGlobal(P);
            addBlock(P, gP, gP, &adjIdx_[nVars_ * P], cellState(P), rotation, V[P]);
        }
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
            addTurb(cellI, cellI, D[cellI]);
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
        return max(0.5 * CFL0, 1e-3 * nkCFL0_);
    }
}

void DANewtonKrylov::printConvergenceInfo(
    const word& solverType,
    const label iterI,
    const scalar stepSize,
    const scalar linRes,
    const scalar linRelTol,
    const scalar totalResNorm)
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
    auto column = [&](const std::string& heading, const std::string& value) {
        if (headings.tellp() > 0)
        {
            headings << "  ";
            values << "  ";
        }
        const auto width = static_cast<int>(std::max(heading.size(), value.size()));
        headings << std::setw(width) << heading;
        values << std::setw(width) << value;
    };

    column("Iter", std::to_string(iterI));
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
    Info << headings.str().c_str() << nl << values.str().c_str() << endl;

    if (iterCallback_)
    {
        iterCallback_(iterI);
    }

    Info << endl;
}

bool DANewtonKrylov::solveANK(const scalar resNormRef, label& iter, const bool warmStart)
{
    /*
    Description:
        Approximate Newton-Krylov solver, Yildirim et al. 2019 Algorithm 3
        and ADflow's ANKStep. If turbDecoupledIters > 0, the iterations are
        turbulence decoupled at first: the flow variables are updated with
        the turbulence frozen, then the turbulence variables with the flow
        frozen (solveTurbStep). After turbDecoupledIters iterations, or once
        the relative residual is <= turbDecoupledTol (e.g., at once for a warm
        start near convergence), the turbulence is fully coupled for the rest
        of the solve. Return true if the final iterate is suitable for NK.
    */

    Info << nl << "********* Solving the flow using the approximate "
         << "Newton-Krylov (ANK) solver *********" << nl << endl;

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
    CFL_ = warmStart ? min(lastConvergedANKCFL_, ankCFLLimit_) : ankCFL0_;
    if (warmStart)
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
    List<PetscReal> linResHist(ankKSP_.GMRESMaxIters + 1, 0.0);

    // turbulence decoupled until the one-way switch to the coupled update below
    bool decoupled = nTurb_ > 0 && ankTurbDecoupledIters_ > 0;

    const label iterStart = iter;
    if (iterStart == 0)
    {
        this->printConvergenceInfo("Init", iter, 0.0, 0.0, ankKSP_.GMRESRelTol, resNorm);
    }

    for (label iterI = iterStart + 1; iterI <= iterStart + ankMaxIters_; iterI++)
    {
        // freeze the BC flux at the base state (the last evaluation), and
        // recompute the base residuals with it
        this->freezeBCFlux();
        this->calcResidualVec(wVec0_, rVec0_);

        // residual scaling at the current base state
        this->updateResScale();
        this->getResidualVec(rVec0_);
        VecNorm(rVec0_, NORM_2, &resNorm);

        if (resNorm <= ankRelTol_ * resNormRef)
        {
            // Only NK needs a handoff floor. For ANK-only solves keep the CFL
            // actually used at convergence so the next design can resume it.
            if (nkDict_.getOrDefault<label>("active", 0))
            {
                CFL_ = max(CFL_, min(ankCFLLimit_, CFLMinBase * Foam::pow(resNormRef / max(resNorm, VSMALL), ankCFLExponent_)));
            }
            Info << "ANK: relative tolerance " << resNorm / resNormRef
                 << " <= relTol " << ankRelTol_ << ". ANK completed!" << endl;
            break;
        }

        iter = iterI;

        // --- one-way switch to the turbulence coupled update after
        // turbDecoupledIters iterations or below turbDecoupledTol (total residual)
        if (decoupled && (iterI - iterStart > ankTurbDecoupledIters_ || resNorm <= ankTurbDecoupledTol_ * resNormRef))
        {
            decoupled = false;
            Info << "ANK: switching to the turbulence coupled update at relative residual "
                 << resNorm / resNormRef << endl;
        }

        // --- adaptive PC lagging
        const bool updatePC =
            (iterPC % ankJacobianLag_ == 0)
            || (resNorm / resNormPC < ankPCUpdateTol_);

        if (updatePC)
        {
            // SER minimum CFL
            CFLMin = min(ankCFLLimit_, CFLMinBase * Foam::pow(resNormRef / resNorm, ankCFLExponent_));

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
                        ankCFLLimit_),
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
            this->createKSP(ankKSP_);
            iterPC = 0;
        }
        else
        {
            // update the time step terms of the matrix-free operator
            this->setdTInv(true);
        }

        // --- linear solve with the approximate residual R_1 (frozen shock
        // sensor at the base state), or R_0 below secondOrdSwitchTol
        useApproxRes_ = (resNorm > ankSecondOrdSwitchTol_ * resNormRef);
        if (useApproxRes_)
        {
            frozenSensor_.reset(new surfaceScalarField(daResidual_.calcJSTShockSensor()));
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
        word solverType = "ANK";
        if (decoupled)
        {
            this->solveTurbStep();
            solverType = "DANK";
        }

        VecCopy(wVec1_, wVec0_);
        VecCopy(rVec1_, rVec0_);
        VecNorm(rVec0_, NORM_2, &resNorm);

        this->printConvergenceInfo(updatePC ? "*" + solverType : solverType, iterI, lambda, linRes, ankKSP_.GMRESRelTol, resNorm);

        // --- update the PC in the next iteration if the linear solve failed
        // with a lagged PC or the step was rejected
        if ((linRes >= ankKSP_.GMRESRelTol && linResOld <= ankKSP_.GMRESRelTol) || lambda == 0)
        {
            iterPC = -1;
        }
        linResOld = linRes;

        // if the linear solve failed badly, lower the minimum CFL
        if (linRes > ankLinResMax_)
        {
            CFLMinBase = ankCFLCutback_ * CFL_ * Foam::pow(resNorm / resNormRef, ankCFLExponent_);
            iterPC = -1;
            lambda = 0.0;
        }

        iterPC++;
    }

    const scalar relativeNorm = resNorm / resNormRef;
    const bool converged = (resNorm <= ankRelTol_ * resNormRef);
    if (!converged)
    {
        Info << "ANK: relative tolerance " << relativeNorm
             << " > relTol " << ankRelTol_ << " after " << ankMaxIters_
             << " iterations. ANK not converged!" << endl;
    }

    useCTS_ = false;
    // Only the handoff uses the relaxed tolerance after ANK exhausts its budget.
    const scalar factor = ankDict_.getOrDefault<scalar>("handoffTolFactor", 10.0);
    return std::isfinite(relativeNorm) && (converged || relativeNorm <= ankRelTol_ * factor);
}

void DANewtonKrylov::solveNK(
    const scalar resNormRef,
    label& iter)
{
    /*
    Description:
        Newton-Krylov solver with the exact residual, PC updated every
        PCLag iterations and the CFL ramped up to CFLMax
    */

    Info << nl << "********* Solving the flow using the Newton-Krylov (NK) "
         << "solver *********" << nl << endl;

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

    List<PetscReal> linResHist(nkKSP_.GMRESMaxIters + 1, 0.0);

    const label iterStart = iter;
    if (iterStart == 0)
    {
        this->printConvergenceInfo("Init", iter, 0.0, 0.0, nkKSP_.GMRESRelTol, resNorm);
    }

    for (label iterI = iterStart + 1; iterI <= iterStart + nkMaxIters_; iterI++)
    {
        // residual scaling at the current base state
        this->updateResScale();
        this->getResidualVec(rVec0_);
        VecNorm(rVec0_, NORM_2, &resNorm);

        if (resNorm < nkAbsTol_)
        {
            Info << "NK: absolute tolerance " << resNorm << " < absTol "
                 << nkAbsTol_ << ". NK completed!" << endl;
            break;
        }
        if (resNorm / resNormRef < nkRelTol_)
        {
            Info << "NK: relative tolerance " << resNorm / resNormRef
                 << " < relTol " << nkRelTol_ << ". NK completed!" << endl;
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
            this->createKSP(nkKSP_);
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

        this->printConvergenceInfo(updatePC ? "*NK" : "NK", iterI, stepSize, linRes, nkKSP_.GMRESRelTol, resNorm);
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
        resNormRef: the reference residual norm for relTol. If <= 0, the
        residual norm of the current fields is used and returned. This
        allows to keep the reference of the first (cold start) primal
        solution for the later warm starts in optimization

        relResNorm: the final residual norm relative to resNormRef

    Return:
        the number of nonlinear iterations across all active stages
    */

    const dictionary& rhoJST = daOption_.getAllOptions().subDict("rhoJST");
    const bool nkActive = rhoJST.subDict("NK").getOrDefault<label>("active", 0);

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
        lastConvergedANKCFL_ = 0.0;
        Info << "A double exclamation mark before LinRes indicates a missed GMRES relative tolerance." << endl;
    }
    Info << "DANewtonKrylov: initial residual norm " << resNormInit
         << ", reference residual norm " << resNormRef << endl;

    label iter = 0;

    // NK inherits the final ANK state and CFL when the handoff criteria are met.
    const bool resumeANK = !firstPrimal && !nkActive && lastConvergedANKCFL_ > 0;
    const bool readyForNK = this->solveANK(resNormRef, iter, resumeANK);
    if (nkActive && !readyForNK)
    {
        Info << "NK skipped because the ANK state did not meet the handoff criteria" << endl;
    }
    else if (nkActive)
    {
        this->solveNK(resNormRef, iter);
    }

    // make sure the solver variables are at the final state
    this->calcResidualVec(wVec0_, rVec0_);
    this->updateResScale();
    this->getResidualVec(rVec0_);
    scalar resNorm = 0.0;
    VecNorm(rVec0_, NORM_2, &resNorm);
    relResNorm = resNorm / resNormRef;

    if (!nkActive && relResNorm <= ankRelTol_)
    {
        lastConvergedANKCFL_ = CFL_;
    }

    // free the PETSc objects (PC matrix, its factorization, KSP, and vectors)
    // because they are not needed after the primal solution
    this->destroyPETScObjects();

    return iter;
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
