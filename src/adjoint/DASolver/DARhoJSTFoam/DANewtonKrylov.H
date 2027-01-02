/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Approximate Newton-Krylov (ANK) and Newton-Krylov (NK) primal solver
        for the density-based JST residuals of DARhoJSTFoam.

        The nonlinear variables are W = (rho, rhoU, rhoE) plus the turbulence
        variables of DAModel (e.g., nuTilda for SA). The residuals are
        computed by DAResidualRhoJSTFoam (flow) and DAModel (turbulence),
        i.e., exactly the residuals used by the adjoint.

        The solver runs four modes in order: ANKD, ANK, ANKE, and NK. A mode
        ends at its maxIters or once the relative residual is <= its exitTol,
        whichever comes first; maxIters 0 skips it. The solver stops in any
        mode at finalRelTol or finalAbsTol.
        ANKD is the turbulence decoupled ANK (Yildirim et al. 2019, ADflow's
        decoupled ANK): each iteration updates the flow variables with the
        turbulence frozen (ANK step with its physicality check and line
        search), then the turbulence variables with the flow frozen (the
        turbulence model's own under-relaxed implicit solve, as in
        DARhoSimpleFoam). ANK is the coupled ANK with the Jacobian-vector
        products of the approximate residual R_1. ANKE (ANK exact) is the
        coupled ANK with the exact Jacobian-vector products of R_0, as in NK. NK is
        always fully coupled. It always follows the previous mode, no matter
        whether that mode ended at its exitTol or maxIters. NK stops if it
        cannot halve its residual within NK_maxItersToHalveRes iterations.

        Both ANK and NK solve pseudo-transient Newton updates

            (V/dTau + dR_m/dW) dW = R_0(W),   W_new = W - alpha*dW

        with PETSc GMRES and a matrix-free (finite difference) Jacobian.
        R_m is the approximate residual R_1 (frozen sensor, lumped
        dissipation) in ANKD and ANK and the exact residual R_0 in ANKE and NK. The
        preconditioner is an approximate Jacobian: the flow blocks from
        DAResidualRhoJSTFoam::calcApproxJacobian (next to the residual, so
        an equation change only touches DAResidualRhoJSTFoam) and the
        fvMatrix coefficients of the turbulence model
        (DATurbulenceModel::getFvMatrixFields).

        The same approximate Jacobian, transformed to the primitive adjoint
        states (p, U, T, turbulence) with DAFoam's state/residual
        normalization and transposed, is the adjoint preconditioner
        (calcAdjointPCMat). So DARhoJSTFoam does not need the coloring-based
        dRdWTPC.

        Options are read from the rhoJST DAOption: the NewtonKrylov
        dict, see readOptions for all options and their defaults.

        Unsteady (rhoJST.unsteady): dual time stepping. advanceTime stores the
        conservative states of the old time levels, and getResidualVec adds the
        physical time term V*(c0*W + c1*W^n + c2*W^(n-1))/dt (BDF1 for the
        first step, then BDF2) to the residuals, so ANK and NK converge the
        unsteady residuals in pseudo time. Its diagonal c0*V/dt is added to the
        preconditioner. The turbulence variables use rho*var.
        Restart: writeOldTime writes W^(n-1) as rho_0, rhoU_0, rhoE_0, <turb>_0
        next to the fields; if the start folder has them, the first step reads
        them and uses BDF2, otherwise BDF1. The time step must be the same.

        NOTE: this class is only compiled in the original (non-AD) mode. The
        primal solution is always computed by the non-AD solver.

\*---------------------------------------------------------------------------*/

#ifndef DANewtonKrylov_H
#define DANewtonKrylov_H

#include <petscksp.h>
#include <functional>
#include "fvCFD.H"
#include "fluidThermo.H"
#include "turbulentFluidThermoModel.H"
#include "globalIndex.H"
#include "DAOption.H"
#include "DAModel.H"
#include "DAIndex.H"
#include "DAResidualRhoJSTFoam.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                    Class DANewtonKrylov Declaration
\*---------------------------------------------------------------------------*/

class DANewtonKrylov
{

    // Private Data Types

    /// GMRES and preconditioner options, same names as in DAFoam
    struct KSPOptions
    {
        scalar GMRESRelTol;
        label GMRESMaxIters;
        label GMRESRestart;
        label ASMOverlap;
        label globalPCIters;
        label localPCIters;
        label PCFillLevel;
        word matOrdering;
    };

private:
    /// Disallow default bitwise copy construct and assignment
    DANewtonKrylov(const DANewtonKrylov&) = delete;
    void operator=(const DANewtonKrylov&) = delete;

    /// fvMesh
    fvMesh& mesh_;

    /// DAOption object
    const DAOption& daOption_;

    /// DAModel object (turbulence residuals)
    DAModel& daModel_;

    /// DAIndex object (adjoint state indexing for the adjoint PC)
    const DAIndex& daIndex_;

    /// the JST residual
    DAResidualRhoJSTFoam& daResidual_;

    /// \name references to the solver variables
    //@{
    fluidThermo& thermo_;
    volScalarField& rho_;
    volVectorField& rhoU_;
    volScalarField& rhoE_;
    volVectorField& U_;
    volScalarField& e_;
    volScalarField& p_;
    const volScalarField& psi_;
    surfaceScalarField& phi_;
    surfaceScalarField& amaxSf_;
    compressible::turbulenceModel& turbulence_;
    //@}

    /// \name residual fields (mass, momentum, energy)
    //@{
    const volScalarField& pRes_;
    const volVectorField& URes_;
    const volScalarField& TRes_;
    //@}

    /// names of the turbulence variables (DAStateInfo modelStates), e.g., nuTilda
    wordList turbNames_;

    /// turbulence variables and their residuals
    UPtrList<volScalarField> turbVars_;
    UPtrList<const volScalarField> turbRes_;

    /// whether the residual fields are per unit volume (listed in normalizeResiduals): flow (p, U, T) and turbulence
    label pResPerVol_, UResPerVol_, TResPerVol_;
    labelList turbResPerVol_;

    /// solver options, read from rhoJST.NewtonKrylov
    const dictionary nkDict_;
    /// maxIters and exitTol of the ANK modes: ANKD, ANK, ANKE
    FixedList<label, 3> ankModeMaxIters_;
    FixedList<scalar, 3> ankModeExitTol_;
    label nkMaxIters_;
    /// CFD convergence tolerances, used by all modes
    scalar finalRelTol_;
    scalar finalAbsTol_;
    /// GMRES and PC options, used by all modes
    KSPOptions kspOpts_;

    /// NK only options
    scalar nkCFLMax_;
    label nkPCLag_;
    /// NK stalls if it needs more iterations than this to halve its residual, 0: never
    label nkMaxItersToHalveRes_;
    /// true if NK stalled in the last solution
    bool nkStalled_ = false;

    /// ANK only options (ANKD, ANK, ANKE)
    scalar ankCFL0_;
    scalar ankCFLMin0_;
    scalar ankCFLMax_;
    scalar ankCFLFactor_;
    scalar ankCFLExponent_;
    scalar ankCFLCutback_;
    scalar ankStepMin_;
    scalar ankConstCFLStep_;
    scalar ankPhysicalLSTol_;
    scalar ankPhysicalLSTolTurb_;
    scalar ankUnsteadyLSTol_;
    scalar ankPCUpdateTol_;
    label ankPCLag_;
    scalar ankLinResMax_;
    scalar ankMachInf_;
    scalar ankCharTimeStepPhi_;

    /// if true (decoupled ANK flow update), getResidualVec sets the turbulence entries to zero
    bool turbFrozen_;

    /// \name unsteady (dual time stepping, rhoJST.unsteady): the physical time term
    /// V*(c0*W + c1*W^n + c2*W^(n-1))/dt is added to the residuals, BDF1 for the first step, then BDF2
    //@{
    bool unsteady_;
    scalar dtPhys_;
    FixedList<scalar, 3> bdfCoeffs_;
    /// number of physical time steps taken (advanceTime calls)
    label nTimeSteps_;
    /// unscaled conservative states (rho, rhoU, rhoE, rho*turbulence) at time n and n-1, nVars_ per cell
    scalarField wOld_, wOldOld_;
    //@}

    /// number of turbulence variables
    const label nTurb_;

    /// number of variables per cell: rho, rhoUx, rhoUy, rhoUz, rhoE + turbulence
    const label nVars_;

    /// number of local cells
    label nCells_;

    /// global cell indexing across processors (PETSc block row index)
    globalIndex globalCells_;

    /// global cell index of the neighbour cells on coupled patches
    List<labelList> nbrGlobalCells_;

    /// global adjoint state indices (DAIndex) of the local cells, nVars_ per cell
    labelList adjIdx_;

    /// global adjoint state indices of the neighbour cells on coupled patches, nVars_ per face
    List<labelList> nbrAdjIdx_;

    /// reference values to scale the variables and residuals (nVars_)
    scalarList WRef_;

    /// Dimensional density and signed velocity bounds shared by ANK and NK.
    FixedList<scalar, 2> rhoBounds_, velocityBounds_;
    scalarField internalEnergyBounds_[2];

    /// current pseudo-time CFL number
    scalar CFL_;

    /// CFL to resume with the last converged ANK-only flow
    scalar lastConvergedANKCFL_ = 0.0;

    /// number of residual evaluations
    label nFuncEvals_;

    /// energy offset e0 = e - Cv*T of each cell
    scalarField e0_;

    /// residual scaling of each cell, 1/sum(amaxSf), frozen at the base state of each iteration
    scalarField resScale_;

    /// if true, calcResiduals computes the approximate residual R_1 with frozenSensor_
    bool useApproxRes_;

    /// shock sensor frozen at the ANK base state
    autoPtr<surfaceScalarField> frozenSensor_;

    /// boundary values of the mass flux phi frozen at the base state, used by the flux-dependent BCs (empty: not frozen)
    List<scalarField> phiBC_;

    /// if true, use the characteristic (VLR) pseudo-time blocks ctsBlocks_
    bool useCTS_;

    /// scaled 5x5 pseudo-time blocks of the flow equations of each cell (row major)
    scalarField ctsBlocks_;

    /// A topology change invalidates all cell-indexed vectors and matrices.
    std::function<bool(label)> iterCallback_;
    bool meshChanged_ = false;
    label iterationLimit_ = labelMax;

    /// \name PETSc objects
    //@{
    Vec wVec0_, wVec1_;
    Vec rVec0_, rVec1_;
    Vec rVecBase_;
    Vec dWVec_;
    Vec dTInv_;
    Mat dRdW_, dRdWPC_;
    KSP ksp_;

    //- Each band transports p upstream and (Ur, Utheta, Uax/T, T) downstream.
    //  Store two small linear maps per face instead of a dense face-pair stencil.
    struct MixingFace
    {
        label cell, band;
        DAResidualRhoJSTFoam::JacBlock gather, scatter;
    };
    List<DynamicList<MixingFace>> mixingFaces_;
    label mixingBands_ = 0;

    /**
     * Assemble the steady primal flow Jacobian with turboMixingPlane coupling.
     * @param addBlock Insert each signed 5x5 flow block into the sparse PC matrix.
     * @post mixingBands_ counts the shared bands and mixingFaces_ stores the
     *     cell-to-band and band-to-flux maps used between global PC sweeps.
     */
    void calcApproxJacobianWithMixingPlane(
        const DAResidualRhoJSTFoam::AddJacBlockFunc& addBlock);

    /**
     * Apply the sparse approximate Jacobian and the cross-row Euler coupling.
     * @param[in] mat PETSc shell matrix with this solver as its context.
     * @param[in] x Scaled state perturbations in local cell order.
     * @param[out] y Scaled residual perturbations including all band contributions.
     * @return Zero on success or a PETSc error code.
     */
    static PetscErrorCode mixingPlaneMatMult(Mat mat, Vec x, Vec y);
    //@}

    /// Real shift in inverse seconds used by the physical stability operator.
    scalar eigenShift_ = 0;

    /// Apply the scaled physical mass matrix (or its inverse), including d(rho*turb)/dt.
    void applyEigenMass(Vec x, Vec y, bool inverse) const;

    /// Centered directional derivative of the exact NK residual plus shift*M.
    static PetscErrorCode eigenMatMult(Mat mat, Vec x, Vec y);

    // Private Member Functions

    /// create the PETSc vectors and matrices used by solve()
    void createPETScObjects();

    /// destroy the PETSc objects of solve() to free their memory
    void destroyPETScObjects();

    /// read the NewtonKrylov options
    void readOptions();

    /// compute the global cell and adjoint state indices of the neighbour cells on coupled patches
    void calcNbrIndices();

    /// compute the reference values WRef_ from the current fields
    void calcWRef();

    /// compute the residuals from the current conservative and turbulence variables (R_1 if useApproxRes_)
    void calcResiduals();

    /// Clear patch update flags for all primitive and turbulence fields used by ANK/NK.
    void resetBoundaryCoeffs();

    /// freeze the boundary mass flux of the last residual evaluation in phiBC_ for the flux-dependent BCs
    void freezeBCFlux();

    /// copy between the solver variables and a scaled PETSc vec: "Var2Vec" or "Vec2Var"
    void setStateVec(Vec wVec, const word option);

    /// unscaled conservative state k (rho, rhoU, rhoE, rho*turbulence) of a cell from the current fields
    scalar cellConsState(const label cellI, const label k) const;

    /// unsteady restart: read the old time level W^(n-1) (rho_0, rhoU_0, rhoE_0, <turb>_0) of the current time
    /// folder into wOld_. Return false (nothing read) if any of these files is missing
    bool readOldTime();

    /// copy the scaled residuals R*V*resScale_/WRef to rVec (plus the physical time term if unsteady)
    void getResidualVec(Vec rVec);

    /// given the scaled states wVec, compute the scaled residuals rVec
    void calcResidualVec(Vec wVec, Vec rVec);

    /// compute resScale_ = 1/sum(amaxSf) from the current amaxSf_
    void updateResScale();

    /// compute the scaled pseudo-time term 1/(2*CFL), plus the turbulence source limit if turbSource
    void setdTInv(const bool turbSource);

    /// compute ctsBlocks_ with the blended VLR preconditioner
    void setCTSBlocks();

    /// assemble the approximate Jacobian: NK scaling + pseudo time in dRdWPC_, or the transposed adjoint PC in adjPCMat
    void calcPCMat(const bool adjointMode, Mat adjPCMat);

    /// create the GMRES KSP with the ASM + ILU preconditioner
    void createKSP(const KSPOptions& opt);

    /// Load shared ANK/NK bounds and evaluate the internal energy at the temperature limits.
    void readStateBounds();

    /// Clamp a scaled nonlinear flow state in place; return true if any cell changed.
    bool boundFlowState(Vec wVec);

    /// ANK physicality check: the max step so that rho and the total energy change by less than physicalLSTol
    scalar physicalityCheck();

    /// decoupled ANK turbulence update at the state wVec1_ with the flow frozen: one implicit solve of the
    /// turbulence model equations (DATurbulenceModel::correct, under-relaxed). On return, wVec1_ and rVec1_
    /// are at the updated state
    void solveTurbStep();

    /// NK backtracking line search, returns the step
    scalar lineSearch();

    /// NK CFL update based on the residual drop and step size
    scalar updateCFL(
        const scalar CFL0,
        const scalar resNorm,
        const scalar resNormOld,
        const scalar stepSize);

    /// run the ANKD, ANK, and ANKE iterations, return true if NK should start
    bool solveANK(const scalar resNormRef, label& iter, const bool warmStart);

    /// run the NK iterations
    void solveNK(const scalar resNormRef, label& iter);

    /// print the convergence information of one nonlinear iteration and call iterCallback_
    void printConvergenceInfo(
        const word& solverType,
        const label iterI,
        const scalar stepSize,
        const scalar linRes,
        const scalar linRelTol,
        const scalar totalResNorm,
        const bool updatePC = false);

public:
    // Constructors

    /// Construct from the DAFoam objects. turbNames: the turbulence state names (DAStateInfo modelStates)
    DANewtonKrylov(
        fvMesh& mesh,
        const DAOption& daOption,
        DAModel& daModel,
        const DAIndex& daIndex,
        DAResidual& daResidual,
        const wordList& turbNames);

    /// Destructor
    ~DANewtonKrylov();

    // Member Functions

    /// The callback returns true on remeshing. Limit the solve to the remaining steady iterations.
    void setIterCallback(std::function<bool(label)> callback, label iterationLimit = labelMax)
    {
        iterCallback_ = callback;
        iterationLimit_ = iterationLimit;
    }

    /// true if NK stalled in the last solution
    bool nkStalled() const
    {
        return nkStalled_;
    }

    /// Run ANK and optionally NK from the current fields.
    /// resNormRef: the reference residual norm for relTol. If <= 0 on input, the residual norm of the current fields is used and returned
    /// relResNorm: the final residual norm relative to resNormRef
    /// Return the number of nonlinear iterations
    label solve(scalar& resNormRef, scalar& relResNorm);

    /// Linearize at the current steady solution, returning the local vector length.
    label setupEigenOperator(scalar shift, scalar linearTol);

    /// Apply L or (L-shift I)^-1. Return zero or the negative GMRES convergence reason.
    label applyEigenOperator(Vec x, Vec y, label inverse);

    /// Restore the base state before converting eigenvectors to physical variables.
    void restoreEigenBase();

    /// Restore the flow and release PETSc objects used for the spectral solve.
    void finishEigenOperator();

    /// Evaluate primitive fields and boundary conditions at base + amplitude*direction.
    void perturbEigenBase(Vec direction, scalar amplitude);

    /// At checkpoint s, advanceTime has already shifted levels for the solve at s+1.
    /// old and oldOld hold Q_s and Q_{s-1} at full precision. The primitive
    /// copies supply AD history. Boundary fluxes preserve inletOutlet choices,
    /// cfl resumes ANK and steps determines the BDF startup order.
    struct Checkpoint
    {
        scalarField old, oldOld;
        List<scalarField> flux;
        scalar cfl;
        label steps;
        scalarList primitive, previous;
    };

    /// Pack the previous conservative level into registered fields for OpenFOAM mapping.
    void exportOldState(PtrList<volScalarField>& fields) const;

    /// Restore the mapped level before advanceTime shifts it into the older BDF2 slot.
    void importOldState(const PtrList<volScalarField>& fields, label completedSteps);

    /// Capture or restore the two conservative levels, boundary flux and ANK history.
    void saveCheckpoint(Checkpoint& cp) const;
    void restoreCheckpoint(const Checkpoint& cp);

    /// Boundary phi used by inletOutlet in the converged solution, see freezeBCFlux.
    const List<scalarField>& phiBC() const
    {
        return phiBC_;
    }

    /// Select the physical time coefficients for a primal or replayed step.
    void setBDFOrder(label order);

    /// unsteady: start a new physical time step of size deltaT from the current fields. The current conservative
    /// states become time level n (the old n becomes n-1). The first step uses BDF1, later steps BDF2
    /// firstStep: true for the first step of a time integration (BDF1, no old time levels from a previous run)
    void advanceTime(const scalar deltaT, const bool firstStep);

    /// unsteady: write the old time level W^(n-1) to the current time folder as rho_0, rhoU_0, rhoE_0, <turb>_0
    /// so that a restart from this folder uses BDF2 from its first step. Call after the step converged
    void writeOldTime() const;

    /// assemble the adjoint preconditioner [dR/dW]^T (DAFoam states and residuals) at the current fields.
    /// The residuals must be computed at the current state first. adjPCMat must be created (MatCreate) but not sized
    void calcAdjointPCMat(Mat adjPCMat);

    /// function for the matrix-free Jacobian (MatMFFDSetFunction): rVec = R(wVec) + V/dTau*(wVec - wVec0)
    static PetscErrorCode FormFunction(void* ctx, Vec wVec, Vec rVec);
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
