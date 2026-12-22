/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Child class for DARhoJSTFoam: a density-based, compressible
        RANS solver with the JST scheme.

        - primal: run the modes ANKD, ANK, ANKE, and NK in order. ANK, ANKE, and NK
          solve the flow and turbulence equations fully coupled, ANKD decoupled.
        - forward: solve each tangent equation with matrix-free forward AD
          products and the transpose of the adjoint preconditioner.
        - adjoint: the standard DAFoam reverse-mode AD matrix-free adjoint
          with the primitive states U, p, T and the turbulence variables. The
          adjoint preconditioner is the approximate Jacobian of
          DANewtonKrylov (calcdRdWT with isPC = 1), so no coloring is needed

        Options: JST coefficients in rhoJST.jst_coeffs (jst_k2, jst_k4,
        jst_sigma), solver options in rhoJST.NewtonKrylov. ANKD and ANKE are
        disabled by default.

        Unsteady flow and sensitivities

        1. Forward flow solve

        At each physical time step, ANK/NK converges the coupled flow and
        turbulence equations with the previous time levels held fixed.
        The solver starts with BDF1 and then uses BDF2. A restart with
        sufficient history uses BDF2 immediately. The primal solver saves
        the flow history in memory every checkpointInterval steps.

        2. Forward AD (ADF)

        For a given design change, solveForward marches through the converged
        flow states in chronological order. At each step it solves the
        linearized flow equations for the current state sensitivities using
        the design input derivatives and the sensitivities from the previous
        two BDF2 levels. Each function derivative includes both the effect
        of the flow response and the direct effect of the design change.

        3. Discrete adjoint (ADR)

        The adjoint marches backward from the final step. Each flow state
        affects the objective at that step and enters the BDF2 residuals
        at the next two steps. The adjoint solve combines these contributions
        and accumulates the objective gradient with respect to all design
        inputs. The sweep continues through the first step even when the
        objective is averaged over only the final part of the simulation.

        To recover the flow states needed by the adjoint, the primal solver
        restores each checkpoint and recomputes the missing steps forward
        in time. The adjoint then traverses that interval in reverse before
        moving to the preceding interval.

\*---------------------------------------------------------------------------*/

#ifndef DARhoJSTFoam_H
#define DARhoJSTFoam_H

#include "DASolver.H"
#include "addToRunTimeSelectionTable.H"
#include "fvCFD.H"
#include "psiThermo.H"
#include "turbulentFluidThermoModel.H"
#include "DANewtonKrylov.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                    Class DARhoJSTFoam Declaration
\*---------------------------------------------------------------------------*/

class DARhoJSTFoam
    : public DASolver
{

protected:
    /// thermal model
    autoPtr<psiThermo> pThermoPtr_;

    /// velocity field pointer
    autoPtr<volVectorField> UPtr_;

    /// density field pointer
    autoPtr<volScalarField> rhoPtr_;

    /// momentum field pointer
    autoPtr<volVectorField> rhoUPtr_;

    /// total energy field pointer
    autoPtr<volScalarField> rhoEPtr_;

    /// JST mass flux pointer
    autoPtr<surfaceScalarField> phiPtr_;

    /// JST momentum flux pointer
    autoPtr<surfaceVectorField> phiUpPtr_;

    /// JST energy flux pointer
    autoPtr<surfaceScalarField> phiEpPtr_;

    /// wave speed times face area pointer
    autoPtr<surfaceScalarField> amaxSfPtr_;

    /// MRF (rotating zones) pointer
    autoPtr<IOMRFZoneListDF> MRFPtr_;

    /// alpha porosity term
    autoPtr<volScalarField> alphaPorosityPtr_;

    /// fvSource term
    autoPtr<volVectorField> fvSourcePtr_;

    /// fvSource term for the energy equation
    autoPtr<volScalarField> fvSourceEnergyPtr_;

    /// DASource pointer
    autoPtr<DAFvSource> daFvSourcePtr_;

    /// turbulence pointer
    autoPtr<compressible::turbulenceModel> turbulencePtr_;

    /// DATurbulenceModel pointer
    autoPtr<DATurbulenceModel> daTurbulenceModelPtr_;

    /// the ANK/NK primal solver (only created in the original, non-AD, mode)
    autoPtr<DANewtonKrylov> daNewtonKrylovPtr_;

    /// the reference residual norm of DANewtonKrylov, set by the first (cold start) primal solution
    scalar nkResNormRef_ = -1.0;

    /// unsteady (rhoJST.unsteady.active): dual time stepping with BDF2, see solveUnsteady
    label unsteady_ = 0;

    /// unsteady: write the fields every writeInterval time steps (rhoJST.unsteady.writeInterval)
    label writeInterval_ = 1;

    // Checkpoints span the trajectory. Only one replayed interval is resident.
    label checkpointInterval_ = 1;
    List<DANewtonKrylov::Checkpoint> checkpoints_;
    List<scalarList> replay_;
    label replayStart_ = -1;
    // Forward sensitivities must survive across replay intervals.
    scalarList tangentOld_, tangentOldOld_;

    /// run the unsteady primal: one ANK/NK solve of the unsteady residuals per physical time step
    label solveUnsteady();

public:
    TypeName("DARhoJSTFoam");
    // Constructors

    //- Construct from components
    DARhoJSTFoam(
        char* argsAll,
        PyObject* pyOptions);

    //- Destructor
    virtual ~DARhoJSTFoam()
    {
    }

    /// initialize fields and variables
    virtual void initSolver();

    /// solve the primal equations
    virtual label solvePrimal();

    /// Replay the requested interval and return three time levels and the BDF order.
    label getJSTStep(label step, double* levels);

    /// Load the replayed states into the AD solver, retaining earlier tangent seeds.
    void setJSTStep(label step, label order, const double* levels);

    /// Solve the current tangent equation using the primal solver's transposed preconditioner.
    label solveForward(Mat dRdWTPC);

    /// Prepare the steady stability operator and return its local PETSc vector size.
    label setupEigenOperator(const scalar shift, const scalar linearTol);

    /// Apply the physical operator or its shifted inverse to a distributed vector.
    label applyEigenOperator(Vec x, Vec y, const label inverse);

    /// Write primitive perturbations, including patch values, for one real-valued mode component.
    void writeEigenMode(Vec direction, const word& suffix);

    /// Restore the steady solution and release the stability operator.
    void finishEigenOperator();

    /// compute the adjoint preconditioner dRdWTPC from DANewtonKrylov (only isPC = 1 is supported)
    virtual void calcdRdWT(
        const label isPC,
        Mat dRdWT);

    /// no coloring is needed: the adjoint preconditioner comes from DANewtonKrylov
    virtual void runColoring();
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
