/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Child class for DARhoJSTFoam: a steady, density-based, compressible
        RANS solver with the JST scheme.

        - primal: run the modes ANKD, ANK, ANKE, and NK in order. ANK, ANKE, and NK
          solve the flow and turbulence equations fully coupled, ANKD decoupled.
        - forward: solve the steady tangent equation with matrix-free forward AD
          products and the transpose of the adjoint preconditioner.
        - adjoint: the standard DAFoam reverse-mode AD matrix-free adjoint
          with the primitive states U, p, T and the turbulence variables. The
          adjoint preconditioner is the approximate Jacobian of
          DANewtonKrylov (calcdRdWT with isPC = 1), so no coloring is needed

        Options: JST coefficients in rhoJST.jst_coeffs (jst_k2, jst_k4,
        jst_sigma), solver options in rhoJST.NewtonKrylov. ANKD and ANKE are
        disabled by default.

        Unsteady (rhoJST.unsteady.active = True, primal only): dual time
        stepping. All time controls are in rhoJST.unsteady (deltaT, endTime,
        writeInterval in time steps), not in system/controlDict. Each time step
        converges the unsteady residuals (the steady residuals plus the second
        order backward time derivative, BDF1 at the first step) with ANK/NK,
        with finalRelTol relative to the initial residual of that step.
        ddtSchemes must stay steadyState because DANewtonKrylov adds the time
        derivative itself.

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

    /// Solve the steady tangent equation using the primal solver's transposed preconditioner.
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
