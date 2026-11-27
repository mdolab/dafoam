/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Child class for DARhoJSTFoam: a steady, density-based, compressible
        RANS solver with the JST scheme, integrated from rhoJSTFoam.

        - primal: run the active stages in RK4, ANK, NK order. RK4 advances
          the conservative flow and corrects turbulence once per pseudo-step.
          ANK and NK solve the flow and turbulence equations fully coupled.
        - adjoint: the standard DAFoam reverse-mode AD matrix-free adjoint
          with the primitive states U, p, T and the turbulence variables. The
          adjoint preconditioner is the approximate Jacobian of
          DANewtonKrylov (calcdRdWT with isPC = 1), so no coloring is needed

        Options: JST coefficients in rhoJST.jst_coeffs (jst_k2, jst_k4,
        jst_sigma, jst_w0, jst_zeta), stage options in rhoJST.RK4,
        rhoJST.ANK and rhoJST.NK. Only ANK is active by default. See rhoJSTFoam's
        README.md for the formulation.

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
