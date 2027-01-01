/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Child class for DARhoJSTFoam: a density-based solver using
        JST (Jameson-Schmidt-Turkel) scheme. 
        
        DARhoJSTFoam is a reimplementation of ADflow (https://github.com/mdolab/adflow)
        but for OpenFOAM environment with unstructurd meshes. Many of the solution
        strategies, like ANK and NK, are directly taken from ADflow.

        The adjoint states are the primitive variables U, p, T (and the
        turbulence variables of DAModel), while the residuals are those of the
        conservative equations:
            pRes: mass, URes: momentum, TRes: energy
        R(W) = div(F_conv) - viscous terms, per unit volume (multiplied by
        the cell volume unless listed in the normalizeResiduals option).

        Rotating zones (MRF, constant/MRFProperties) use the absolute velocity
        formulation of DARhoSimpleFoam and DATurboFoam: the conservative
        variables are transported by the relative face flux (U_f & Sf) - Vf,
        with the frame volume flux Vf = (Omega x r) & Sf, the energy flux
        keeps the absolute pressure work p*(U_f & Sf), and the momentum
        equation has the source Omega x (rho*U).

        The same residual is used by:
        - the reverse-mode AD adjoint (calcResiduals after
          correctBoundaryConditions and updateIntermediateVariables, which
          compute rho, rhoU, rhoE and their BCs from p, U, T)
        - the ANK/NK primal solver DANewtonKrylov (calcResiduals after
          updatePrimitiveFromConservative, which computes U, e, p, T and
          their BCs from the conservative variables rho, rhoU, rhoE)

        JST coefficients are read from rhoJST.jst_coeffs (defaults in
        brackets): jst_k2 (0.5), jst_k4 (0.02), jst_sigma (6).

\*---------------------------------------------------------------------------*/

#ifndef DAResidualRhoJSTFoam_H
#define DAResidualRhoJSTFoam_H

#include "DAResidual.H"
#include "addToRunTimeSelectionTable.H"
#include "fluidThermo.H"
#include "turbulentFluidThermoModel.H"
#include "DALocalJacobian.H"
#include <functional>

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
      Class DAResidualRhoJSTFoam Declaration
\*---------------------------------------------------------------------------*/

class DAResidualRhoJSTFoam
    : public DAResidual
{

protected:
    /// \name These are state variables and the residuals of the conservative equations
    //@{
    volVectorField& U_;
    volVectorField URes_;

    volScalarField& p_;
    volScalarField pRes_;

    volScalarField& T_;
    volScalarField TRes_;
    //@}

    /// conservative variables
    volScalarField& rho_;
    volVectorField& rhoU_;
    volScalarField& rhoE_;

    /// JST face fluxes of mass, momentum, energy and the wave speed*|S|
    /// (after calcResiduals, phiUp_ and phiEp_ also include the viscous fluxes)
    surfaceScalarField& phi_;
    surfaceVectorField& phiUp_;
    surfaceScalarField& phiEp_;
    surfaceScalarField& amaxSf_;

    /// thermophysical property
    fluidThermo& thermo_;

    /// internal energy (with OpenFOAM's offset e0 = e - Cv*T)
    volScalarField& he_;

    /// compressibility psi = rho/p
    const volScalarField& psi_;

    /// OpenFOAM turbulence model for muEff and alphaEff
    compressible::turbulenceModel& turbulence_;

    /// rotating zones (MRF) from constant/MRFProperties
    const IOMRFZoneListDF& MRF_;

    /// alpha porosity term (1/s), the momentum sink alphaPorosity*rhoU
    volScalarField& alphaPorosity_;

    /// fvSource term (momentum source per unit volume, from DAFvSource)
    volVectorField& fvSource_;

    /// fvSource term for the energy equation (fvSource & U)
    volScalarField& fvSourceEnergy_;

    /// whether to have the fvSource term
    label hasFvSource_ = 0;

    /// whether the flow is inviscid (mu = 0)
    label inviscid_ = 0;

    /// \name JST coefficients from rhoJST.jst_coeffs
    //@{
    scalar jst_k2_;
    scalar jst_k4_;
    scalar jst_sigma_;
    /// bound of |w - 0.5| of the central flux weights (times jst_zeta)
    scalar jst_maxWeightSkew_;
    /// scale the undivided Laplacian of the 4th order dissipation by 6/nFaces
    label jst_normalizeLaplacian_;

    /// weight of the sum in the denominator of the shock switch, 0: TVD switch, 1: standard JST switch
    scalar jst_omega_;
    //@}

    /// Momentum jump at the walls in the 4th order dissipation: zeroGradient, mirror, or extrapolate.
    word wallDissipation_;

    /// Internal JST acoustic scale: MachRef for low-Mach treatment, 1 otherwise.
    scalar jst_zeta_;

    /// Resolved low-Mach reference shared with the ANK pseudo-time preconditioner.
    scalar machRef_ = 0.0;

    /// Use the entropy proxy instead of pressure in the JST switch.
    bool entropySensor_;

    /// small number to avoid dividing by zero in the shock sensor
    dimensionedScalar smallP_;

    /// frozen shock sensor for the approximate (R1) ANK residual, nullptr for the exact residual
    const surfaceScalarField* frozenSensorPtr_ = nullptr;

    /// compact reverse-AD recording of the face fluxes (their local Jacobians)
    DALocalJacobian localJacobian_;

    /// references to the cell (or processor neighbour) values on one side of a face for the JST flux
    struct JSTSide
    {
        const scalar& rho;
        const vector& rhoU;
        const vector& U;
        const scalar& p;
        const scalar& rhoH;
        const scalar& c;
        const scalar& d2Rho;
        const vector& d2RhoU;
        const scalar& d2RhoH;

        void addInputs(DALocalJacobian& localJac) const
        {
            localJac.addInputs(rho, rhoU, U, p, rhoH, c, d2Rho, d2RhoU, d2RhoH);
        }
    };

    /// references to the face values of the low Mach number (Turkel) dissipation preconditioner
    struct LowMachFace
    {
        const scalar& gamma;
        const scalar& c2;
        const scalar& e0;
    };

    /// references to the cell (or processor neighbour or boundary) values on one side of a face for the viscous flux
    struct ViscousSide
    {
        const scalar& muEff;
        const scalar& alphaEff;
        const vector& U;
        const scalar& he;
        const tensor& gradU;
        const vector& gradHe;

        void addInputs(DALocalJacobian& localJac) const
        {
            localJac.addInputs(muEff, alphaEff, U, he, gradU, gradHe);
        }
    };

    /// Return the frame and mesh volume flux for the residual and ANK matrix.
    tmp<surfaceScalarField> frameFlux() const;

    /// compute the JST fluxes phi_, phiUp_, phiEp_ and amaxSf_ from the current fields
    void calcJSTFluxes();

    /// set the momentum jump at the walls for the undivided Laplacian (rhoJST.wallDissipation)
    void setWallMomentumJump(surfaceVectorField& dRhoU) const;

    /// JST fluxes of an internal or coupled face from its owner (P) and neighbour (N) sides
    void calcJSTFaceFlux(
        const scalar& w,
        const scalar& wC,
        const vector& Sf,
        const scalar& magSf,
        const scalar& Vf,
        const JSTSide& P,
        const JSTSide& N,
        const scalar& sensor,
        const LowMachFace& lowMachF,
        scalar& phi,
        vector& phiUp,
        scalar& phiEp);

    /// central fluxes of a non-coupled boundary face from the boundary values (no dissipation)
    void calcJSTBoundaryFlux(
        const vector& Sf,
        const scalar& Vf,
        const scalar& rho,
        const vector& rhoU,
        const vector& U,
        const scalar& p,
        const scalar& rhoH,
        scalar& phi,
        vector& phiUp,
        scalar& phiEp);

    /// subtract the viscous momentum and energy fluxes from phiUp_ and phiEp_
    void subtractViscousFluxes();

    /// subtract the viscous fluxes of an internal or coupled face from phiUp and phiEp
    void subtractViscousFaceFlux(
        const scalar& w,
        const vector& Sf,
        const scalar& magSf,
        const scalar& deltaCoeff,
        const vector& corrVec,
        const ViscousSide& P,
        const ViscousSide& N,
        vector& phiUp,
        scalar& phiEp);

    /// subtract the viscous fluxes of a non-coupled boundary face (boundary values and patch snGrads)
    void subtractViscousBoundaryFlux(
        const vector& Sf,
        const scalar& magSf,
        const ViscousSide& b,
        const vector& snGradU,
        const scalar& snGradHe,
        vector& phiUp,
        scalar& phiEp);

public:
    TypeName("DARhoJSTFoam");

    /// Set only for AD at a replayed time step. Restart history is fixed.
    label bdfOrder = 0;
    scalarField restartHistory;
    /// Boundary phi used by inletOutlet in the converged primal step.
    List<scalarField> phiBC;

    /// Add the physical time derivative after both spatial residuals are assembled.
    /// Reconstruct rho, rhoU, rhoE and rho*q from each primitive time level
    /// so ADF and ADR include the density dependence of the modelStates q.
    /// See DARhoJSTFoam.H for how both AD modes use the flow history.
    void addTimeResidual(const wordList& modelStates);

    /// 5x5 Jacobian block, ordering: rho, rhoUx, rhoUy, rhoUz, rhoE
    typedef scalar JacBlock[5][5];

    /// set all the entries of blk to zero
    void zeroBlock(JacBlock& blk) const
    {
        for (label i = 0; i < 5; i++)
        {
            for (label j = 0; j < 5; j++)
            {
                blk[i][j] = 0.0;
            }
        }
    }

    /// state of the cell on one side of a face, for the approximate Jacobian
    struct CellState
    {
        scalar rho, E, gamma, e0, c, mu, alpha, p, T, Cv;
        vector m, U;
    };

    /// adds sign*blk to the Jacobian, see calcApproxJacobian: (row, col, patchI, faceI, colS, blk, sign)
    typedef std::function<void(label, label, label, label, const CellState&, const JacBlock&, scalar)> AddJacBlockFunc;
    // Constructors

    //- Construct from components
    DAResidualRhoJSTFoam(
        const word modelType,
        const fvMesh& mesh,
        const DAOption& daOption,
        const DAModel& daModel,
        const DAIndex& daIndex);

    //- Destructor
    virtual ~DAResidualRhoJSTFoam()
    {
    }

    // Members

    /// clear the members
    virtual void clear();

    /// compute residual
    virtual void calcResiduals(const dictionary& options);

    /// update rho, rhoU, rhoE and the thermo variables from the primitive states p, U, T
    virtual void updateIntermediateVariables();

    /// update the boundary condition for all the states in the selected solver
    virtual void correctBoundaryConditions();

    /// update U, e, T, p and their BCs, and the boundary values of rho, rhoU, rhoE from the interior conservative variables (used by DANewtonKrylov)
    void updatePrimitiveFromConservative();

    /// Return the relative jump of pressure or the entropy proxy between the two cells of a face, bounded to [0, 1] (mesh refinement indicator).
    tmp<surfaceScalarField> calcJSTShockSensor() const;

    /// Return the face switch that scales the 2nd order dissipation, from the second differences of pressure or the entropy proxy, bounded to [0, 1].
    tmp<surfaceScalarField> calcJSTDissipationSwitch() const;

    /// set the frozen shock sensor for the approximate residual R1 (ANK), nullptr gives the exact residual
    void setFrozenSensor(const surfaceScalarField* sensorPtr)
    {
        frozenSensorPtr_ = sensorPtr;
    }

    /// Receive the boundary flux and owner-cell Jacobians for one face.
    using MixingPlaneJacobianCallback = std::function<void(
        label patchI,
        label faceI,
        const JacBlock& dFdPrim,
        const JacBlock& dPrimdW)>;

    /**
     * Assemble the approximate flow Jacobian d(R*V)/dW for the primal
     * and adjoint preconditioners (non-AD mode only). Keep this consistent
     * with calcResiduals when the flow equations change.
     *
     * @param addBlock Insert a signed 5x5 cell block into the sparse Jacobian.
     * @param mass Add mass times cell volume to each diagonal entry.
     * @param addMixingPlaneJacobian Optional callback invoked for each
     *     non-coupled boundary face. It receives the patch index, patch-local
     *     face index, inviscid flux derivative dFdPrim with respect to the
     *     boundary (p, U, T), and owner-cell derivative dPrimdW of (p, U, T)
     *     with respect to W = (rho, rhoU, rhoE). Both derivatives are 5x5.
     *     The caller selects turboMixingPlane faces and combines derivatives
     *     across the two patches through the band averages. Omit the callback
     *     to assemble only the sparse Jacobian.
     */
    void calcApproxJacobian(
        const AddJacBlockFunc& addBlock,
        const scalar mass = 0.0,
        const MixingPlaneJacobianCallback& addMixingPlaneJacobian = {});

    /// Euler flux Jacobian d(F.S)/dW at the cell state (rho, m, E), used by calcApproxJacobian
    void eulerFluxJacobian(
        const scalar rho,
        const vector& m,
        const scalar E,
        const scalar gamma,
        const scalar e0,
        const vector& S,
        JacBlock& A) const;

    /// low-Mach reference (used by the ANK pseudo-time preconditioner of DANewtonKrylov)
    scalar machRef() const
    {
        return machRef_;
    }
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
