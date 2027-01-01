/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Steady residuals of the density-based JST scheme, see DAResidualRhoJSTFoam.H

\*---------------------------------------------------------------------------*/

#include "DAResidualRhoJSTFoam.H"
#include "scalarIOList.H"
#include "orthogonalSnGrad.H"
#include "emptyFvPatch.H"
#include "cyclicFvPatch.H"
#include "wallFvPatch.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

defineTypeNameAndDebug(DAResidualRhoJSTFoam, 0);
addToRunTimeSelectionTable(DAResidual, DAResidualRhoJSTFoam, dictionary);
// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

DAResidualRhoJSTFoam::DAResidualRhoJSTFoam(
    const word modelType,
    const fvMesh& mesh,
    const DAOption& daOption,
    const DAModel& daModel,
    const DAIndex& daIndex)
    : DAResidual(modelType, mesh, daOption, daModel, daIndex),
      // initialize and register state variables and their residuals, we use macros defined in macroFunctions.H
      setResidualClassMemberVector(U, dimensionSet(1, -2, -2, 0, 0, 0, 0)),
      setResidualClassMemberScalar(p, dimensionSet(1, -3, -1, 0, 0, 0, 0)),
      setResidualClassMemberScalar(T, dimensionSet(1, -1, -3, 0, 0, 0, 0)),
      rho_(mesh.lookupObjectRef<volScalarField>("rho")),
      rhoU_(mesh.lookupObjectRef<volVectorField>("rhoU")),
      rhoE_(mesh.lookupObjectRef<volScalarField>("rhoE")),
      phi_(mesh.lookupObjectRef<surfaceScalarField>("phi")),
      phiUp_(mesh.lookupObjectRef<surfaceVectorField>("phiUp")),
      phiEp_(mesh.lookupObjectRef<surfaceScalarField>("phiEp")),
      amaxSf_(mesh.lookupObjectRef<surfaceScalarField>("amaxSf")),
      thermo_(mesh.thisDb().lookupObjectRef<fluidThermo>("thermophysicalProperties")),
      he_(thermo_.he()),
      psi_(thermo_.psi()),
      turbulence_(mesh.thisDb().lookupObjectRef<compressible::turbulenceModel>("turbulenceProperties")),
      MRF_(mesh.thisDb().lookupObject<IOMRFZoneListDF>("MRFProperties")),
      alphaPorosity_(mesh.lookupObjectRef<volScalarField>("alphaPorosity")),
      fvSource_(mesh.lookupObjectRef<volVectorField>("fvSource")),
      fvSourceEnergy_(mesh.lookupObjectRef<volScalarField>("fvSourceEnergy")),
      smallP_("smallP", dimPressure, 1e-16)
{
    // the flow is inviscid if mu = 0 everywhere
    inviscid_ = 1;
    if (gMax(thermo_.mu()().primitiveField()) > 0.0)
    {
        inviscid_ = 0;
    }

    // fvSource is active if the fvSource dict is set in daOptions
    if (daOption.getAllOptions().subDict("fvSource").toc().size() != 0)
    {
        hasFvSource_ = 1;
    }

    // JST coefficients
    const dictionary& rhoJST = daOption.getAllOptions().subDict("rhoJST");
    const dictionary& coeffs = rhoJST.subDict("jst_coeffs");
    const word sensor = rhoJST.getOrDefault<word>("shockSensor", "pressure");
    if (sensor != "pressure" && sensor != "entropy")
    {
        FatalIOErrorInFunction(rhoJST)
            << "Unknown rhoJST.shockSensor " << sensor << ". Choose pressure or entropy."
            << exit(FatalIOError);
    }
    entropySensor_ = (sensor == "entropy");
    wallDissipation_ = rhoJST.getOrDefault<word>("wallDissipation", "extrapolate");
    if (wallDissipation_ != "zeroGradient" && wallDissipation_ != "mirror" && wallDissipation_ != "extrapolate")
    {
        FatalIOErrorInFunction(rhoJST)
            << "Unknown rhoJST.wallDissipation " << wallDissipation_ << ". Choose zeroGradient, mirror, or extrapolate."
            << exit(FatalIOError);
    }
    const bool lowMach = rhoJST.getOrDefault<label>("lowMach", 0);
    if (lowMach)
    {
        machRef_ = rhoJST.get<scalar>("MachRef");
        if (!(machRef_ > 0 && machRef_ <= 1))
        {
            FatalIOErrorInFunction(rhoJST)
                << "Set rhoJST.MachRef explicitly to a value in (0, 1] when lowMach is enabled."
                << exit(FatalIOError);
        }
        Info << "rhoJST lowMach: MachRef = " << machRef_ << endl;
    }
    jst_k2_ = coeffs.get<scalar>("jst_k2");
    jst_k4_ = coeffs.get<scalar>("jst_k4");
    jst_sigma_ = coeffs.get<scalar>("jst_sigma");
    jst_maxWeightSkew_ = coeffs.getOrDefault<scalar>("jst_maxWeightSkew", 1.0 / 6.0);
    jst_normalizeLaplacian_ = coeffs.getOrDefault<label>("jst_normalizeLaplacian", 1);
    jst_omega_ = coeffs.getOrDefault<scalar>("jst_omega", 0.1);
    if (!(jst_omega_ >= 0 && jst_omega_ <= 1))
    {
        FatalIOErrorInFunction(rhoJST)
            << "Set jst_omega to a value in [0, 1]. Selected: " << jst_omega_
            << exit(FatalIOError);
    }
    jst_zeta_ = lowMach ? machRef_ : scalar(1.0);

    Info << "DAResidualRhoJSTFoam: jst_k2: " << jst_k2_ << ", jst_k4: " << jst_k4_
         << ", shockSensor: " << sensor << ", wallDissipation: " << wallDissipation_ << ", jst_sigma: " << jst_sigma_
         << ", jst_zeta: " << jst_zeta_ << ", jst_maxWeightSkew: " << jst_maxWeightSkew_
         << ", jst_normalizeLaplacian: " << jst_normalizeLaplacian_
         << ", jst_omega: " << jst_omega_
         << ", inviscid: " << inviscid_ << endl;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

void DAResidualRhoJSTFoam::setWallMomentumJump(surfaceVectorField& dRhoU) const
{
    /*
    Description:
        Set the momentum jump at the wall faces that enters the undivided
        Laplacian d2W of the wall cells. The dissipation flux through the wall
        is zero for all options, and the velocity boundary condition does not
        change. Slip walls always use zeroGradient: extrapolating only the
        momentum there disturbs inviscid flows

        zeroGradient: the state behind the wall is the state of the wall cell
        (zero jump). d2W of the wall cell is then a one-sided 1st difference,
        so even a linear velocity profile gives 4th order dissipation at the
        first face off the wall

        mirror: jump to a mirrored state behind the wall, as the halo cells of
        structured solvers. The velocity relative to the wall is odd, while rho
        and rhoH are even, so their jumps stay zero

        extrapolate: continue the momentum slope of the opposite face of the
        wall cell, so the wall-normal part of d2W is zero (the second boundary
        closure of Swanson and Turkel, ICASE Report 87-29). It does not use the
        jump between the first cell and the wall, which is large in the log
        layer (wall functions)

    Input/Output:
        dRhoU: momentum jump W_N - W_P of the faces, zero at the walls on input
    */

    if (wallDissipation_ == "zeroGradient")
    {
        return;
    }

    const fvMesh& mesh = mesh_;
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];
        // slip walls have no boundary layer: they keep the zero jump
        if (!isA<wallFvPatch>(patch) || !U_.boundaryField()[patchI].fixesValue())
        {
            continue;
        }

        vectorField& dRhoUWall = dRhoU.boundaryFieldRef()[patchI];
        if (wallDissipation_ == "mirror")
        {
            const vectorField rhoUP(rhoU_.boundaryField()[patchI].patchInternalField());
            const scalarField rhoP(rho_.boundaryField()[patchI].patchInternalField());
            dRhoUWall = 2.0 * (rhoP * U_.boundaryField()[patchI] - rhoUP);
            continue;
        }

        const labelUList& faceCells = patch.faceCells();
        const vectorField nf(patch.nf());
        forAll(faceCells, faceI)
        {
            const label cellI = faceCells[faceI];
            // the opposite face has the outward normal closest to minus the wall normal
            scalar minCos = 0.0;
            vector jump = vector::zero;
            for (const label cellFaceI : mesh.cells()[cellI])
            {
                const bool isOwner = (mesh.faceOwner()[cellFaceI] == cellI);
                vector n = mesh.faceAreas()[cellFaceI] / (mag(mesh.faceAreas()[cellFaceI]) + VSMALL);
                if (!isOwner)
                {
                    n = -n;
                }
                const scalar cosA = n & nf[faceI];
                if (cosA >= minCos)
                {
                    continue;
                }
                // jump from this cell to its neighbour through the face
                if (cellFaceI < mesh.nInternalFaces())
                {
                    minCos = cosA;
                    jump = isOwner ? dRhoU[cellFaceI] : vector(-dRhoU[cellFaceI]);
                }
                else
                {
                    const label patchJ = mesh.boundaryMesh().whichPatch(cellFaceI);
                    if (mesh.boundary()[patchJ].coupled())
                    {
                        minCos = cosA;
                        jump = dRhoU.boundaryField()[patchJ][cellFaceI - mesh.boundaryMesh()[patchJ].start()];
                    }
                }
            }
            dRhoUWall[faceI] = -jump;
        }
    }
}

void DAResidualRhoJSTFoam::clear()
{
    /*
    Description:
        Clear all members to avoid memory leak because we will initalize
        multiple objects of DAResidual. Here we need to delete all members
        in the parent and child classes
    */
    URes_.clear();
    pRes_.clear();
    TRes_.clear();
}

void DAResidualRhoJSTFoam::calcResiduals(const dictionary& options)
{
    /*
    Description:
        Compute the steady residuals of the conservative equations,
        R(W) = div(F_conv) - viscous terms. The primitive and conservative variables and their
        BCs must be up to date, i.e., call correctBoundaryConditions and
        updateIntermediateVariables (adjoint), or
        updatePrimitiveFromConservative (DANewtonKrylov) first. For the
        turbulence models, nut and alphat must also be updated
        (DAModel::updateIntermediateVariables)

        NOTE: options.isPC is not used because DARhoJSTFoam does not use the
        coloring-based preconditioner. The adjoint preconditioner is the
        approximate Jacobian of DANewtonKrylov

    Output:
        pRes_ (mass), URes_ (momentum), TRes_ (energy), the JST mass flux
        phi_ and wave speed amaxSf_, and the total (JST minus viscous)
        momentum and energy fluxes phiUp_, phiEp_
    */

    // Clear updated() so every BC (e.g., omegaWallFunction) is recomputed from the current states,
    // whichever path calls the residual (ANK/NK, getResiduals, calcdRdWT, AD)
    for (const word& name : mesh_.thisDb().sortedNames<volScalarField>())
    {
        for (auto& pf : mesh_.thisDb().lookupObjectRef<volScalarField>(name).boundaryFieldRef(false))
        {
            pf.setUpdated(false);
        }
    }
    for (const word& name : mesh_.thisDb().sortedNames<volVectorField>())
    {
        for (auto& pf : mesh_.thisDb().lookupObjectRef<volVectorField>(name).boundaryFieldRef(false))
        {
            pf.setUpdated(false);
        }
    }

    // JST fluxes from the current W and BCs
    this->calcJSTFluxes();

    // viscous part: the viscous terms of the momentum and energy equations
    // (rhoCentralFoam), moved to the residual side by subtracting their
    // face fluxes from phiUp_ and phiEp_
    if (!inviscid_)
    {
        this->subtractViscousFluxes();
    }

    // net face flux of each cell (per unit volume)
    pRes_ = fvc::div(phi_);
    URes_ = fvc::div(phiUp_);
    TRes_ = fvc::div(phiEp_);

    // MRF: frame acceleration Omega x (rho*U) of the absolute momentum in
    // the rotating zones (no energy source, it does no work)
    if (MRF_.active())
    {
        URes_ += MRF_.DDt(rho_, U_);
    }

    // porosity: momentum sink alphaPorosity*rho*U, same as fvm::Sp(alphaPorosity, U)
    // of DASimpleFoam. No energy term: the drag of the stationary solid does no
    // work (its dissipation stays in the total energy)
    URes_ += alphaPorosity_ * rhoU_;

    // fvSource: momentum source and its work in the energy equation, same as
    // DARhoSimpleFoam. It is computed by DAFvSource (e.g., actuator disk) if
    // the fvSource dict is set; otherwise the fvSource field is used as is
    // (zero by default, or set as a field input, e.g., for field inversion)
    if (hasFvSource_)
    {
        DAFvSource& daFvSource(const_cast<DAFvSource&>(
            mesh_.thisDb().lookupObject<DAFvSource>("DAFvSource")));
        daFvSource.calcFvSource(fvSource_);
    }
    fvSourceEnergy_ = fvSource_ & U_;
    URes_ -= fvSource_;
    TRes_ -= fvSourceEnergy_;

    // multiply the residuals by the cell volume unless they are listed in normalizeResiduals
    normalizeResiduals(pRes);
    normalizeResiduals(URes);
    normalizeResiduals(TRes);
}

tmp<surfaceScalarField> DAResidualRhoJSTFoam::calcJSTShockSensor() const
{
    /*
    Description:
        JST shock sensor at the faces, nu_f = |s_N - s_P|/(s_P + s_N),
        bounded to [0, 1]. The switch variable s is the pressure p, or the
        entropy proxy p/rho^gamma if rhoJST.shockSensor = entropy. It is the
        mesh refinement indicator (jstSensor). The dissipation uses
        calcJSTDissipationSwitch

    Output:
        the face sensor field (zero dimension, not oriented)
    */

    // Keep the original two-cell face stencil for both sensors. ADflow's
    // viscous JST switch uses p/rho^gamma to detect entropy variations.
    tmp<volScalarField> switchField(p_);
    if (entropySensor_)
    {
        // Nondimensionalize density before raising it to the local gamma.
        const dimensionedScalar rhoUnit("rhoUnit", dimDensity, 1.0);
        switchField = p_ / pow(rho_ / rhoUnit, thermo_.gamma());
    }
    surfaceScalarField sDiff(
        mag(fv::orthogonalSnGrad<scalar>(mesh_).snGrad(switchField())) / mesh_.deltaCoeffs());
    surfaceScalarField sSum(2.0 * linearInterpolate(switchField()));

    tmp<surfaceScalarField> tsensor(
        new surfaceScalarField("sensor", sDiff / (sSum + smallP_)));
    tsensor.ref().setOriented(false);
    tsensor.ref() = min(max(tsensor(), scalar(0)), scalar(1));

    return tsensor;
}

tmp<surfaceScalarField> DAResidualRhoJSTFoam::calcJSTDissipationSwitch() const
{
    /*
    Description:
        Switch nu_f that scales the 2nd order dissipation jst_k2*nu_f in the
        JST fluxes and in the approximate Jacobian. It is the switch of Swanson
        and Turkel (1992) for strong shocks. For a face between the cells P and
        N, and s = p or p/rho^gamma (rhoJST.shockSensor),

            nu_P = |s_N - 2 s_P + s_U|
                 / (omega (s_N + 2 s_P + s_U)
                    + (1 - omega) (|s_N - s_P| + |s_P - s_U|)),

        nu_N is similar, and the face takes max(nu_P, nu_N). It gives the
        standard JST switch for omega = 1 and the TVD switch for omega = 0.
        With jst_k2 = 1/2, the TVD switch gives the dissipation of a first
        order upwind scheme at extrema. s_U is the value on the far side of P
        on the line from N. An unstructured mesh has no such cell in general,
        so we get it from the cell gradient, s_U = s_N - 2 grad(s)_P & d_PN.
        This is exact on uniform hexahedra. The stencil stays within the
        level 2 neighbours that the 4th order dissipation already uses

    Output:
        the face switch field (zero dimension, not oriented)
    */

    // Non-coupled faces have no dissipation flux and keep the zero value
    tmp<surfaceScalarField> tswitch(
        new surfaceScalarField(
            IOobject("sensor", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE),
            mesh_,
            dimensionedScalar(dimless, Zero)));
    surfaceScalarField& faceSwitch = tswitch.ref();
    faceSwitch.setOriented(false);

    tmp<volScalarField> ts(p_);
    if (entropySensor_)
    {
        const dimensionedScalar rhoUnit("rhoUnit", dimDensity, 1.0);
        ts = p_ / pow(rho_ / rhoUnit, thermo_.gamma());
    }
    const volScalarField& s = ts();
    const surfaceScalarField sf(linearInterpolate(s));
    const volVectorField gradS(fvc::grad(sf));

    // switch of the cell with value sP towards the neighbour sN, d points from P to N
    const scalar omega = jst_omega_;
    auto cellSwitch = [&omega](const scalar& sP, const scalar& sN, const vector& gradP, const vector& d) -> scalar {
        scalar sU = sN - 2.0 * (gradP & d);
        sU = max(sU, scalar(0));
        const scalar dN = sN - sP;
        const scalar dU = sP - sU;
        // The last term avoids a zero denominator and ignores very small oscillations in uniform flow
        const scalar den = omega * (sN + 2.0 * sP + sU) + (1.0 - omega) * (mag(dN) + mag(dU)) + 1e-3 * sP;
        const scalar nu = mag(dN - dU) / den;
        return min(nu, scalar(1));
    };

    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();
    const vectorField& C = mesh_.C().primitiveField();
    forAll(owner, faceI)
    {
        const label P = owner[faceI];
        const label N = neighbour[faceI];
        const vector d = C[N] - C[P];
        const scalar nuP = cellSwitch(s[P], s[N], gradS[P], d);
        const scalar nuN = cellSwitch(s[N], s[P], gradS[N], -d);
        faceSwitch[faceI] = max(nuP, nuN);
    }
    forAll(faceSwitch.boundaryField(), patchI)
    {
        fvsPatchScalarField& switchP = faceSwitch.boundaryFieldRef()[patchI];
        if (switchP.coupled())
        {
            const labelUList& faceCells = switchP.patch().faceCells();
            const vectorField dP(switchP.patch().delta());
            const scalarField sN(s.boundaryField()[patchI].patchNeighbourField());
            const vectorField gradN(gradS.boundaryField()[patchI].patchNeighbourField());
            forAll(switchP, faceI)
            {
                const label P = faceCells[faceI];
                const scalar nuP = cellSwitch(s[P], sN[faceI], gradS[P], dP[faceI]);
                const scalar nuN = cellSwitch(sN[faceI], s[P], gradN[faceI], -dP[faceI]);
                switchP[faceI] = max(nuP, nuN);
            }
        }
    }

    return tswitch;
}

tmp<surfaceScalarField> DAResidualRhoJSTFoam::frameFlux() const
{
    // Combine frame and swept-volume fluxes so the existing relative
    // convection, absolute pressure work and wave speeds also apply to ALE.
    auto flux = MRF_.frameFlux();
    if (mesh_.moving())
    {
        flux.ref() += fvc::meshPhi(U_);
    }
    // Time-spectral method: prescribed mesh velocity (DAInputMeshVelocity).
    if (const auto* meshU = mesh_.findObject<surfaceVectorField>("meshVelocity"))
    {
        flux.ref() += *meshU & mesh_.Sf();
    }
    return flux;
}

void DAResidualRhoJSTFoam::calcJSTFluxes()
{
    /*
    Description:
        Compute the JST fluxes phi_, phiUp_, phiEp_ from the current
        conservative variables (rho, rhoU, rhoE) and primitive variables
        (U, p), and the wave speed amaxSf_ used for the local time step of
        DANewtonKrylov (not in the AD modes, which do not use it):
        - central flux with the interpolation weights blended toward 0.5 by
          jst_zeta
        - 2nd/4th order scalar dissipation with the selected shock sensor,
          switched off on non-coupled boundaries
        - low Mach number (Turkel) preconditioned dissipation if jst_zeta < 1
        - approximate residual R1 if frozenSensorPtr_ is set (ANK): frozen
          shock sensor and the 4th order dissipation lumped into the 2nd one

        The fluxes are computed face by face (calcJSTFaceFlux and
        calcJSTBoundaryFlux), so that the reverse AD tape stores only the
        local Jacobian of each face's fluxes
    */

    const fvMesh& mesh = mesh_;
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();
    const surfaceScalarField& w = mesh.weights();
    const surfaceVectorField& Sf = mesh.Sf();
    const surfaceScalarField& magSf = mesh.magSf();

    // speed of sound scaled by jst_zeta, and the total enthalpy density
    // (ADflow uses rhoH in both the central and JST energy fluxes)
    volScalarField rPsi("rPsi", 1.0 / psi_);
    volScalarField c("c", jst_zeta_ * sqrt(thermo_.Cp() / thermo_.Cv() * rPsi));
    const volScalarField rhoH(rhoE_ + p_);

    const surfaceScalarField Vf(frameFlux());

#if !defined(CODI_ADF) && !defined(CODI_ADR)
    // local spectral radius at faces: |U_f & n - Vf/|S|| + zeta*c_f, with the
    // relative velocity in the rotating zones
    surfaceScalarField specR(
        "specR",
        linearInterpolate(c) + mag((linearInterpolate(U_) & Sf) - Vf) / magSf);
    // specR should have no signs
    specR.setOriented(false);

    // wave speed times face area for the local time step
    amaxSf_ = specR * magSf;

    // boundary closure of the wave speed: the acoustic part of a non-coupled
    // boundary face is scaled by r = |sum_b S_f|/sum_b |S_f| of its cell, so
    // the time step of 2D meshes does not depend on the span. This changes
    // only the time step and the residual scaling of DANewtonKrylov, not R
    {
        vectorField bSf(mesh.nCells(), vector::zero);
        scalarField bMagSf(mesh.nCells(), scalar(0));
        forAll(mesh.boundary(), patchI)
        {
            const fvPatch& patch = mesh.boundary()[patchI];
            if (patch.coupled())
            {
                continue;
            }
            const labelUList& faceCells = patch.faceCells();
            const vectorField& SfP = Sf.boundaryField()[patchI];
            forAll(faceCells, faceI)
            {
                bSf[faceCells[faceI]] += SfP[faceI];
                bMagSf[faceCells[faceI]] += mag(SfP[faceI]);
            }
        }

        // amaxSf_b = |U_b & S_f - Vf| + r*c_b*|S_f|
        forAll(mesh.boundary(), patchI)
        {
            const fvPatch& patch = mesh.boundary()[patchI];
            if (patch.coupled())
            {
                continue;
            }
            const labelUList& faceCells = patch.faceCells();
            const vectorField& SfP = Sf.boundaryField()[patchI];
            const vectorField& UP = U_.boundaryField()[patchI];
            const scalarField& cP = c.boundaryField()[patchI];
            const scalarField& VfP = Vf.boundaryField()[patchI];
            scalarField& amaxSfP = amaxSf_.boundaryFieldRef()[patchI];
            forAll(faceCells, faceI)
            {
                const label cellI = faceCells[faceI];
                const scalar r = mag(bSf[cellI]) / max(bMagSf[cellI], scalar(VSMALL));
                amaxSfP[faceI] = mag((UP[faceI] & SfP[faceI]) - VfP[faceI]) + r * cP[faceI] * mag(SfP[faceI]);
            }
        }
    }
#endif

    // central weights wC = 0.5 + clamp(w - 0.5, -maxSkew, maxSkew).
    // The central flux wC*F_P + (1 - wC)*F_N adds the energy-producing term
    // (wC - 0.5)*(W_N - W_P)^T A (W_N - W_P) per face, which the scalar
    // dissipation cannot balance where |w - 0.5| is large (thin warped prism
    // caps, collapsed or terminated layers). Regular faces, 2:1 octree
    // transitions, and growth ratios <= 2 (|w - 0.5| <= 1/6) keep their linear
    // weights. The dissipation is scaled by jst_zeta for low Mach numbers, so
    // the bound is scaled by jst_zeta too
    const bool lowMach = (jst_zeta_ < 1.0);
    const scalar maxSkew = jst_zeta_ * jst_maxWeightSkew_;
    // Materialize the CoDiPack expression for the field-scalar max overload.
    const scalar minSkew = -maxSkew;
    const surfaceScalarField wC("wC", 0.5 + max(min(w - 0.5, maxSkew), minSkew));

    // face values of the low Mach number (Turkel) dissipation preconditioner
    tmp<surfaceScalarField> tgammaF, tc2F, te0F;
    if (lowMach)
    {
        const volScalarField gammaV(thermo_.Cp() / thermo_.Cv());
        tgammaF = linearInterpolate(gammaV);
        tc2F = linearInterpolate(gammaV * rPsi);
        te0F = linearInterpolate(he_ - thermo_.Cv() * thermo_.T());
    }

    // approximate (R1) fluxes for ANK
    const bool approxJST = (frozenSensorPtr_ != nullptr);

    // shock sensor, frozen at the ANK base state for R1
    const surfaceScalarField sensor(
        "sensor",
        approxJST ? *frozenSensorPtr_ : calcJSTDissipationSwitch()());

    // undivided Laplacians d2W of the cells for the 4th order dissipation,
    // zero for R1 (no 4th order dissipation)
    tmp<volScalarField> td2Rho, td2RhoH;
    tmp<volVectorField> td2RhoU;
    if (approxJST)
    {
        td2Rho = volScalarField::New("d2Rho", mesh, dimensionedScalar(rho_.dimensions(), Zero));
        td2RhoU = volVectorField::New("d2RhoU", mesh, dimensionedVector(rhoU_.dimensions(), Zero));
        td2RhoH = volScalarField::New("d2RhoH", mesh, dimensionedScalar(rhoH.dimensions(), Zero));
    }
    else
    {
        // 1st order differences dW = W_N - W_P (orthogonal snGrad without
        // non-orthogonal corrections)
        surfaceScalarField dRho(fv::orthogonalSnGrad<scalar>(mesh).snGrad(rho_) / mesh.deltaCoeffs());
        surfaceVectorField dRhoU(fv::orthogonalSnGrad<vector>(mesh).snGrad(rhoU_) / mesh.deltaCoeffs());
        surfaceScalarField dRhoH(fv::orthogonalSnGrad<scalar>(mesh).snGrad(rhoH) / mesh.deltaCoeffs());

        // JST boundary closure: no dissipation flux through non-coupled
        // patches (walls, far field, symmetry), so they do not contribute to
        // d2W. Coupled (processor) faces are kept so parallel runs match
        // serial ones
        auto zeroNonCoupledBoundary = [](auto& sf) {
            forAll(sf.boundaryField(), patchI)
            {
                if (!sf.boundaryField()[patchI].coupled())
                {
                    sf.boundaryFieldRef()[patchI] = Zero;
                }
            }
        };
        zeroNonCoupledBoundary(dRho);
        zeroNonCoupledBoundary(dRhoU);
        zeroNonCoupledBoundary(dRhoH);
        setWallMomentumJump(dRhoU);

        // undivided Laplacian d2W_P = sum_f (W_N - W_P) of each cell.
        // fvc::div divides by the cell volume, so multiply it back. The
        // processor values are updated for the coupled faces
        // With jst_normalizeLaplacian, d2W_P is scaled by 6/(number of faces of
        // the cell), identity on hexahedra. Otherwise d2W grows with the face
        // count: on the many-faced polyhedra of snappyHexMesh layer terminations
        // (20-100 faces) the 4th order dissipation of the cell and its small
        // neighbours is that many times too large, and far from the lumped
        // approximation R1 used by ANK
        scalarField nbrScale(mesh.nCells(), 1.0);
        if (jst_normalizeLaplacian_)
        {
            forAll(nbrScale, cellI)
            {
                nbrScale[cellI] = 6.0 / mesh.cells()[cellI].size();
            }
        }
        auto undividedLaplacian = [&](const auto& dW, const dimensionSet& dims) {
            auto td2W = fvc::div(dW);
            auto& d2W = td2W.ref();
            d2W.primitiveFieldRef() *= mesh.V().field();
            if (jst_normalizeLaplacian_)
            {
                d2W.primitiveFieldRef() *= nbrScale;
            }
            d2W.dimensions().reset(dims);
            d2W.correctBoundaryConditions();
            return td2W;
        };
        td2Rho = undividedLaplacian(dRho, rho_.dimensions());
        td2RhoU = undividedLaplacian(dRhoU, rhoU_.dimensions());
        td2RhoH = undividedLaplacian(dRhoH, rhoH.dimensions());
    }
    const volScalarField& d2Rho = td2Rho();
    const volVectorField& d2RhoU = td2RhoU();
    const volScalarField& d2RhoH = td2RhoH();

    // values of a cell on one side of a face, and the low Mach face values
    // (zero and unused if jst_zeta = 1)
    auto cellSide = [&](const label cellI) -> JSTSide {
        return {rho_[cellI], rhoU_[cellI], U_[cellI], p_[cellI], rhoH[cellI], c[cellI], d2Rho[cellI], d2RhoU[cellI], d2RhoH[cellI]};
    };
    const scalar zero(0.0);
    auto lowMachFace = [&](const label patchI, const label faceI) -> LowMachFace {
        if (!lowMach)
        {
            return {zero, zero, zero};
        }
        if (patchI < 0)
        {
            return {tgammaF()[faceI], tc2F()[faceI], te0F()[faceI]};
        }
        return {tgammaF().boundaryField()[patchI][faceI],
                tc2F().boundaryField()[patchI][faceI],
                te0F().boundaryField()[patchI][faceI]};
    };

    // internal faces
    forAll(owner, faceI)
    {
        calcJSTFaceFlux(
            w[faceI], wC[faceI], Sf[faceI], magSf[faceI], Vf[faceI], cellSide(owner[faceI]), cellSide(neighbour[faceI]), sensor[faceI], lowMachFace(-1, faceI), phi_[faceI], phiUp_[faceI], phiEp_[faceI]);
    }

    // boundary faces
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];
        const labelUList& faceCells = patch.faceCells();
        const vectorField& SfP = Sf.boundaryField()[patchI];
        const scalarField& VfP = Vf.boundaryField()[patchI];
        scalarField& phiP = phi_.boundaryFieldRef()[patchI];
        vectorField& phiUpP = phiUp_.boundaryFieldRef()[patchI];
        scalarField& phiEpP = phiEp_.boundaryFieldRef()[patchI];

        if (patch.coupled())
        {
            // coupled (processor) faces: same as the internal faces, with the
            // values of the neighbour processor's cells
            const scalarField rhoN(rho_.boundaryField()[patchI].patchNeighbourField());
            const vectorField rhoUN(rhoU_.boundaryField()[patchI].patchNeighbourField());
            const vectorField UN(U_.boundaryField()[patchI].patchNeighbourField());
            const scalarField pN(p_.boundaryField()[patchI].patchNeighbourField());
            const scalarField rhoHN(rhoH.boundaryField()[patchI].patchNeighbourField());
            const scalarField cN(c.boundaryField()[patchI].patchNeighbourField());
            const scalarField d2RhoN(d2Rho.boundaryField()[patchI].patchNeighbourField());
            const vectorField d2RhoUN(d2RhoU.boundaryField()[patchI].patchNeighbourField());
            const scalarField d2RhoHN(d2RhoH.boundaryField()[patchI].patchNeighbourField());
            forAll(faceCells, faceI)
            {
                const JSTSide N {
                    rhoN[faceI], rhoUN[faceI], UN[faceI], pN[faceI], rhoHN[faceI], cN[faceI], d2RhoN[faceI], d2RhoUN[faceI], d2RhoHN[faceI]};
                calcJSTFaceFlux(
                    w.boundaryField()[patchI][faceI], wC.boundaryField()[patchI][faceI], SfP[faceI], magSf.boundaryField()[patchI][faceI], VfP[faceI], cellSide(faceCells[faceI]), N, sensor.boundaryField()[patchI][faceI], lowMachFace(patchI, faceI), phiP[faceI], phiUpP[faceI], phiEpP[faceI]);
            }
        }
        else
        {
            // non-coupled boundaries (walls, far field, symmetry): central
            // flux of the boundary values, no dissipation flux
            forAll(faceCells, faceI)
            {
                calcJSTBoundaryFlux(
                    SfP[faceI],
                    VfP[faceI],
                    rho_.boundaryField()[patchI][faceI],
                    rhoU_.boundaryField()[patchI][faceI],
                    U_.boundaryField()[patchI][faceI],
                    p_.boundaryField()[patchI][faceI],
                    rhoH.boundaryField()[patchI][faceI],
                    phiP[faceI],
                    phiUpP[faceI],
                    phiEpP[faceI]);
            }
        }
    }

    // force to use oriented fluxes with signs
    phi_.setOriented();
    phiUp_.setOriented();
    phiEp_.setOriented();
}

void DAResidualRhoJSTFoam::calcJSTFaceFlux(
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
    scalar& phiEp)
{
    /*
    Description:
        JST fluxes of an internal or coupled face: the central fluxes
        F_f = wC*F_P + (1 - wC)*F_N minus the dissipation fluxes
        specR*|S|*P^-1*D, with D = eps2*(W_N - W_P) - eps4*(d2W_N - d2W_P).
        In the rotating zones (MRF), the central fluxes use the relative
        normal velocity Un - Vf and keep the absolute pressure work:
        rho*(Un - Vf), rhoU*(Un - Vf) + p*Sf, rhoH*(Un - Vf) + p*Vf.

        The fluxes are computed face by face, instead of with OpenFOAM field
        operations, to reduce the reverse AD tape: the field operations store
        every intermediate field in the tape, while here the face computation
        is wrapped in DALocalJacobian, so only the local Jacobian of the face
        fluxes wrt the face inputs is stored.

    Input:
        w, wC: linear and central interpolation weights of P
        Sf, magSf: face area vector and its magnitude
        Vf: frame plus mesh volume flux through the face
        P, N: owner and neighbour side values
        sensor: shock sensor of the face
        lowMachF: face values of the low Mach number preconditioner

    Output:
        phi, phiUp, phiEp: mass, momentum, and energy fluxes of the face
    */

    localJacobian_.start(w, wC, Sf, magSf, Vf, sensor, lowMachF.gamma, lowMachF.c2, lowMachF.e0);
    P.addInputs(localJacobian_);
    N.addInputs(localJacobian_);

    // linear interpolation of U and the spectral radius
    // specR = |U_f & n| + zeta*c_f, times |S|
    const scalar wN = 1.0 - w;
    const vector UF = w * P.U + wN * N.U;
    const scalar specRMagSf = (w * P.c + wN * N.c) * magSf + mag((UF & Sf) - Vf);

    // JST dissipation coefficients. R1 lumps the 4th order dissipation into
    // the 2nd order one
    scalar eps2 = jst_k2_ * sensor;
    scalar eps4 = max(scalar(0), jst_k4_ - eps2);
    if (frozenSensorPtr_ != nullptr)
    {
        eps2 += jst_sigma_ * jst_k4_;
        eps4 = 0.0;
    }

    // dissipation D of the conservative variables from the 1st (W) and 3rd
    // (d2W) order differences
    scalar DRho = eps2 * (N.rho - P.rho) - eps4 * (N.d2Rho - P.d2Rho);
    vector DRhoU = eps2 * (N.rhoU - P.rhoU) - eps4 * (N.d2RhoU - P.d2RhoU);
    scalar DRhoH = eps2 * (N.rhoH - P.rhoH) - eps4 * (N.d2RhoH - P.d2RhoH);

    // low Mach number (Turkel) preconditioner P^-1 of the dissipation
    if (jst_zeta_ < 1.0)
    {
        const scalar& gammaF = lowMachF.gamma;
        const scalar& c2F = lowMachF.c2;
        const scalar& e0F = lowMachF.e0;
        const scalar magSqrUF = magSqr(UF);
        // 1/Mr^2 - 1 >= 0
        const scalar fMr = 1.0 / min(max(magSqrUF / c2F, sqr(jst_zeta_)), scalar(1)) - 1.0;
        // Recover Dp from (D rho, D momentum, D rhoH) using D rhoE = D rhoH - Dp.
        const scalar fDp =
            fMr * (gammaF - 1.0) / gammaF
            * (DRhoH - (e0F - 0.5 * magSqrUF) * DRho - (UF & DRhoU)) / c2F;
        DRho += fDp;
        DRhoU += fDp * UF;
        DRhoH += fDp * (e0F + 0.5 * magSqrUF + c2F / (gammaF - 1.0));
    }

    // central fluxes minus the dissipation fluxes, with the relative normal
    // velocities UnP and UnN in the moving frame
    const scalar wCN = 1.0 - wC;
    const scalar UnP = (P.U & Sf) - Vf;
    const scalar UnN = (N.U & Sf) - Vf;
    phi = wC * ((P.rhoU & Sf) - P.rho * Vf) + wCN * ((N.rhoU & Sf) - N.rho * Vf) - specRMagSf * DRho;
    phiUp = wC * (P.rhoU * UnP + P.p * Sf) + wCN * (N.rhoU * UnN + N.p * Sf) - specRMagSf * DRhoU;
    phiEp = wC * (P.rhoH * UnP + P.p * Vf) + wCN * (N.rhoH * UnN + N.p * Vf) - specRMagSf * DRhoH;

    localJacobian_.finish(phi, phiUp, phiEp);
}

void DAResidualRhoJSTFoam::calcJSTBoundaryFlux(
    const vector& Sf,
    const scalar& Vf,
    const scalar& rho,
    const vector& rhoU,
    const vector& U,
    const scalar& p,
    const scalar& rhoH,
    scalar& phi,
    vector& phiUp,
    scalar& phiEp)
{
    /*
    Description:
        Central fluxes of a non-coupled boundary face from the boundary
        values, no dissipation flux. In the MRF zones, the relative normal
        velocity Un - Vf is used as in calcJSTFaceFlux (zero on rotating
        walls).

        The fluxes are computed face by face, instead of with OpenFOAM field
        operations, to reduce the reverse AD tape: the field operations store
        every intermediate field in the tape, while here the face computation
        is wrapped in DALocalJacobian, so only the local Jacobian of the face
        fluxes wrt the face inputs is stored.
    */

    localJacobian_.start(Sf, Vf, rho, rhoU, U, p, rhoH);

    const scalar UnRel = (U & Sf) - Vf;
    phi = (rhoU & Sf) - rho * Vf;
    phiUp = rhoU * UnRel + p * Sf;
    phiEp = rhoH * UnRel + p * Vf;

    localJacobian_.finish(phi, phiUp, phiEp);
}

void DAResidualRhoJSTFoam::subtractViscousFluxes()
{
    /*
    Description:
        Subtract the viscous face fluxes of the momentum and energy equations
        (rhoCentralFoam: laplacian(muEff, U) + div(tauMC) and
        div(sigmaDotU) + laplacian(alphaEff, he)) from phiUp_ and phiEp_.
        The face fluxes are computed face by face (subtractViscousFaceFlux
        and subtractViscousBoundaryFlux), so that the reverse AD tape stores
        only their local Jacobians. The gradients grad(U) and grad(he) are
        computed once, and shared by the stress and the non-orthogonal
        corrections of the corrected snGrads
    */

    const fvMesh& mesh = mesh_;
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();
    const surfaceScalarField& w = mesh.weights();
    const surfaceVectorField& Sf = mesh.Sf();
    const surfaceScalarField& magSf = mesh.magSf();
    const surfaceScalarField& deltaCoeffs = mesh.nonOrthDeltaCoeffs();
    const surfaceVectorField& corrVecs = mesh.nonOrthCorrectionVectors();

    // viscosity, thermal diffusivity, and the gradients from the current U
    // and he. The gradient names select the same fvSchemes entries as the
    // corrected snGrads (grad(U), grad(e)). grad(U) is shared with the
    // turbulence model (e.g., the SA vorticity)
    const volScalarField muEff("muEff", turbulence_.muEff());
    const volScalarField alphaEff("alphaEff", turbulence_.alphaEff());
    const volTensorField& gradU = DAUtility::cachedGrad(U_);
    const volVectorField gradHe(fvc::grad(he_));

    // values of a cell on one side of a face
    auto cellSide = [&](const label cellI) -> ViscousSide {
        return {muEff[cellI], alphaEff[cellI], U_[cellI], he_[cellI], gradU[cellI], gradHe[cellI]};
    };

    // internal faces
    forAll(owner, faceI)
    {
        subtractViscousFaceFlux(
            w[faceI], Sf[faceI], magSf[faceI], deltaCoeffs[faceI], corrVecs[faceI], cellSide(owner[faceI]), cellSide(neighbour[faceI]), phiUp_[faceI], phiEp_[faceI]);
    }

    // boundary faces
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];
        const labelUList& faceCells = patch.faceCells();
        vectorField& phiUpP = phiUp_.boundaryFieldRef()[patchI];
        scalarField& phiEpP = phiEp_.boundaryFieldRef()[patchI];

        if (patch.coupled())
        {
            // coupled (processor) faces: same as the internal faces, with the
            // values of the neighbour processor's cells
            const scalarField muEffN(muEff.boundaryField()[patchI].patchNeighbourField());
            const scalarField alphaEffN(alphaEff.boundaryField()[patchI].patchNeighbourField());
            const vectorField UN(U_.boundaryField()[patchI].patchNeighbourField());
            const scalarField heN(he_.boundaryField()[patchI].patchNeighbourField());
            const tensorField gradUN(gradU.boundaryField()[patchI].patchNeighbourField());
            const vectorField gradHeN(gradHe.boundaryField()[patchI].patchNeighbourField());
            forAll(faceCells, faceI)
            {
                const ViscousSide N {
                    muEffN[faceI], alphaEffN[faceI], UN[faceI], heN[faceI], gradUN[faceI], gradHeN[faceI]};
                subtractViscousFaceFlux(
                    w.boundaryField()[patchI][faceI], Sf.boundaryField()[patchI][faceI], magSf.boundaryField()[patchI][faceI], deltaCoeffs.boundaryField()[patchI][faceI], corrVecs.boundaryField()[patchI][faceI], cellSide(faceCells[faceI]), N, phiUpP[faceI], phiEpP[faceI]);
            }
        }
        else
        {
            // non-coupled boundaries: boundary values and the patch snGrads
            // (no non-orthogonal correction on non-coupled patches)
            const vectorField snGradU(U_.boundaryField()[patchI].snGrad());
            const scalarField snGradHe(he_.boundaryField()[patchI].snGrad());
            forAll(faceCells, faceI)
            {
                const ViscousSide b {
                    muEff.boundaryField()[patchI][faceI], alphaEff.boundaryField()[patchI][faceI], U_.boundaryField()[patchI][faceI], he_.boundaryField()[patchI][faceI], gradU.boundaryField()[patchI][faceI], gradHe.boundaryField()[patchI][faceI]};
                subtractViscousBoundaryFlux(
                    Sf.boundaryField()[patchI][faceI], magSf.boundaryField()[patchI][faceI], b, snGradU[faceI], snGradHe[faceI], phiUpP[faceI], phiEpP[faceI]);
            }
        }
    }
}

void DAResidualRhoJSTFoam::subtractViscousFaceFlux(
    const scalar& w,
    const vector& Sf,
    const scalar& magSf,
    const scalar& deltaCoeff,
    const vector& corrVec,
    const ViscousSide& P,
    const ViscousSide& N,
    vector& phiUp,
    scalar& phiEp)
{
    /*
    Description:
        Subtract the viscous fluxes of an internal or coupled face from phiUp
        and phiEp. Same as the Gauss linear schemes with the corrected snGrad
        (rhoCentralFoam's laplacian(muEff, U) + div(tauMC) and
        div(sigmaDotU) + laplacian(alphaEff, he)):
            sigma_f = muEff_f*|S|*snGrad(U) + S & tauMC_f
            momentum: sigma_f, energy: sigma_f & U_f + alphaEff_f*|S|*snGrad(he)
        with tauMC = muEff*dev2(T(grad(U))), linear interpolation, and
        snGrad(W) = nonOrthDeltaCoeffs*(W_N - W_P) + corrVec & grad(W)_f.
        In reverse AD, only the local Jacobian is stored

    Input:
        w: linear interpolation weight of P
        Sf, magSf: face area vector and its magnitude
        deltaCoeff, corrVec: non-orthogonal delta coefficient and correction vector
        P, N: owner and neighbour side values

    Output:
        phiUp, phiEp: momentum and energy fluxes of the face, updated in place
    */

    localJacobian_.start(w, Sf, magSf, deltaCoeff, corrVec, phiUp, phiEp);
    P.addInputs(localJacobian_);
    N.addInputs(localJacobian_);

    // linear interpolation to the face
    const scalar wN = 1.0 - w;
    const scalar muEffF = w * P.muEff + wN * N.muEff;
    const scalar alphaEffF = w * P.alphaEff + wN * N.alphaEff;
    const vector UF = w * P.U + wN * N.U;
    const tensor tauMCF =
        w * P.muEff * dev2(Foam::T(P.gradU)) + wN * N.muEff * dev2(Foam::T(N.gradU));

    // corrected snGrads
    const vector snGradU = deltaCoeff * (N.U - P.U) + (corrVec & (w * P.gradU + wN * N.gradU));
    const scalar snGradHe = deltaCoeff * (N.he - P.he) + (corrVec & (w * P.gradHe + wN * N.gradHe));

    // viscous momentum flux, and its work plus the heat flux
    const vector sigmaF = muEffF * magSf * snGradU + (Sf & tauMCF);
    phiUp -= sigmaF;
    phiEp -= (sigmaF & UF) + alphaEffF * magSf * snGradHe;

    localJacobian_.finish(phiUp, phiEp);
}

void DAResidualRhoJSTFoam::subtractViscousBoundaryFlux(
    const vector& Sf,
    const scalar& magSf,
    const ViscousSide& b,
    const vector& snGradU,
    const scalar& snGradHe,
    vector& phiUp,
    scalar& phiEp)
{
    /*
    Description:
        Subtract the viscous fluxes of a non-coupled boundary face from phiUp
        and phiEp, same as subtractViscousFaceFlux with the boundary values
        b and the patch snGrads. In reverse AD, only the local Jacobian is
        stored
    */

    localJacobian_.start(Sf, magSf, snGradU, snGradHe, phiUp, phiEp);
    b.addInputs(localJacobian_);

    const vector sigmaF = b.muEff * magSf * snGradU + (Sf & (b.muEff * dev2(Foam::T(b.gradU))));
    phiUp -= sigmaF;
    phiEp -= (sigmaF & b.U) + b.alphaEff * magSf * snGradHe;

    localJacobian_.finish(phiUp, phiEp);
}

void DAResidualRhoJSTFoam::addTimeResidual(const wordList& modelStates)
{
    // Time-spectral method: add the time derivative S of V*(1, W) from the other time instances
    // (DAInputTimeSource). Subtract W times the difference between the change of the cell volume and the
    // mesh flux, which are not equal in discrete form, so that a uniform flow stays uniform.
    const auto* source = mesh_.findObject<scalarIOList>("timeSource");
    const auto* meshU = mesh_.findObject<surfaceVectorField>("meshVelocity");
    if (source && meshU)
    {
        const wordList perVol = daOption_.getOption<wordList>("normalizeResiduals");
        const scalarField& vol = mesh_.V();
        const label n = 6 + modelStates.size();
        scalarField gcl(-fvc::surfaceIntegrate(*meshU & mesh_.Sf())().primitiveField() * vol);
        forAll(gcl, i)
        {
            const label i0 = n * i;
            gcl[i] += (*source)[i0];
            pRes_[i] += ((*source)[i0 + 1] - gcl[i] * rho_[i]) / (perVol.found("pRes") ? vol[i] : scalar(1));
            const vector dM((*source)[i0 + 2], (*source)[i0 + 3], (*source)[i0 + 4]);
            URes_[i] += (dM - gcl[i] * rhoU_[i]) / (perVol.found("URes") ? vol[i] : scalar(1));
            TRes_[i] += ((*source)[i0 + 5] - gcl[i] * rhoE_[i]) / (perVol.found("TRes") ? vol[i] : scalar(1));
        }
        forAll(modelStates, t)
        {
            const auto& q = mesh_.lookupObject<volScalarField>(modelStates[t]);
            auto& res = mesh_.lookupObjectRef<volScalarField>(modelStates[t] + "Res");
            const bool normalized = perVol.found(modelStates[t] + "Res");
            forAll(q, i)
            {
                res[i] += ((*source)[n * i + 6 + t] - gcl[i] * rho_[i] * q[i]) / (normalized ? vol[i] : scalar(1));
            }
        }
    }

    // Differentiate the same conservative BDF term as DANewtonKrylov::getResidualVec.
    // Reconstruct old densities and energies from the registered primitive inputs.
    if (!bdfOrder)
    {
        return;
    }
    const scalar invDt = 1.0 / mesh_.time().deltaTValue();
    const scalar R = Foam::constant::thermodynamic::RR / molWeight_;
    const wordList perVolume = daOption_.getOption<wordList>("normalizeResiduals");
    const bool pv = perVolume.found("pRes");
    const bool uv = perVolume.found("URes");
    const bool tv = perVolume.found("TRes");
    const auto& V = mesh_.V();
    const label width = 5 + modelStates.size();
    for (label k = 0; k <= bdfOrder; k++)
    {
        const scalar coeff = invDt * (bdfOrder == 1 ? (k == 0 ? 1.0 : -1.0) : (k == 0 ? 1.5 : (k == 1 ? -2.0 : 0.5)));
        const bool restart = k == 2 && restartHistory.size();
        auto level = [k](const auto& field) -> const auto&
        {
            return k == 0 ? field : (k == 1 ? field.oldTime() : field.oldTime().oldTime());
        };
        const auto& p = level(p_);
        const auto& U = level(U_);
        const auto& T = level(T_);
        scalarField density(p.size());
        forAll(p, i)
        {
            const label idx = i * width;
            const scalar rho = restart ? restartHistory[idx] : (1.0 / T[i] / R) * p[i];
            density[i] = rho;
            const vector m = restart ? vector(restartHistory[idx + 1], restartHistory[idx + 2], restartHistory[idx + 3]) : rho * U[i];
            const scalar E = restart ? restartHistory[idx + 4] : rho * (Cp_ * (T[i] - 298.15) - T[i] * R + 0.5 * magSqr(U[i]));
            pRes_[i] += coeff * (pv ? scalar(1) : V[i]) * rho;
            URes_[i] += coeff * (uv ? scalar(1) : V[i]) * m;
            TRes_[i] += coeff * (tv ? scalar(1) : V[i]) * E;
        }
        forAll(modelStates, t)
        {
            const word& name = modelStates[t];
            const auto& q = level(mesh_.lookupObject<volScalarField>(name));
            auto& res = mesh_.lookupObjectRef<volScalarField>(name + "Res");
            const bool normalized = perVolume.found(name + "Res");
            forAll(q, i)
            {
                const scalar conserved = restart ? restartHistory[i * width + 5 + t] : density[i] * q[i];
                res[i] += coeff * (normalized ? scalar(1) : V[i]) * conserved;
            }
        }
    }
}

void DAResidualRhoJSTFoam::updateIntermediateVariables()
{
    /*
    Description:
        Update the intermediate variables that depend on the primitive
        states p, U, T (adjoint path):
        1, psi, rho, he and their BCs (updateThermoVars)
        2, the conservative variables rhoU = rho*U and
           rhoE = rho*(e + 0.5*|U|^2), cell and boundary values. e includes OpenFOAM's energy offset
    */

    this->updateThermoVars();

    rhoU_ = rho_ * U_;
    rhoE_ = rho_ * (he_ + 0.5 * magSqr(U_));
}

void DAResidualRhoJSTFoam::correctBoundaryConditions()
{
    /*
    Description:
        Update the boundary condition for all the states in the selected solver
    */
    U_.correctBoundaryConditions();
    // rotating walls of the MRF zones: U = Omega x r
    MRF_.correctBoundaryVelocity(U_);
    p_.correctBoundaryConditions();
    T_.correctBoundaryConditions();
}

void DAResidualRhoJSTFoam::updatePrimitiveFromConservative()
{
    /*
    Description:
        Compute the primitive variables U, e, T, p and their BCs from the
        interior conservative variables rho, rhoU, rhoE, then reset the
        boundary values of rho, rhoU, rhoE from the primitive boundary
        values. Used by
        DANewtonKrylov, which solves for the conservative variables.

        This is done twice, so that the residual depends only on the
        interior W and not on the previous evaluation (e.g., the energy BCs
        use the old T before thermo.correct()). This is needed by the
        finite-difference Jacobian-vector products of DANewtonKrylov.
    */

    for (label bcIter = 0; bcIter < 2; bcIter++)
    {
        // primitive variables and their BCs from the interior W
        U_.ref() = rhoU_() / rho_();
        U_.correctBoundaryConditions();
        MRF_.correctBoundaryVelocity(U_);

        he_ = rhoE_ / rho_ - 0.5 * magSqr(U_);
        he_.correctBoundaryConditions();
        thermo_.correct();

        p_.ref() = rho_() / psi_();
        p_.correctBoundaryConditions();

        // boundary values of the conservative variables, consistent with
        // the updated primitive boundary values
        rho_.boundaryFieldRef() == psi_.boundaryField() * p_.boundaryField();
        rhoU_.boundaryFieldRef() == rho_.boundaryField() * U_.boundaryField();
        rhoE_.boundaryFieldRef() == rho_.boundaryField() * (he_.boundaryField() + 0.5 * magSqr(U_.boundaryField()));
    }
}

// The approximate Jacobian is only used by DANewtonKrylov (PETSc doubles),
// so it is only compiled in the original (non-AD) mode
#if !defined(CODI_ADF) && !defined(CODI_ADR)

void DAResidualRhoJSTFoam::eulerFluxJacobian(
    const scalar rho,
    const vector& m,
    const scalar E,
    const scalar gamma,
    const scalar e0,
    const vector& S,
    JacBlock& A) const
{
    /*
    Description:
        Euler flux Jacobian A = d(F.S)/dW for the inviscid flux through the
        face area vector S, evaluated at the cell state W = (rho, m = rhoU,
        E = rhoE). The pressure includes the energy offset e0 = e - Cv*T
        used by OpenFOAM's thermo:
            p = (gamma-1)*(E - 0.5*|m|^2/rho - rho*e0)

        Used by calcApproxJacobian for the inviscid part of the
        preconditioner (DANewtonKrylov and the adjoint). The JST central flux
        of a face is wC*F(W_P) + (1 - wC)*F(W_N), where F is the inviscid
        (Euler) flux of the conservative equations: (m.S, m*Un + p*S,
        (E + p)*Un). So its derivatives wrt the owner and neighbour states
        are wC*A(W_P) and (1 - wC)*A(W_N). The dissipation and viscous terms
        are added separately in calcApproxJacobian.

    Input:
        rho, m, E: the conservative variables of the cell

        gamma, e0: the heat capacity ratio and energy offset of the cell

        S: the face area vector

    Output:
        A: the 5x5 flux Jacobian
    */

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

void DAResidualRhoJSTFoam::calcApproxJacobian(
    const AddJacBlockFunc& addBlock,
    const scalar mass,
    const MixingPlaneJacobianCallback& addMixingPlaneJacobian)
{
    /*
    Description:
        Approximate Jacobian d(R*V)/dW of the flow residuals wrt the
        conservative variables W = (rho, rhoU, rhoE). It is the
        preconditioner of DANewtonKrylov and the adjoint, so update it
        together with calcResiduals when the flow equations change:
        - inviscid: central Euler flux Jacobian with the JST scalar
          dissipation lumped to 2nd order, eps = jst_k2*sensor +
          jst_sigma*jst_k4 (the R_2 approximation of Yildirim et al. 2019),
          plus the low Mach number preconditioned dissipation if jst_zeta < 1
        - viscous: thin layer Jacobian of laplacian(muEff, U) and
          laplacian(alphaEff, e)
        - boundaries: chained through the BC valueInternalCoeffs (inviscid)
          and gradientInternalCoeffs (viscous)
        - MRF: the momentum source V*(Omega x rhoU)
        - porosity: the momentum sink V*alphaPorosity*rhoU
        The fields must be at the base state, and the residuals computed
        there (BC coefficients and JST fluxes up to date).

    Input:
        addBlock(row, col, patchI, faceI, colS, blk, sign): adds sign*blk,
        the 5x5 derivative of the residual of the local row cell wrt the
        conservative variables of the column cell (state colS). col is a
        local cell, or -1 for the neighbour cell across face faceI of the
        coupled patch patchI. The caller handles the matrix indices and
        scaling.

        mass: coefficient of the volume-weighted diagonal term.

        addMixingPlaneJacobian(patchI, faceI, dFdPrim, dPrimdW): optional
        callback for each non-coupled face. The NK preconditioner uses
        dF/d(p,U,T) at the boundary and d(p,U,T)/dW in the owner cell
        to build cross-row contributions through the mixing-plane bands.
        The callback ignores faces outside the selected patch pairs.
    */

    // cell quantities
    const volScalarField gamma(thermo_.gamma());
    const volScalarField Cv(thermo_.Cv());
    const volScalarField& T = thermo_.T();
    // speed of sound, same as in the JST fluxes (without zeta)
    const volScalarField c(sqrt(gamma / psi_));
    // energy offset e0 = e - Cv*T of OpenFOAM's thermo
    const volScalarField e0(he_ - Cv * T);
    // JST shock sensor at faces for the dissipation coefficient
    const surfaceScalarField sensor(this->calcJSTDissipationSwitch());

    const label inviscid = inviscid_;
    const scalar jst_k2 = jst_k2_;
    const scalar jst_k4 = jst_k4_;
    const scalar jst_sigma = jst_sigma_;
    const scalar jst_zeta = jst_zeta_;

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
    // central flux weights wC = 0.5 + clamp(w - 0.5), as in the JST fluxes
    const scalar maxSkew = jst_zeta * jst_maxWeightSkew_;
    const surfaceScalarField wC(0.5 + max(min(w - 0.5, maxSkew), -maxSkew));
    const surfaceVectorField& Sf = mesh_.Sf();
    const surfaceScalarField& magSf = mesh_.magSf();
    const surfaceScalarField& deltaCoeffs = mesh_.deltaCoeffs();
    const scalarField& V = mesh_.V();

    // Linearize with the same relative velocities as the residual.
    const surfaceScalarField Vf(frameFlux());

    auto cellState = [&](label cellI) {
        return CellState {
            rho_[cellI], rhoE_[cellI], gamma[cellI], e0[cellI], c[cellI], muEff[cellI], alphaEff[cellI], p_[cellI], T[cellI], Cv[cellI], rhoU_[cellI], U_[cellI]};
    };

    // Physical time derivative in the unsteady adjoint preconditioner.
    if (mass != 0.0)
    {
        JacBlock identity;
        zeroBlock(identity);
        for (label k = 0; k < 5; k++)
        {
            identity[k][k] = 1.0;
        }
        forAll(rho_, i)
        {
            addBlock(i, i, -1, -1, cellState(i), identity, mass * V[i]);
        }
    }

    // viscous flux Jacobian of one cell:
    // D = d(cMu*U, cAlpha*e)/dW
    auto viscousBlock = [this](const CellState& s, scalar cMu, scalar cAlpha, JacBlock& D) {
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
    // (P) and neighbour (N) states. vf is the total frame volume flux: the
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

    // JST dissipation coefficient with the lumped 4th order term
    auto dissCoeff = [&](scalar sensorf) {
        return jst_k2 * sensorf + jst_sigma * jst_k4;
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
            wC[faceI], Sf[faceI], magSf[faceI], Vf[faceI], deltaCoeffs[faceI], dissCoeff(sensor[faceI]), sP, sN, dFdWP, dFdWN);

        // F_f leaves P and enters N
        addBlock(P, P, -1, -1, sP, dFdWP, 1.0);
        addBlock(P, N, -1, -1, sN, dFdWN, 1.0);
        addBlock(N, P, -1, -1, sP, dFdWP, -1.0);
        addBlock(N, N, -1, -1, sN, dFdWN, -1.0);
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
                    wC.boundaryField()[patchI][faceI], SfP[faceI], magSfP[faceI], Vf.boundaryField()[patchI][faceI], dCoeffP[faceI], dissCoeff(sensorP[faceI]), sP, sN, dFdWP, dFdWN);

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

                addBlock(P, P, -1, -1, sP, dFdWP, 1.0);
                addBlock(P, -1, patchI, faceI, sNRaw, dFdWNRaw, 1.0);
            }
        }
        else
        {
            // physical boundaries: the boundary flux depends on the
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

                // Keep the boundary derivative before multiplication by
                // valueInternalCoeffs: the neighbour is a separate column.
                if (addMixingPlaneJacobian)
                {
                    addMixingPlaneJacobian(patchI, faceI, dFdPrim, dPrimdW);
                }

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

                addBlock(P, P, -1, -1, cellState(P), dFdWP, 1.0);
            }
        }
    }

    // --- MRF: the momentum source V*(Omega x rhoU) of the rotating zones
    const MRFZoneListDF& MRF = MRF_;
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
            addBlock(P, P, -1, -1, cellState(P), rotation, V[P]);
        }
    }

    // --- porosity: the momentum sink V*alphaPorosity*rhoU, d/d(rhoU) = V*alphaPorosity*I
    JacBlock porosity;
    zeroBlock(porosity);
    porosity[1][1] = 1.0;
    porosity[2][2] = 1.0;
    porosity[3][3] = 1.0;
    forAll(alphaPorosity_, P)
    {
        if (alphaPorosity_[P] != 0.0)
        {
            addBlock(P, P, -1, -1, cellState(P), porosity, V[P] * alphaPorosity_[P]);
        }
    }
}

#endif

} // End namespace Foam

// ************************************************************************* //
