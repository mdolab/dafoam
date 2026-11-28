/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    This class is ported from rhoJSTFoam (calcResiduals.H, JSTFluxes.H)

\*---------------------------------------------------------------------------*/

#include "DAResidualRhoJSTFoam.H"
#include "orthogonalSnGrad.H"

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
      fvSource_(mesh.lookupObjectRef<volVectorField>("fvSource")),
      fvSourceEnergy_(mesh.lookupObjectRef<volScalarField>("fvSourceEnergy")),
      smallP_("smallP", dimPressure, 1e-16)
{
    // the flow is inviscid if mu = 0 everywhere (same as rhoJSTFoam)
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

    // JST coefficients (same defaults as rhoJSTFoam)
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
    jst_w0_ = coeffs.get<scalar>("jst_w0");
    jst_zeta_ = lowMach ? machRef_ : scalar(1.0);

    Info << "DAResidualRhoJSTFoam: jst_k2: " << jst_k2_ << ", jst_k4: " << jst_k4_
         << ", shockSensor: " << sensor << ", jst_sigma: " << jst_sigma_ << ", jst_w0: " << jst_w0_
         << ", jst_zeta: " << jst_zeta_ << ", inviscid: " << inviscid_ << endl;
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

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
        R(W) = div(F_conv) - viscous terms (rhoJSTFoam's calcResiduals.H,
        steps 3 and 4). The primitive and conservative variables and their
        BCs must be up to date, i.e., call correctBoundaryConditions and
        updateIntermediateVariables (adjoint), or
        updatePrimitiveFromConservative (DANewtonKrylov) first. For the
        turbulence models, nut and alphat must also be updated
        (DAModel::updateIntermediateVariables)

        NOTE: options.isPC is not used because DARhoJSTFoam does not use the
        coloring-based preconditioner. The adjoint preconditioner is the
        approximate Jacobian of DANewtonKrylov

    Output:
        pRes_ (mass), URes_ (momentum), TRes_ (energy), and the JST fluxes
        phi_, phiUp_, phiEp_, amaxSf_
    */

    // JST fluxes from the current W and BCs
    this->calcJSTFluxes();

    // convective part: net JST flux of each cell (per unit volume)
    pRes_ = fvc::div(phi_);
    URes_ = fvc::div(phiUp_);
    TRes_ = fvc::div(phiEp_);

    // viscous part: the viscous terms of the momentum and energy equations
    // (rhoCentralFoam), moved to the residual side (hence the minus signs)
    if (!inviscid_)
    {
        // viscous stresses from the current U. The field names select the
        // fvSchemes entries (e.g., div(tauMC))
        volScalarField muEff("muEff", turbulence_.muEff());
        volTensorField tauMC("tauMC", muEff * dev2(Foam::T(fvc::grad(U_))));

        // viscous work at faces (sigmaDotU in rhoCentralFoam)
        surfaceScalarField sigmaDotU(
            "sigmaDotU",
            (fvc::interpolate(muEff) * mesh_.magSf() * fvc::snGrad(U_)
             + fvc::dotInterpolate(mesh_.Sf(), tauMC))
                & linearInterpolate(U_));

        URes_ -= fvc::laplacian(muEff, U_) + fvc::div(tauMC);
        TRes_ -= fvc::div(sigmaDotU) + fvc::laplacian(turbulence_.alphaEff(), he_);
    }

    // fvSource (e.g., actuator disk): momentum source and its work in the
    // energy equation, same as DARhoSimpleFoam
    if (hasFvSource_)
    {
        DAFvSource& daFvSource(const_cast<DAFvSource&>(
            mesh_.thisDb().lookupObject<DAFvSource>("DAFvSource")));
        daFvSource.calcFvSource(fvSource_);
        fvSourceEnergy_ = fvSource_ & U_;
        URes_ -= fvSource_;
        TRes_ -= fvSourceEnergy_;
    }

    // multiply the residuals by the cell volume unless they are listed in normalizeResiduals
    normalizeResiduals(pRes);
    normalizeResiduals(URes);
    normalizeResiduals(TRes);
}

tmp<surfaceScalarField> DAResidualRhoJSTFoam::calcJSTShockSensor() const
{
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

tmp<surfaceScalarField> DAResidualRhoJSTFoam::calcJSTWeightDissipation() const
{
    const surfaceScalarField& w = mesh_.weights();
    const surfaceVectorField& Sf = mesh_.Sf();
    const surfaceScalarField& magSf = mesh_.magSf();
    const labelUList& owner = mesh_.owner();
    const labelUList& neighbour = mesh_.neighbour();

    // sum_f (w_Pf - 0.5)*S_Pf and sum_f |S_Pf| of each cell. The neighbour
    // weight is 1 - w and its outward area vector is -Sf
    vectorField sumWS(mesh_.nCells(), vector::zero);
    scalarField sumMagS(mesh_.nCells(), scalar(0));
    forAll(owner, faceI)
    {
        const vector ws((w[faceI] - 0.5) * Sf[faceI]);
        sumWS[owner[faceI]] += ws;
        sumWS[neighbour[faceI]] += ws;
        sumMagS[owner[faceI]] += magSf[faceI];
        sumMagS[neighbour[faceI]] += magSf[faceI];
    }
    forAll(mesh_.boundary(), patchI)
    {
        const fvPatch& patch = mesh_.boundary()[patchI];
        const labelUList& faceCells = patch.faceCells();
        const scalarField& wP = w.boundaryField()[patchI];
        const vectorField& SfP = Sf.boundaryField()[patchI];
        const scalarField& magSfP = magSf.boundaryField()[patchI];
        forAll(faceCells, faceI)
        {
            // only coupled (processor) faces contribute to the asymmetry
            if (patch.coupled())
            {
                sumWS[faceCells[faceI]] += (wP[faceI] - 0.5) * SfP[faceI];
            }
            sumMagS[faceCells[faceI]] += magSfP[faceI];
        }
    }

    // weight asymmetry a of the cells, with the processor neighbour values
    volScalarField a(
        IOobject(
            "weightAsymmetry",
            mesh_.time().timeName(),
            mesh_,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false),
        mesh_,
        dimensionedScalar("a", dimless, 0.0));
    forAll(a, cellI)
    {
        a[cellI] = mag(sumWS[cellI]) / max(sumMagS[cellI], scalar(VSMALL));
    }
    a.correctBoundaryConditions();

    // face coefficient max(max(a_P, a_N) - jst_w0_, 0), zero on non-coupled
    // boundaries (no dissipation flux there)
    tmp<surfaceScalarField> tepsW(
        new surfaceScalarField(
            IOobject(
                "epsW",
                mesh_.time().timeName(),
                mesh_,
                IOobject::NO_READ,
                IOobject::NO_WRITE,
                false),
            mesh_,
            dimensionedScalar("epsW", dimless, 0.0)));
    surfaceScalarField& epsW = tepsW.ref();
    forAll(owner, faceI)
    {
        epsW[faceI] =
            max(max(a[owner[faceI]], a[neighbour[faceI]]) - jst_w0_, scalar(0));
    }
    forAll(mesh_.boundary(), patchI)
    {
        const fvPatch& patch = mesh_.boundary()[patchI];
        if (patch.coupled())
        {
            const scalarField aN(a.boundaryField()[patchI].patchNeighbourField());
            const labelUList& faceCells = patch.faceCells();
            scalarField& epsWP = epsW.boundaryFieldRef()[patchI];
            forAll(epsWP, faceI)
            {
                epsWP[faceI] =
                    max(max(a[faceCells[faceI]], aN[faceI]) - jst_w0_, scalar(0));
            }
        }
    }

    return tepsW;
}

void DAResidualRhoJSTFoam::calcJSTFluxes()
{
    /*
    Description:
        Compute the JST fluxes phi_, phiUp_, phiEp_ from the current
        conservative variables (rho, rhoU, rhoE) and primitive variables
        (U, p), and the wave speed amaxSf_ used for the local time step of
        DANewtonKrylov. Same as rhoJSTFoam's JSTFluxes.H:
        - central flux with the interpolation weights blended toward 0.5 by
          jst_zeta
        - 2nd/4th order scalar dissipation with the selected shock sensor and
          the weight dissipation, switched off on non-coupled boundaries
        - low Mach number (Turkel) preconditioned dissipation if jst_zeta < 1
        - approximate residual R1 if frozenSensorPtr_ is set (ANK): frozen
          shock sensor and the 4th order dissipation lumped into the 2nd one
    */

    const fvMesh& mesh = mesh_;

    // local spectral radius at faces: |U_f & n| + zeta*c_f
    volScalarField rPsi("rPsi", 1.0 / psi_);
    volScalarField c("c", jst_zeta_ * sqrt(thermo_.Cp() / thermo_.Cv() * rPsi));
    surfaceScalarField specR(
        "specR",
        linearInterpolate(c) + mag(linearInterpolate(U_) & mesh.Sf()) / mesh.magSf());
    // specR should have no signs
    specR.setOriented(false);

    // wave speed times face area for the local time step
    amaxSf_ = specR * mesh.magSf();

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
            const vectorField& SfP = mesh.Sf().boundaryField()[patchI];
            forAll(faceCells, faceI)
            {
                bSf[faceCells[faceI]] += SfP[faceI];
                bMagSf[faceCells[faceI]] += mag(SfP[faceI]);
            }
        }

        // amaxSf_b = |U_b & S_f| + r*c_b*|S_f|
        forAll(mesh.boundary(), patchI)
        {
            const fvPatch& patch = mesh.boundary()[patchI];
            if (patch.coupled())
            {
                continue;
            }
            const labelUList& faceCells = patch.faceCells();
            const vectorField& SfP = mesh.Sf().boundaryField()[patchI];
            const vectorField& UP = U_.boundaryField()[patchI];
            const scalarField& cP = c.boundaryField()[patchI];
            scalarField& amaxSfP = amaxSf_.boundaryFieldRef()[patchI];
            forAll(faceCells, faceI)
            {
                const label cellI = faceCells[faceI];
                const scalar r = mag(bSf[cellI]) / max(bMagSf[cellI], scalar(VSMALL));
                amaxSfP[faceI] = mag(UP[faceI] & SfP[faceI]) + r * cP[faceI] * mag(SfP[faceI]);
            }
        }
    }

    // central part of the fluxes F_f = wC*F_P + (1 - wC)*F_N, with the
    // weights blended toward 0.5 by the acoustic scaling:
    // wC = 0.5 + jst_zeta*(w - 0.5)
    const surfaceScalarField wC(
        "wC",
        jst_zeta_ < 1.0
            ? (0.5 + jst_zeta_ * (mesh.weights() - 0.5))()
            : mesh.weights());
    phi_ = surfaceInterpolationScheme<vector>::interpolate(
               rhoU_, tmp<surfaceScalarField>(wC))
        & mesh.Sf();
    phiUp_ = surfaceInterpolationScheme<tensor>::interpolate(
                 rhoU_ * U_ + p_ * tensor::I, tmp<surfaceScalarField>(wC))
        & mesh.Sf();
    // ADflow uses total enthalpy density in both the central and JST energy fluxes.
    const volScalarField rhoH(rhoE_ + p_);
    phiEp_ = surfaceInterpolationScheme<vector>::interpolate(
                 rhoH * U_, tmp<surfaceScalarField>(wC))
        & mesh.Sf();
    // force to use oriented fluxes with signs
    phi_.setOriented();
    phiUp_.setOriented();
    phiEp_.setOriented();

    // approximate (R1) fluxes for ANK
    const bool approxJST = (frozenSensorPtr_ != nullptr);

    // shock sensor, frozen at the ANK base state for R1
    const surfaceScalarField sensor(
        "sensor",
        approxJST ? *frozenSensorPtr_ : calcJSTShockSensor()());

    // JST dissipation coefficients plus the weight dissipation
    surfaceScalarField eps2(jst_k2_ * sensor);
    eps2.setOriented(false);
    eps2 += calcJSTWeightDissipation();
    surfaceScalarField eps4(max(scalar(0), jst_k4_ - eps2));
    eps4.setOriented(false);
    if (approxJST)
    {
        // lump the 4th order dissipation into the 2nd order one
        eps2 += scalar(jst_sigma_ * jst_k4_);
        eps4 = dimensionedScalar("zero", dimless, 0.0);
    }

    // 1st order differences dW = W_N - W_P (orthogonal snGrad without
    // non-orthogonal corrections)
    surfaceScalarField dRho(fv::orthogonalSnGrad<scalar>(mesh).snGrad(rho_) / mesh.deltaCoeffs());
    surfaceVectorField dRhoU(fv::orthogonalSnGrad<vector>(mesh).snGrad(rhoU_) / mesh.deltaCoeffs());
    surfaceScalarField dRhoH(fv::orthogonalSnGrad<scalar>(mesh).snGrad(rhoH) / mesh.deltaCoeffs());
    dRho.setOriented();
    dRhoU.setOriented();
    dRhoH.setOriented();

    // JST boundary closure: no dissipation flux through non-coupled patches
    // (walls, far field, symmetry). Coupled (processor) faces are kept so
    // parallel runs match serial ones
    auto zeroNonCoupledBoundary = [](auto& sf)
    {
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

    // add the dissipation fluxes specR*|S|*P^-1*D, with the low Mach number
    // (Turkel) preconditioner P^-1 of the dissipation if jst_zeta < 1
    auto addDissipation = [&](
                              surfaceScalarField& DRho,
                              surfaceVectorField& DRhoU,
                              surfaceScalarField& DRhoH)
    {
        if (jst_zeta_ < 1.0)
        {
            const volScalarField gammaV(thermo_.Cp() / thermo_.Cv());
            const surfaceScalarField gammaF(linearInterpolate(gammaV));
            const surfaceScalarField c2F(linearInterpolate(gammaV * rPsi));
            const surfaceScalarField e0F(linearInterpolate(he_ - thermo_.Cv() * thermo_.T()));
            const surfaceVectorField UF(linearInterpolate(U_));
            const surfaceScalarField magSqrUF(magSqr(UF));
            // 1/Mr^2 - 1 >= 0
            const surfaceScalarField fMr(
                1.0 / min(max(magSqrUF / c2F, sqr(jst_zeta_)), scalar(1)) - 1.0);
            // Recover Dp from (D rho, D momentum, D rhoH) using D rhoE = D rhoH - Dp.
            const surfaceScalarField fDp(
                fMr * (gammaF - 1.0) / gammaF
                * (DRhoH - (e0F - 0.5 * magSqrUF) * DRho - (UF & DRhoU)) / c2F);
            DRho += fDp;
            DRhoU += fDp * UF;
            DRhoH += fDp * (e0F + 0.5 * magSqrUF + c2F / (gammaF - 1.0));
        }
        phi_ -= DRho * mesh.magSf() * specR;
        phiUp_ -= DRhoU * mesh.magSf() * specR;
        phiEp_ -= DRhoH * mesh.magSf() * specR;
    };

    if (approxJST)
    {
        // approximate fluxes: 2nd order (lumped) dissipation only
        surfaceScalarField DRho(eps2 * dRho);
        surfaceVectorField DRhoU(eps2 * dRhoU);
        surfaceScalarField DRhoH(eps2 * dRhoH);
        addDissipation(DRho, DRhoU, DRhoH);
    }
    else
    {
        // undivided Laplacian d2W_P = sum_f (W_N - W_P) of each cell.
        // fvc::div divides by the cell volume, so multiply it back
        auto undividedLaplacian = [&](const auto& dW, const dimensionSet& dims)
        {
            auto td2W = fvc::div(dW);
            auto& d2W = td2W.ref();
            d2W.primitiveFieldRef() *= mesh.V().field();
            d2W.dimensions().reset(dims);
            d2W.correctBoundaryConditions();
            return td2W;
        };
        volScalarField d2Rho(undividedLaplacian(dRho, rho_.dimensions()));
        volVectorField d2RhoU(undividedLaplacian(dRhoU, rhoU_.dimensions()));
        volScalarField d2RhoH(undividedLaplacian(dRhoH, rhoH.dimensions()));

        // 3rd order differences d3W = d2W_N - d2W_P (same unit as W)
        surfaceScalarField d3Rho(fv::orthogonalSnGrad<scalar>(mesh).snGrad(d2Rho) / mesh.deltaCoeffs());
        surfaceVectorField d3RhoU(fv::orthogonalSnGrad<vector>(mesh).snGrad(d2RhoU) / mesh.deltaCoeffs());
        surfaceScalarField d3RhoH(fv::orthogonalSnGrad<scalar>(mesh).snGrad(d2RhoH) / mesh.deltaCoeffs());
        d3Rho.setOriented();
        d3RhoU.setOriented();
        d3RhoH.setOriented();

        // same boundary closure as for dW (also removes the spurious
        // symmetry-plane reflection of d2RhoU)
        zeroNonCoupledBoundary(d3Rho);
        zeroNonCoupledBoundary(d3RhoU);
        zeroNonCoupledBoundary(d3RhoH);

        // dW gives the 2nd order and d3W the 4th order dissipation
        surfaceScalarField DRho(eps2 * dRho - eps4 * d3Rho);
        surfaceVectorField DRhoU(eps2 * dRhoU - eps4 * d3RhoU);
        surfaceScalarField DRhoH(eps2 * dRhoH - eps4 * d3RhoH);
        addDissipation(DRho, DRhoU, DRhoH);
    }
}

#if !defined(CODI_ADF) && !defined(CODI_ADR)
void DAResidualRhoJSTFoam::advanceRK4(const volScalarField& rDeltaT)
{
    // Each Jameson stage starts from the same conservative state. Store it
    // explicitly since OpenFOAM time indexes the steady iteration history.
    const scalarField rho0(rho_.primitiveField());
    const vectorField rhoU0(rhoU_.primitiveField());
    const scalarField rhoE0(rhoE_.primitiveField());
    const volScalarField muEff("muEff", turbulence_.muEff());
    const volTensorField tauMC("tauMC", muEff * dev2(Foam::T(fvc::grad(U_))));
    const scalar alpha[] = {0.25, 1.0 / 3.0, 0.5, 1.0};

    for (const scalar a : alpha)
    {
        // Fluxes and sources use the previous stage's primitive state and BCs.
        this->calcJSTFluxes();
        if (hasFvSource_)
        {
            mesh_.lookupObjectRef<DAFvSource>("DAFvSource").calcFvSource(fvSource_);
            fvSourceEnergy_ = fvSource_ & U_;
        }
        const scalarField dt(a / rDeltaT.primitiveField());
        rho_.primitiveFieldRef() = rho0 - dt * fvc::div(phi_)().primitiveField();
        rhoU_.primitiveFieldRef() = rhoU0 - dt * (fvc::div(phiUp_) - fvSource_)().primitiveField();
        U_.ref() = rhoU_() / rho_();
        U_.correctBoundaryConditions();

        // The split viscous solves use the full pseudo-step, as in rhoJSTFoam-RK4.
        const volScalarField rhoRDeltaT(rho_ * rDeltaT);
        if (!inviscid_)
        {
            Foam::solve(fvm::Sp(rhoRDeltaT, U_) - fvm::laplacian(muEff, U_)
                        == rhoRDeltaT * U_ + fvc::div(tauMC));
            rhoU_ = rho_ * U_;
        }

        volScalarField energyDiv(fvc::div(phiEp_) - fvSourceEnergy_);
        if (!inviscid_)
        {
            surfaceScalarField sigmaDotU(
                "sigmaDotU",
                (fvc::interpolate(muEff) * mesh_.magSf() * fvc::snGrad(U_)
                 + fvc::dotInterpolate(mesh_.Sf(), tauMC))
                    & linearInterpolate(U_));
            energyDiv -= fvc::div(sigmaDotU);
        }
        rhoE_.primitiveFieldRef() = rhoE0 - dt * energyDiv.primitiveField();
        this->updatePrimitiveFromConservative();
        if (!inviscid_)
        {
            Foam::solve(fvm::Sp(rhoRDeltaT, he_) - fvm::laplacian(turbulence_.alphaEff(), he_)
                        == rhoRDeltaT * he_);
            rhoE_ = rho_ * (he_ + 0.5 * magSqr(U_));
            this->updatePrimitiveFromConservative();
        }
    }

    // Supply the final-stage flux for the caller's turbulence correction.
    this->calcJSTFluxes();
}
#endif

void DAResidualRhoJSTFoam::updateIntermediateVariables()
{
    /*
    Description:
        Update the intermediate variables that depend on the primitive
        states p, U, T (adjoint path):
        1, psi, rho, he and their BCs (updateThermoVars)
        2, the conservative variables rhoU = rho*U and
           rhoE = rho*(e + 0.5*|U|^2), cell and boundary values. Same as
           rhoJSTFoam, e includes OpenFOAM's energy offset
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
        values (rhoJSTFoam's calcResiduals.H, steps 1 and 2). Used by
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

} // End namespace Foam

// ************************************************************************* //
