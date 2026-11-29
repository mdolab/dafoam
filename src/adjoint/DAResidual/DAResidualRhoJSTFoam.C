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
        pRes_ (mass), URes_ (momentum), TRes_ (energy), the JST mass flux
        phi_ and wave speed amaxSf_, and the total (JST minus viscous)
        momentum and energy fluxes phiUp_, phiEp_
    */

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
        DANewtonKrylov (not in the AD modes, which do not use it). Same as
        rhoJSTFoam's JSTFluxes.H:
        - central flux with the interpolation weights blended toward 0.5 by
          jst_zeta
        - 2nd/4th order scalar dissipation with the selected shock sensor and
          the weight dissipation, switched off on non-coupled boundaries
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

#if !defined(CODI_ADF) && !defined(CODI_ADR)
    // local spectral radius at faces: |U_f & n| + zeta*c_f
    surfaceScalarField specR(
        "specR",
        linearInterpolate(c) + mag(linearInterpolate(U_) & Sf) / magSf);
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

        // amaxSf_b = |U_b & S_f| + r*c_b*|S_f|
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
            scalarField& amaxSfP = amaxSf_.boundaryFieldRef()[patchI];
            forAll(faceCells, faceI)
            {
                const label cellI = faceCells[faceI];
                const scalar r = mag(bSf[cellI]) / max(bMagSf[cellI], scalar(VSMALL));
                amaxSfP[faceI] = mag(UP[faceI] & SfP[faceI]) + r * cP[faceI] * mag(SfP[faceI]);
            }
        }
    }
#endif

    // central weights blended toward 0.5 by the acoustic scaling:
    // wC = 0.5 + jst_zeta*(w - 0.5)
    const bool lowMach = (jst_zeta_ < 1.0);
    const surfaceScalarField wC(
        "wC",
        lowMach ? (0.5 + jst_zeta_ * (w - 0.5))() : w);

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

    // shock sensor, frozen at the ANK base state for R1, and the weight
    // dissipation
    const surfaceScalarField sensor(
        "sensor",
        approxJST ? *frozenSensorPtr_ : calcJSTShockSensor()());
    const surfaceScalarField epsW(calcJSTWeightDissipation());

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

        // undivided Laplacian d2W_P = sum_f (W_N - W_P) of each cell.
        // fvc::div divides by the cell volume, so multiply it back. The
        // processor values are updated for the coupled faces
        auto undividedLaplacian = [&](const auto& dW, const dimensionSet& dims)
        {
            auto td2W = fvc::div(dW);
            auto& d2W = td2W.ref();
            d2W.primitiveFieldRef() *= mesh.V().field();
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
    auto cellSide = [&](const label cellI) -> JSTSide
    {
        return {rho_[cellI], rhoU_[cellI], U_[cellI], p_[cellI], rhoH[cellI], c[cellI],
                d2Rho[cellI], d2RhoU[cellI], d2RhoH[cellI]};
    };
    const scalar zero(0.0);
    auto lowMachFace = [&](const label patchI, const label faceI) -> LowMachFace
    {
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
            w[faceI], wC[faceI], Sf[faceI], magSf[faceI],
            cellSide(owner[faceI]), cellSide(neighbour[faceI]),
            sensor[faceI], epsW[faceI], lowMachFace(-1, faceI),
            phi_[faceI], phiUp_[faceI], phiEp_[faceI]);
    }

    // boundary faces
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];
        const labelUList& faceCells = patch.faceCells();
        const vectorField& SfP = Sf.boundaryField()[patchI];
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
                const JSTSide N{
                    rhoN[faceI], rhoUN[faceI], UN[faceI], pN[faceI], rhoHN[faceI], cN[faceI],
                    d2RhoN[faceI], d2RhoUN[faceI], d2RhoHN[faceI]};
                calcJSTFaceFlux(
                    w.boundaryField()[patchI][faceI], wC.boundaryField()[patchI][faceI],
                    SfP[faceI], magSf.boundaryField()[patchI][faceI],
                    cellSide(faceCells[faceI]), N,
                    sensor.boundaryField()[patchI][faceI], epsW.boundaryField()[patchI][faceI],
                    lowMachFace(patchI, faceI),
                    phiP[faceI], phiUpP[faceI], phiEpP[faceI]);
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
                    rhoU_.boundaryField()[patchI][faceI],
                    U_.boundaryField()[patchI][faceI],
                    p_.boundaryField()[patchI][faceI],
                    rhoH.boundaryField()[patchI][faceI],
                    phiP[faceI], phiUpP[faceI], phiEpP[faceI]);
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
    const JSTSide& P,
    const JSTSide& N,
    const scalar& sensor,
    const scalar& epsW,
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
        In reverse AD, only the local Jacobian of the face fluxes is stored

    Input:
        w, wC: linear and central interpolation weights of P
        Sf, magSf: face area vector and its magnitude
        P, N: owner and neighbour side values
        sensor, epsW: shock sensor and weight dissipation of the face
        lowMachF: face values of the low Mach number preconditioner

    Output:
        phi, phiUp, phiEp: mass, momentum, and energy fluxes of the face
    */

    localJacobian_.start(w, wC, Sf, magSf, sensor, epsW, lowMachF.gamma, lowMachF.c2, lowMachF.e0);
    P.addInputs(localJacobian_);
    N.addInputs(localJacobian_);

    // linear interpolation of U and the spectral radius
    // specR = |U_f & n| + zeta*c_f, times |S|
    const scalar wN = 1.0 - w;
    const vector UF = w * P.U + wN * N.U;
    const scalar specRMagSf = (w * P.c + wN * N.c) * magSf + mag(UF & Sf);

    // JST dissipation coefficients plus the weight dissipation. R1 lumps
    // the 4th order dissipation into the 2nd order one
    scalar eps2 = jst_k2_ * sensor + epsW;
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

    // central fluxes minus the dissipation fluxes
    const scalar wCN = 1.0 - wC;
    const scalar UnP = P.U & Sf;
    const scalar UnN = N.U & Sf;
    phi = wC * (P.rhoU & Sf) + wCN * (N.rhoU & Sf) - specRMagSf * DRho;
    phiUp = wC * (P.rhoU * UnP + P.p * Sf) + wCN * (N.rhoU * UnN + N.p * Sf) - specRMagSf * DRhoU;
    phiEp = wC * P.rhoH * UnP + wCN * N.rhoH * UnN - specRMagSf * DRhoH;

    localJacobian_.finish(phi, phiUp, phiEp);
}

void DAResidualRhoJSTFoam::calcJSTBoundaryFlux(
    const vector& Sf,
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
        values, no dissipation flux. In reverse AD, only the local Jacobian
        of the face fluxes is stored
    */

    localJacobian_.start(Sf, rhoU, U, p, rhoH);

    const scalar Un = U & Sf;
    phi = rhoU & Sf;
    phiUp = rhoU * Un + p * Sf;
    phiEp = rhoH * Un;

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
    auto cellSide = [&](const label cellI) -> ViscousSide
    {
        return {muEff[cellI], alphaEff[cellI], U_[cellI], he_[cellI], gradU[cellI], gradHe[cellI]};
    };

    // internal faces
    forAll(owner, faceI)
    {
        subtractViscousFaceFlux(
            w[faceI], Sf[faceI], magSf[faceI], deltaCoeffs[faceI], corrVecs[faceI],
            cellSide(owner[faceI]), cellSide(neighbour[faceI]),
            phiUp_[faceI], phiEp_[faceI]);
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
                const ViscousSide N{
                    muEffN[faceI], alphaEffN[faceI], UN[faceI], heN[faceI], gradUN[faceI], gradHeN[faceI]};
                subtractViscousFaceFlux(
                    w.boundaryField()[patchI][faceI], Sf.boundaryField()[patchI][faceI],
                    magSf.boundaryField()[patchI][faceI], deltaCoeffs.boundaryField()[patchI][faceI],
                    corrVecs.boundaryField()[patchI][faceI],
                    cellSide(faceCells[faceI]), N,
                    phiUpP[faceI], phiEpP[faceI]);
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
                const ViscousSide b{
                    muEff.boundaryField()[patchI][faceI], alphaEff.boundaryField()[patchI][faceI],
                    U_.boundaryField()[patchI][faceI], he_.boundaryField()[patchI][faceI],
                    gradU.boundaryField()[patchI][faceI], gradHe.boundaryField()[patchI][faceI]};
                subtractViscousBoundaryFlux(
                    Sf.boundaryField()[patchI][faceI], magSf.boundaryField()[patchI][faceI],
                    b, snGradU[faceI], snGradHe[faceI],
                    phiUpP[faceI], phiEpP[faceI]);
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
