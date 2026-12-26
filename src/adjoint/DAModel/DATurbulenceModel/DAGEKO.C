/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2026 Keysight Technologies
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

\*---------------------------------------------------------------------------*/

// Adapted from OpenFOAM v2606 GEKO for DAFoam v5.

#include "DAGEKO.H"
#include "wallDist.H"
#include "bound.H"

namespace Foam
{

defineTypeNameAndDebug(DAGEKO, 0);
addToRunTimeSelectionTable(DATurbulenceModel, DAGEKO, dictionary);

DAGEKO::DAGEKO(const word modelType, const fvMesh& mesh, const DAOption& daOption)
    : DATurbulenceModel(modelType, mesh, daOption),
      gekoCoeffs_(coeffDict_.optionalSubDict("GEKOCoeffs")),
      wallDistanceFree_(gekoCoeffs_.getOrDefault<Switch>("wallDistanceFree", false)),
      productionLimiter_(gekoCoeffs_.getOrDefault<Switch>("productionLimiter", true)),
      katoLaunder_(gekoCoeffs_.getOrDefault<Switch>("katoLaunder", false)),
      writeCalibrationFields_(gekoCoeffs_.getOrDefault<Switch>("writeCalibrationFields", false)),
      machineLearning_(gekoCoeffs_.getOrDefault<Switch>("machineLearning", false)),
      Cmu_("Cmu", dimless, 0.09, gekoCoeffs_),
      Comega2_("Comega2", dimless, 0.083, gekoCoeffs_),
      sigmakTilde_("sigmakTilde", dimless, 1.0, gekoCoeffs_),
      sigmaOmegaTilde_("sigmaOmegaTilde", dimless, 1.17, gekoCoeffs_),
      CRealize_("CRealize", dimless, 1.0 / Foam::sqrt(scalar(3)), gekoCoeffs_),
      kappa_("kappa", dimless, 0.41, gekoCoeffs_),
      CFbTurb_("CFbTurb", dimless, 2.0, gekoCoeffs_),
      CFbLam_("CFbLam", dimless, 1.0, gekoCoeffs_),
      Aplus_("Aplus", dimless, 15.0, gekoCoeffs_),
      Cc1_("Cc1", dimless, 1.7, gekoCoeffs_),
      Cc2_("Cc2", dimless, 1.4, gekoCoeffs_),
      CPKlim_("CPKlim", dimless, 10.0, gekoCoeffs_),
      k_(mesh.lookupObjectRef<volScalarField>("k")),
      omega_(mesh.lookupObjectRef<volScalarField>("omega")),
      kRes_(IOobject("kRes", mesh.time().timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
            mesh,
            dimensionedScalar(rhoDimensions() * k_.dimensions() / dimTime, 0.0),
            "zeroGradient"),
      omegaRes_(IOobject("omegaRes", mesh.time().timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
                mesh,
                dimensionedScalar(rhoDimensions() * omega_.dimensions() / dimTime, 0.0),
                "zeroGradient"),
      G_(IOobject(IOobject::scopedName(modelType, "G"), mesh.time().timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
         mesh,
         dimensionedScalar(k_.dimensions() / dimTime, 0.0)),
      constrainOmegaNearWall_(daOption.getOption<word>("solverName") == "DARhoJSTFoam"),
      CSEP_(
          IOobject("CSEP", mesh.time().timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
          mesh,
          dimensionedScalar("Csep", dimless, 1.75, gekoCoeffs_)),
      CNW_(
          IOobject("CNW", mesh.time().timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
          mesh,
          dimensionedScalar("Cnw", dimless, 0.5, gekoCoeffs_)),
      CMIX_(
          IOobject("CMIX", mesh.time().timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
          mesh,
          dimensionedScalar("Cmix", dimless, 0.0, gekoCoeffs_)),
      CJET_(
          IOobject("CJET", mesh.time().timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
          mesh,
          dimensionedScalar("Cjet", dimless, 1.0, gekoCoeffs_))
{
    // Only omega wall functions can overwrite the adjacent cell values.
    label nFaces = 0;
    forAll(omega_.boundaryField(), patchI)
    {
        const auto& patch = omega_.boundaryField()[patchI];
        if (patch.type() == "omegaWallFunction")
        {
            wallPatches_.append(patchI);
            nFaces += patch.size();
        }
    }
    omegaNearWall_.setSize(nFaces);
    if (constrainOmegaNearWall_)
    {
        // Use the same face ordering for the saved state and the wall target.
        omegaNearWallCells_.setSize(nFaces);
        omegaNearWallTarget_.setSize(nFaces);
        label face = 0;
        for (const label patchI : wallPatches_)
        {
            for (const label cellI : mesh_.boundary()[patchI].faceCells())
            {
                omegaNearWallCells_[face++] = cellI;
            }
        }
        omegaSourceSlope_.setSize(mesh_.nCells(), 0.0);
    }

    if (Cmu_.value() <= 0 || Comega2_.value() <= 0 || sigmakTilde_.value() <= 0
        || sigmaOmegaTilde_.value() <= 0 || CRealize_.value() <= 0 || kappa_.value() <= 0 || Aplus_.value() <= 0)
    {
        FatalErrorInFunction << "GEKO requires positive Cmu, Comega2, sigmakTilde, sigmaOmegaTilde, CRealize, kappa and Aplus" << exit(FatalError);
    }
    if (min(CSEP_).value() < SMALL)
    {
        FatalErrorInFunction << "GEKO requires positive CSEP" << exit(FatalError);
    }

    // Read the optional dimensionless source fields only when requested.
    if (machineLearning_)
    {
        CkPtr_.reset(new volScalarField(
            IOobject("Ck", mesh.time().timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
            mesh,
            dimensionedScalar(dimless, 0.0)));
        ComegaPtr_.reset(new volScalarField(
            IOobject("Comega", mesh.time().timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
            mesh,
            dimensionedScalar(dimless, 0.0)));
    }
}

void DAGEKO::correctModelStates(wordList& modelStates) const
{
    forAll(modelStates, stateI)
    {
        if (modelStates[stateI] == "nut")
        {
            modelStates[stateI] = "omega";
            modelStates.append("k");
            break;
        }
    }
}

void DAGEKO::correctStateResidualModelCon(List<List<word>>& stateCon) const
{
    // GEKO viscosity depends on local k and omega and on the velocity gradient.
    forAll(stateCon, level)
    {
        const label index = stateCon[level].find("nut");
        if (index < 0)
        {
            continue;
        }
        if (level + 1 == stateCon.size())
        {
            FatalErrorInFunction << "GEKO requires one velocity stencil level beyond nut" << exit(FatalError);
        }
        stateCon[level][index] = "omega";
        stateCon[level].append("k");
        for (label i = level; i <= level + 1; ++i)
        {
            if (!stateCon[i].found("U"))
            {
                stateCon[i].append("U");
            }
        }
    }
}

void DAGEKO::addModelResidualCon(HashTable<List<List<word>>>& allCon) const
{
    // Include the second ring for gradient and diffusion stencils.
    wordList states({"U", "omega", "k"});
    if (turbModelType_ == "compressible")
    {
        states.append("T");
        states.append(mesh_.foundObject<volScalarField>("p") ? "p" : "p_rgh");
    }
    List<wordList> stencil(3, states);
    stencil[0].append("phi");
    allCon.set("omegaRes", stencil);
    allCon.set("kRes", stencil);
}

void DAGEKO::correctBoundaryConditions()
{
    k_.correctBoundaryConditions();
}

void DAGEKO::correctOmegaBoundaryConditions()
{
    // Wall functions update G and may overwrite perturbed cell values.
    label face = 0;
    for (const label patchI : wallPatches_)
    {
        for (const label cellI : mesh_.boundary()[patchI].faceCells())
        {
            omegaNearWall_[face++] = omega_[cellI];
        }
    }
    omega_.correctBoundaryConditions();
    if (constrainOmegaNearWall_)
    {
        // Capture the state-dependent wall value before restoring the Newton iterate.
        forAll(omegaNearWallCells_, i)
        {
            omegaNearWallTarget_[i] = omega_[omegaNearWallCells_[i]];
        }
    }
    setOmegaNearWall();
}

void DAGEKO::setOmegaNearWall()
{
    // Match DAFoam's zero-gradient wall treatment for residual differentiation.
    label face = 0;
    for (const label patchI : wallPatches_)
    {
        auto& patch = omega_.boundaryFieldRef()[patchI];
        const auto& cells = mesh_.boundary()[patchI].faceCells();
        forAll(cells, i)
        {
            omega_[cells[i]] = omegaNearWall_[face++];
            patch[i] = omega_[cells[i]];
        }
    }
}

void DAGEKO::updateIntermediateVariables()
{
    correctNut();
}

void DAGEKO::correct(label printToScreen)
{
    dictionary options;
    options.set("printToScreen", printToScreen);
    assemble(options, word::null, true);
}

void DAGEKO::correctNut()
{
    // A16. Limit the time scale using the strain magnitude.
    const volTensorField& gradU = DAUtility::cachedGrad(U_);
    const volScalarField S(sqrt(2 * magSqr(symm(gradU))));
    nut_ = k_ / max(omega_, S / CRealize_);
    nut_.correctBoundaryConditions();
    correctAlphat();
}

tmp<volScalarField> DAGEKO::production(
    const volScalarField& S,
    const volScalarField& rotation,
    volScalarField& G) const
{
    // A4 and A15. Only the k equation uses the limited production.
    if (katoLaunder_)
    {
        G = nut_ * S * rotation;
    }
    else
    {
        G = nut_ * sqr(S);
    }
    tmp<volScalarField> Pomega = G / max(nut_ + 0.001 * nu(), dimensionedScalar(nut_.dimensions(), SMALL));
    if (productionLimiter_)
    {
        G = min(G, CPKlim_ * Cmu_ * k_ * omega_);
    }
    return Pomega;
}

void DAGEKO::calcResiduals(const dictionary& options)
{
    assemble(options, word::null);
}

tmp<fvScalarMatrix> DAGEKO::assemble(const dictionary& options, const word& matrixName, bool solveTurbState)
{
    if (!matrixName.empty() && matrixName != "k" && matrixName != "omega")
    {
        FatalErrorInFunction << "Unknown GEKO matrix " << matrixName << exit(FatalError);
    }

    // Matrix extraction and PC residuals use the same low-order convection.
    const bool isPC = !matrixName.empty() || (!solveTurbState && options.getLabel("isPC"));
    const label printToScreen = options.lookupOrDefault("printToScreen", 0);
    const volScalarField rho(this->rho());
    const volScalarField nu(this->nu());
    const volTensorField& gradU = DAUtility::cachedGrad(U_);
    const volScalarField S(sqrt(2 * magSqr(symm(gradU))));
    const volScalarField rotation(sqrt(2 * magSqr(skew(gradU))));
    volScalarField& G = G_;
    const volScalarField Pomega(production(S, rotation, G));

    // Update wall production while preserving perturbed states for the adjoint.
    if (solveTurbState)
    {
        // The last residual evaluation leaves the wall patches flagged as updated and
        // manipulated, which would skip the wall values of omega here. Clear the flags first.
        omega_.correctBoundaryConditions();
        omega_.boundaryFieldRef().updateCoeffs();
    }
    else
    {
        correctOmegaBoundaryConditions();
    }
    omega_.boundaryFieldRef().evaluateCoupled<void>();

    // A8 and A17-A18. The wall-distance-free variant uses unit blending.
    volScalarField blend(IOobject("FBlend", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE, false),
                         mesh_,
                         dimensionedScalar(dimless, 1.0));
    if (!wallDistanceFree_)
    {
        const volScalarField& y = wallDist::New(mesh_).y();
        const volScalarField length(sqrt(max(k_, CFbLam_ * nu * omega_)) / (Cmu_ * omega_));
        blend = tanh(pow4(CFbTurb_ * length / y));
        blend.correctBoundaryConditions();
    }
    const volScalarField offset((CSEP_ - scalar(1)) * blend);
    const volScalarField sigmaK(max(sigmakTilde_ * (scalar(1) + 0.25 * offset), dimensionedScalar(dimless, SMALL)));
    const volScalarField sigmaOmega(max(sigmaOmegaTilde_ * (scalar(1) + offset), dimensionedScalar(dimless, SMALL)));
    const volScalarField Comega1((Comega2_ - sqr(kappa_) * Foam::sqrt(Cmu_.value()) / sigmaOmega) / Cmu_);

    // A9-A14. Separation, jet and free-shear calibration.
    const volScalarField fD(scalar(1) / (scalar(1) + sqr(k_ / (kappa_ * omega_ * nu * Aplus_))));
    volScalarField FSEP("FSEP", scalar(1) + fD * 0.2454 * Foam::pow(CSEP_, scalar(-0.803)) * offset);
    const volScalarField ratio(min(min(S, rotation), omega_) / (0.3 * omega_));
    volScalarField FJET("FJET", 0.5 * (scalar(1) + tanh(4.0 * ((ratio - scalar(0.9)) / 0.15 - scalar(0.5)))));
    volScalarField FMIX("FMIX", FSEP + (CMIX_ + 0.13 * CJET_ * (FJET - scalar(1))) * (scalar(1) - blend));

    // A6 and A11-A12. Only non-positive cross diffusion needs the near-wall factor.
    const volScalarField CD(rho * (scalar(2) / sigmaOmega) * (fvc::grad(k_) & fvc::grad(omega_)) / omega_);
    const volScalarField destruction(Comega2_ * FMIX * rho * sqr(omega_));
    volScalarField FNW("FNW", blend);
    forAll(FNW, cellI)
    {
        FNW[cellI] = 1.0;
        if (CD[cellI] <= 0)
        {
            const scalar limit = destruction[cellI] / max(destruction[cellI], 2 * CD[cellI]);
            FNW[cellI] = (CNW_[cellI] - (Cc1_.value() + Cc2_.value() * CNW_[cellI]) * fD[cellI]) * limit;
        }
    }

    // ANK requests the source slopes immediately after the base residual.
    // Freeze the gradients and calibration functions as in the SST approximation.
    if (constrainOmegaNearWall_ && !isPC && !solveTurbState)
    {
        forAll(omegaSourceSlope_, cellI)
        {
            const scalar w = omega_[cellI];
            const scalar shift = 0.001 * nu[cellI];
            const scalar denom = nut_[cellI] + shift;
            // Pomega is proportional to nut/(nut + shift). The realizability
            // limiter makes nut independent of omega on the strain-limited branch.
            scalar dPomega = 0.0;
            if (w > S[cellI] / CRealize_.value())
            {
                dPomega = -Pomega[cellI] / w;
                if (denom > SMALL)
                {
                    dPomega *= shift / denom;
                }
            }
            scalar sink = Comega2_.value() * FMIX[cellI];
            if (machineLearning_)
            {
                sink -= ComegaPtr_()[cellI];
            }
            // CD already includes density and one inverse power of omega.
            omegaSourceSlope_[cellI] = phase_[cellI]
                * (rho[cellI] * (Comega1[cellI] * dPomega - 2.0 * sink * w)
                   - FNW[cellI] * CD[cellI] / w);
        }
        // Wall rows impose a constraint and contain no transport source.
        for (const label cellI : omegaNearWallCells_)
        {
            omegaSourceSlope_[cellI] = 0.0;
        }
    }

    // A2. Use the same implicit sinks for the primal and preconditioner.
    tmp<fvScalarMatrix> omegaEqn(
        fvm::ddt(phase_, rho, omega_)
            + fvm::div(phaseRhoPhi_, omega_, isPC ? "div(pc)" : "div(phi,omega)")
            - fvm::laplacian(phase_ * rho * (nu + nut_ / sigmaOmega), omega_)
        == phase_ * rho * Comega1 * Pomega
            - fvm::Sp(phase_ * rho * Comega2_ * FMIX * omega_, omega_)
            + phase_ * FNW * CD);
    if (machineLearning_)
    {
        omegaEqn.ref() -= phase_ * rho * ComegaPtr_() * sqr(omega_);
    }
    omegaEqn.ref().relax();
    omegaEqn.ref().boundaryManipulate(omega_.boundaryFieldRef());
    if (!solveTurbState)
    {
        if (constrainOmegaNearWall_)
        {
            // Both residual and PC need diagonal rows for omega - omegaWall.
            // setValues also changes omega, so restore the iterate afterwards.
            omegaEqn.ref().setValues(omegaNearWallCells_, omegaNearWallTarget_);
        }
        setOmegaNearWall();
    }
    if (matrixName == "omega")
    {
        return omegaEqn;
    }
    if (solveTurbState)
    {
        const SolverPerformance<scalar> perf = solve(omegaEqn);
        DAUtility::primalResidualControl(perf, printToScreen, "omega", daGlobalVar_.primalMaxRes);
        DAUtility::boundVar(allOptions_, omega_, printToScreen);
        bound(omega_, omegaMin_);
    }
    else if (matrixName.empty())
    {
        omegaRes_ = omegaEqn() & omega_;
        normalizeResiduals(omegaRes);
    }

    // A1. The primal k sink uses the newly solved omega.
    tmp<fvScalarMatrix> kEqn(
        fvm::ddt(phase_, rho, k_)
            + fvm::div(phaseRhoPhi_, k_, isPC ? "div(pc)" : "div(phi,k)")
            - fvm::laplacian(phase_ * rho * (nu + nut_ / sigmaK), k_)
        == phase_ * rho * G
            - fvm::Sp(phase_ * rho * Cmu_ * omega_, k_));
    if (machineLearning_)
    {
        kEqn.ref() -= phase_ * rho * CkPtr_() * k_ * omega_;
    }
    kEqn.ref().relax();
    kEqn.ref().boundaryManipulate(k_.boundaryFieldRef());
    if (matrixName == "k")
    {
        return kEqn;
    }
    if (solveTurbState)
    {
        const SolverPerformance<scalar> perf = solve(kEqn);
        DAUtility::primalResidualControl(perf, printToScreen, "k", daGlobalVar_.primalMaxRes);
        DAUtility::boundVar(allOptions_, k_, printToScreen);
        bound(k_, kMin_);
        correctNut();

        // Diagnostic writes must never occur during differentiation.
        if (writeCalibrationFields_ && mesh_.time().writeTime())
        {
            for (auto* field : {&blend, &FSEP, &FNW, &FMIX, &FJET})
            {
                field->correctBoundaryConditions();
                field->write();
            }
        }
    }
    else
    {
        kRes_ = kEqn() & k_;
        normalizeResiduals(kRes);
    }
    return tmp<fvScalarMatrix>();
}

void DAGEKO::getFvMatrixFields(
    const word varName,
    scalarField& diag,
    scalarField& upper,
    scalarField& lower)
{
    tmp<fvScalarMatrix> eqn = assemble(dictionary(), varName);
    diag = eqn().D();
    upper = eqn().upper();
    lower = eqn().lower();
}

void DAGEKO::getFvMatrixCoupledCoeffs(
    const word varName,
    List<scalarField>& coupledCoeffs)
{
    tmp<fvScalarMatrix> eqn = assemble(dictionary(), varName);
    coupledCoeffs.setSize(mesh_.boundary().size());
    forAll(mesh_.boundary(), patchI)
    {
        coupledCoeffs[patchI].clear();
        if (mesh_.boundary()[patchI].coupled())
        {
            coupledCoeffs[patchI] = eqn().boundaryCoeffs()[patchI];
        }
    }
}

void DAGEKO::getTurbSourceJacobian(const word varName, scalarField& dSdVar) const
{
    if (!constrainOmegaNearWall_)
    {
        // Other solvers retain the default turbulence source treatment.
        DATurbulenceModel::getTurbSourceJacobian(varName, dSdVar);
        return;
    }
    if (varName == "omega")
    {
        dSdVar = omegaSourceSlope_;
        return;
    }
    if (varName != "k")
    {
        FatalErrorInFunction << "Unknown GEKO variable " << varName << exit(FatalError);
    }

    // Both limiter branches are linear in k at frozen strain and omega.
    // omegaWallFunction replaces G by a sqrt(k) term at fixed wall viscosity.
    const volScalarField rho(this->rho());
    const auto sourceSlope = [&](const label cellI, const scalar exponent) -> scalar {
        scalar sink = Cmu_.value();
        if (machineLearning_)
        {
            sink -= CkPtr_()[cellI];
        }
        return phase_[cellI] * rho[cellI]
            * (exponent * G_[cellI] / max(k_[cellI], VSMALL) - sink * omega_[cellI]);
    };
    forAll(dSdVar, cellI)
    {
        dSdVar[cellI] = sourceSlope(cellI, 1.0);
    }
    // Assign rather than accumulate so corner cells get the same slope.
    for (const label cellI : omegaNearWallCells_)
    {
        dSdVar[cellI] = sourceSlope(cellI, 0.5);
    }
}

void DAGEKO::getTurbProdTerm(volScalarField& prodTerm) const
{
    // Recompute production at the current state for field inversion diagnostics.
    const volTensorField& gradU = DAUtility::cachedGrad(U_);
    const volScalarField S(sqrt(2 * magSqr(symm(gradU))));
    const volScalarField rotation(sqrt(2 * magSqr(skew(gradU))));
    volScalarField G("Gdiagnostic", nut_ * sqr(S));
    production(S, rotation, G);
    prodTerm = phase_ * rho() * G;
}

void DAGEKO::getTurbProdOverDestruct(volScalarField& PoD) const
{
    volScalarField P("Pdiagnostic", phase_ * rho() * Cmu_ * omega_ * k_);
    const volScalarField D("Ddiagnostic", P);
    getTurbProdTerm(P);
    forAll(P, cellI)
    {
        PoD[cellI] = P[cellI] / (D[cellI] + P[cellI] + 1e-16);
    }
}

void DAGEKO::getTurbConvOverProd(volScalarField& CoP) const
{
    const volScalarField C(fvc::div(phaseRhoPhi_, k_));
    volScalarField P("Pdiagnostic", C);
    getTurbProdTerm(P);
    forAll(P, cellI)
    {
        CoP[cellI] = C[cellI] / (P[cellI] + C[cellI] + 1e-16);
    }
}

} // End namespace Foam
