/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    This file is modified from OpenFOAM's source code
    src/TurbulenceModels/turbulenceModels/RAS/SpalartAllmaras/SpalartAllmaras.C

    OpenFOAM: The Open Source CFD Toolbox

    Copyright (C): 2011-2016 OpenFOAM Foundation

    OpenFOAM License:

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

#include "DASpalartAllmarasNEG.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

defineTypeNameAndDebug(DASpalartAllmarasNEG, 0);
addToRunTimeSelectionTable(DATurbulenceModel, DASpalartAllmarasNEG, dictionary);
// * * * * * * * * * * * * * * * * Constructors  * * * * * * * * * * * * * * //

DASpalartAllmarasNEG::DASpalartAllmarasNEG(
    const word modelType,
    const fvMesh& mesh,
    const DAOption& daOption)
    : DATurbulenceModel(modelType, mesh, daOption),
      // SA parameters
      sigmaNut_(dimensioned<scalar>::lookupOrAddToDict(
          "sigmaNut",
          this->coeffDict_,
          0.66666)),
      kappa_(dimensioned<scalar>::lookupOrAddToDict(
          "kappa",
          this->coeffDict_,
          0.41)),

      Cb1_(dimensioned<scalar>::lookupOrAddToDict(
          "Cb1",
          this->coeffDict_,
          0.1355)),
      Cb2_(dimensioned<scalar>::lookupOrAddToDict(
          "Cb2",
          this->coeffDict_,
          0.622)),
      Cw1_(Cb1_ / sqr(kappa_) + (1.0 + Cb2_) / sigmaNut_),
      Cw2_(dimensioned<scalar>::lookupOrAddToDict(
          "Cw2",
          this->coeffDict_,
          0.3)),
      Cw3_(dimensioned<scalar>::lookupOrAddToDict(
          "Cw3",
          this->coeffDict_,
          2.0)),
      Cv1_(dimensioned<scalar>::lookupOrAddToDict(
          "Cv1",
          this->coeffDict_,
          7.1)),
      Cv2_(dimensioned<scalar>::lookupOrAddToDict(
          "Cv2",
          this->coeffDict_,
          0.7)),
      Cv3_(dimensioned<scalar>::lookupOrAddToDict(
          "Cv3",
          this->coeffDict_,
          0.9)),
      Cn1_(dimensioned<scalar>::lookupOrAddToDict(
          "Cn1",
          this->coeffDict_,
          16.0)),
      // Augmented variables
      nuTilda_(const_cast<volScalarField&>(
          mesh.thisDb().lookupObject<volScalarField>("nuTilda"))),
      nuTildaRes_(
          IOobject(
              "nuTildaRes",
              mesh.time().timeName(),
              mesh,
              IOobject::NO_READ,
              IOobject::NO_WRITE),
          mesh,
          dimensionedScalar("nuTildaRes", dimensionSet(0, 0, 0, 0, 0, 0, 0), 0.0),
          zeroGradientFvPatchField<scalar>::typeName),
      y_(wallDist::New(mesh).y()),
      betaFINuTilda_(
          IOobject(
              "betaFINuTilda",
              mesh.time().timeName(),
              mesh,
              IOobject::READ_IF_PRESENT,
              IOobject::AUTO_WRITE),
          mesh,
          dimensionedScalar("betaFINuTilda", dimensionSet(0, 0, 0, 0, 0, 0, 0), 1.0),
          "zeroGradient"),
      psiNuTildaPC_(nullptr),
      dPsiNuTilda_("dPsiNuTilda", nuTilda_)
{
    // we need to reset the nuTildaRes's dimension based on the model type
    if (turbModelType_ == "incompressible")
    {
        nuTildaRes_.dimensions().reset(dimensionSet(0, 2, -2, 0, 0, 0, 0));
    }

    if (turbModelType_ == "compressible")
    {
        nuTildaRes_.dimensions().reset(dimensionSet(1, -1, -2, 0, 0, 0, 0));
    }
}

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

// SA member functions. these functions are copied from
// src/TurbulenceModels/turbulenceModels/RAS/SpalartAllmaras/SpalartAllmaras.C
tmp<volScalarField> DASpalartAllmarasNEG::chi() const
{
    // SA-neg: chi is clipped at zero because the standard SA functions (fv1, fv2) are only
    // used where nuTilda >= 0. This keeps them finite where nuTilda < 0 and gives fv1 = 0 there,
    // so nut = nuTilda * fv1 = 0
    return max(nuTilda_ / this->nu(), dimensionedScalar("chiMin", dimless, 0.0));
}

tmp<volScalarField> DASpalartAllmarasNEG::fv1(
    const volScalarField& chi) const
{
    const volScalarField chi3(pow3(chi));
    return chi3 / (chi3 + pow3(Cv1_));
}

tmp<volScalarField> DASpalartAllmarasNEG::fv2(
    const volScalarField& chi,
    const volScalarField& fv1) const
{
    return 1.0 - chi / (1.0 + chi * fv1);
}

tmp<volScalarField> DASpalartAllmarasNEG::Stilda(
    const volScalarField& chi,
    const volScalarField& fv1) const
{
    volScalarField Omega(::sqrt(2.0) * mag(skew(fvc::grad(U_))));

    // SA-neg: Stilda with the C1-smooth limiting (Allmaras et al. 2012, eq. 11-12)
    // where nuTilda >= 0, the vorticity Omega where nuTilda < 0
    const volScalarField posNuTilda(pos0(nuTilda_));
    const volScalarField Sbar(fv2(chi, fv1) * nuTilda_ / sqr(kappa_ * y_));
    // limited branch, used only where Sbar < -Cv2*Omega, so its denominator
    // (Cv3 - 2*Cv2)*Omega - Sbar > (Cv3 - Cv2)*Omega > 0 there
    const volScalarField limited(
        Omega
        + Omega * (sqr(Cv2_) * Omega + Cv3_ * Sbar)
            / max(
                (Cv3_ - 2.0 * Cv2_) * Omega - Sbar,
                dimensionedScalar("SMALL", Omega.dimensions(), SMALL)));
    const volScalarField unlimited(pos0(Sbar + Cv2_ * Omega));

    return (
        posNuTilda * (unlimited * (Omega + Sbar) + (1.0 - unlimited) * limited)
        + (1.0 - posNuTilda) * Omega);
}

tmp<volScalarField> DASpalartAllmarasNEG::fw(
    const volScalarField& Stilda) const
{
    volScalarField r(
        min(
            nuTilda_
                / (max(
                       Stilda,
                       dimensionedScalar("SMALL", Stilda.dimensions(), SMALL))
                   * sqr(kappa_ * y_)),
            scalar(10.0)));
    // SA-neg: r < 0 where nuTilda < 0 and pow6(r) may overflow. fw of these cells is
    // replaced by -1 below anyway
    r = max(r, dimensionedScalar("rMin", dimless, 0.0));
    r.boundaryFieldRef() == 0.0;

    const volScalarField g(r + Cw2_ * (pow6(r) - r));

    // SA-neg: standard fw where nuTilda >= 0, fw = -1 where nuTilda < 0 such that the
    // destruction term becomes +Cw1*(nuTilda/y)^2, which damps nuTilda toward zero
    const volScalarField posNuTilda(pos0(nuTilda_));

    return posNuTilda * g * pow((1.0 + pow6(Cw3_)) / (pow6(g) + pow6(Cw3_)), 1.0 / 6.0)
        - (1.0 - posNuTilda);
}

void DASpalartAllmarasNEG::calcStildaFw(
    const volTensorField& gradU,
    volScalarField::Internal& Stilda,
    volScalarField::Internal& fw) const
{
    /*
    Description:
        Compute Stilda and fw of the cells, same as the field functions chi,
        fv1, fv2, Stilda, and fw above (keep them consistent), but cell by
        cell, so that the reverse AD tape stores only one local Jacobian per
        cell instead of every intermediate field (DALocalJacobian).
        Cells with nuTilda < 0 use the SA-neg values Stilda = Omega and fw = -1.
        This significantly saves tape memory.

    Input:
        gradU: velocity gradient, e.g., DAUtility::cachedGrad(U_)

    Output:
        Stilda, fw: the cell values
    */

    const volScalarField nu(this->nu());
    const scalar Cv1 = Cv1_.value();
    const scalar Cw2 = Cw2_.value();
    const scalar Cw3 = Cw3_.value();
    const scalar Cv2 = Cv2_.value();
    const scalar Cv3 = Cv3_.value();
    const scalar kappa = kappa_.value();

    DALocalJacobian localJac;
    forAll(Stilda, cellI)
    {
        const scalar& nuTilda = nuTilda_[cellI];
        const scalar& y = y_[cellI];
        localJac.start(nuTilda, nu[cellI], gradU[cellI], y);

        const scalar Omega = ::sqrt(2.0) * mag(skew(gradU[cellI]));

        if (nuTilda >= 0)
        {
            // standard SA
            const scalar chi = nuTilda / nu[cellI];
            const scalar chi3 = pow3(chi);
            const scalar fv1 = chi3 / (chi3 + pow3(Cv1));
            const scalar fv2 = 1.0 - chi / (1.0 + chi * fv1);
            const scalar kappaY2 = sqr(kappa * y);
            // C1-smooth limiting of Stilda (Allmaras et al. 2012, eq. 11-12)
            const scalar Sbar = fv2 * nuTilda / kappaY2;
            // Assign separately because the two CoDiPack expressions have different types.
            if (Sbar >= -Cv2 * Omega)
            {
                Stilda[cellI] = Omega + Sbar;
            }
            else
            {
                Stilda[cellI] = Omega + Omega * (sqr(Cv2) * Omega + Cv3 * Sbar) / ((Cv3 - 2.0 * Cv2) * Omega - Sbar);
            }

            const scalar r = min(nuTilda / (max(Stilda[cellI], scalar(SMALL)) * kappaY2), scalar(10.0));
            const scalar g = r + Cw2 * (pow6(r) - r);
            fw[cellI] = g * pow((1.0 + pow6(Cw3)) / (pow6(g) + pow6(Cw3)), 1.0 / 6.0);
        }
        else
        {
            // SA-neg: production with Omega, destruction +Cw1*(nuTilda/y)^2
            Stilda[cellI] = Omega;
            fw[cellI] = -1.0;
        }

        localJac.finish(Stilda[cellI], fw[cellI]);
    }
}

void DASpalartAllmarasNEG::calcSourceJac(
    const volTensorField& gradU,
    const volScalarField::Internal& Stilda,
    const volScalarField::Internal& fw,
    volScalarField::Internal& sourceJac) const
{
    /*
    Description:
        Compute the part of -d(source)/d(nuTilda) that is missing in the implicit
        destruction term of nuTildaEqn, which only has Cw1*fw*nuTilda/y^2. Without it,
        the wall-distance terms are under-linearized, and the segregated nuTilda solve
        can overshoot near walls and flip between two states. As in ADflow (saSource),
        the vorticity part of the production stays explicit, because treating it
        implicitly reduces the diagonal dominance. Only non-negative values are added.
        Keep it consistent with calcStildaFw. It is used in the primal solve only.

    Input:
        gradU, Stilda, fw: see calcStildaFw

    Output:
        sourceJac: the cell values, divided by the density
    */

    const volScalarField nu(this->nu());
    const scalar Cv13 = pow3(Cv1_.value());
    const scalar Cv2 = Cv2_.value();
    const scalar Cv3 = Cv3_.value();
    const scalar Cb1 = Cb1_.value();
    const scalar Cw1 = Cw1_.value();
    const scalar Cw2 = Cw2_.value();
    const scalar Cw36 = pow6(Cw3_.value());
    const scalar kappa = kappa_.value();

    forAll(sourceJac, cellI)
    {
        const scalar nuTilda = nuTilda_[cellI];
        const scalar y2 = sqr(y_[cellI]);

        if (nuTilda < 0)
        {
            // SA-neg: the destruction is -Cw1*(nuTilda/y)^2, half of its derivative is missing
            sourceJac[cellI] = -Cw1 * nuTilda / y2;
            continue;
        }

        const scalar kappaY2 = sqr(kappa) * y2;
        const scalar Omega = ::sqrt(2.0) * mag(skew(gradU[cellI]));

        const scalar chi = nuTilda / nu[cellI];
        const scalar chi3 = pow3(chi);
        const scalar fv1 = chi3 / (chi3 + Cv13);
        const scalar fv2 = 1.0 - chi / (1.0 + chi * fv1);
        const scalar dFv1 = 3.0 * sqr(chi) * Cv13 / sqr(chi3 + Cv13);
        const scalar dFv2 = (sqr(chi) * dFv1 - 1.0) / (nu[cellI] * sqr(1.0 + chi * fv1));

        // d(Stilda)/d(nuTilda) of the two branches in calcStildaFw
        const scalar Sbar = fv2 * nuTilda / kappaY2;
        scalar dStilda = (fv2 + nuTilda * dFv2) / kappaY2;
        if (Sbar < -Cv2 * Omega)
        {
            const scalar num = sqr(Cv2) * Omega + Cv3 * Sbar;
            const scalar den = (Cv3 - 2.0 * Cv2) * Omega - Sbar;
            dStilda *= Omega * (Cv3 * den + num) / sqr(den);
        }

        // d(fw)/d(nuTilda), zero where r is clipped
        const scalar StildaPos = max(Stilda[cellI], scalar(SMALL));
        const scalar r = nuTilda / (StildaPos * kappaY2);
        scalar dFw = 0.0;
        if (r < 10.0)
        {
            const scalar g = r + Cw2 * (pow6(r) - r);
            const scalar g6 = pow6(g);
            const scalar dR = (1.0 - r * dStilda * kappaY2) / (StildaPos * kappaY2);
            const scalar dG = (1.0 + Cw2 * (6.0 * pow5(r) - 1.0)) * dR;
            dFw = pow((1.0 + Cw36) / (g6 + Cw36), 1.0 / 6.0) * Cw36 / (g6 + Cw36) * dG;
        }

        // production without the vorticity part: Cb1 * (Stilda - Omega) * nuTilda
        const scalar dProd = Cb1 * betaFINuTilda_[cellI] * (Stilda[cellI] - Omega + nuTilda * dStilda);
        const scalar destr = Cw1 * nuTilda / y2;
        const scalar dDestr = destr * (2.0 * fw[cellI] + nuTilda * dFw);

        sourceJac[cellI] = max(dDestr - dProd - destr * fw[cellI], scalar(0.0));
    }
}

tmp<volScalarField> DASpalartAllmarasNEG::DnuTildaEff() const
{
    // SA-neg: fn = (Cn1 + chi^3) / (Cn1 - chi^3) where nuTilda < 0 and fn = 1 where nuTilda >= 0,
    // which keeps the diffusivity positive. Using min(chi, 0) gives fn = 1 for nuTilda >= 0
    const volScalarField nu(this->nu());
    const volScalarField chiNeg3(pow3(min(nuTilda_ / nu, dimensionedScalar("chiMax", dimless, 0.0))));
    const volScalarField fn((Cn1_ + chiNeg3) / (Cn1_ - chiNeg3));

    return tmp<volScalarField>(
        new volScalarField("DnuTildaEff", (fn * nuTilda_ + nu) / sigmaNut_));
}

// Augmented functions
void DASpalartAllmarasNEG::correctModelStates(wordList& modelStates) const
{
    /*
    Description:
        Update the name in modelStates based on the selected physical model at runtime

    Example:
        In DAStateInfo, if the modelStates reads:
        
        modelStates = {"nut"}
        
        then for the SA model, calling correctModelStates(modelStates) will give:
    
        modelStates={"nuTilda"}
        
        while calling correctModelStates(modelStates) for the SST model will give 
        
        modelStates={"k","omega"}
        
        We don't udpate the names for the radiation model becasue users are 
        supposed to set modelStates={"G"}
    */

    // replace nut with nuTilda
    forAll(modelStates, idxI)
    {
        word stateName = modelStates[idxI];
        if (stateName == "nut")
        {
            modelStates[idxI] = "nuTilda";
        }
    }
}

void DASpalartAllmarasNEG::correctNut()
{
    /*
    Description:
        Update nut based on other turbulence variables and update the BCs
        Also update alphat if is present
    */

    const volScalarField chi(this->chi());
    const volScalarField fv1(this->fv1(chi));
    // SA-neg: chi is clipped at zero, so fv1 = 0 and nut = 0 where nuTilda < 0
    nut_ = nuTilda_ * fv1;

    nut_.correctBoundaryConditions();

    // this is basically BasicTurbulenceModel::correctNut();
    this->correctAlphat();

    return;
}

void DASpalartAllmarasNEG::correctBoundaryConditions()
{
    /*
    Description:
        Update turbulence variable boundary values
    */

    // correct the BCs for the perturbed fields
    nuTilda_.correctBoundaryConditions();
}

void DASpalartAllmarasNEG::updateIntermediateVariables()
{
    /*
    Description:
        Update nut based on nuTilda. Note: we need to update nut and its BC since we 
        may have perturbed other turbulence vars that affect the nut values
    */

    this->correctNut();
}

void DASpalartAllmarasNEG::correctStateResidualModelCon(List<List<word>>& stateCon) const
{
    /*
    Description:
        Update the original variable connectivity for the adjoint state 
        residuals in stateCon. Basically, we modify/add state variables based on the
        original model variables defined in stateCon.

    Input:
    
        stateResCon: the connectivity levels for a state residual, defined in Foam::DAJacCon

    Example:
        If stateCon reads:
        stateCon=
        {
            {"U", "p", "nut"},
            {"p"}
        }
    
        For the SA turbulence model, calling this function for will get a new stateCon
        stateCon=
        {
            {"U", "p", "nuTilda"},
            {"p"}
        }
    
        For the SST turbulence model, calling this function will give
        stateCon=
        {
            {"U", "p", "k", "omega"},
            {"p", "U"}
        }
        ***NOTE***: we add a extra level of U connectivity because nut is 
        related to grad(U), k, and omega in SST!
    */

    forAll(stateCon, idxI)
    {
        forAll(stateCon[idxI], idxJ)
        {
            word conStateName = stateCon[idxI][idxJ];
            if (conStateName == "nut")
            {
                stateCon[idxI][idxJ] = "nuTilda";
            }
        }
    }
}

void DASpalartAllmarasNEG::addModelResidualCon(HashTable<List<List<word>>>& allCon) const
{
    /*
    Description:
        Add the connectivity levels for all physical model residuals to allCon

    Input:
        allCon: the connectivity levels for all state residual, defined in DAJacCon

    Example:
        If stateCon reads:
        allCon=
        {
            "URes":
            {
               {"U", "p", "nut"},
               {"p"}
            }
        }
    
        For the SA turbulence model, calling this function for will get a new stateCon,
        something like this:
        allCon=
        {
            "URes":
            {
               {"U", "p", "nuTilda"},
               {"p"}
            },
            "nuTildaRes": 
            {
                {"U", "phi", "nuTilda"},
                {"U"}
            }
        }

    */

    word pName;

    if (mesh_.thisDb().foundObject<volScalarField>("p"))
    {
        pName = "p";
    }
    else if (mesh_.thisDb().foundObject<volScalarField>("p_rgh"))
    {
        pName = "p_rgh";
    }
    else
    {
        FatalErrorIn(
            "Neither p nor p_rgh was found in mesh.thisDb()!"
            "addModelResidualCon failed to setup turbulence residuals!")
            << exit(FatalError);
    }

    // NOTE: for compressible flow, it depends on rho so we need to add T and p
    if (turbModelType_ == "incompressible")
    {
        allCon.set(
            "nuTildaRes",
            {
                {"U", "nuTilda", "phi"}, // lv0
                {"U", "nuTilda"}, // lv1
                {"nuTilda"} // lv2
            });
    }
    else if (turbModelType_ == "compressible")
    {
        allCon.set(
            "nuTildaRes",
            {
                {"U", "T", pName, "nuTilda", "phi"}, // lv0
                {"U", "T", pName, "nuTilda"}, // lv1
                {"T", pName, "nuTilda"} // lv2
            });
    }
}

void DASpalartAllmarasNEG::correct(label printToScreen)
{
    /*
    Descroption:
        Solve the residual equations and update the state. This function will be called 
        by the DASolver. It is needed because we want to control the output frequency
        of the residual convergence every 100 steps. If using the correct from turbulence
        it will output residual every step which will be too much of information.
    */

    // We set the flag solveTurbState_ to 1 such that in the calcResiduals function
    // we will solve and update nuTilda
    solveTurbState_ = 1;
    dictionary dummyOptions;
    dummyOptions.set("printToScreen", printToScreen);
    this->calcResiduals(dummyOptions);
    // after it, we reset solveTurbState_ = 0 such that calcResiduals will not
    // update nuTilda when calling from the adjoint class, i.e., solveAdjoint from DASolver.
    solveTurbState_ = 0;
}

void DASpalartAllmarasNEG::calcResiduals(const dictionary& options)
{
    /*
    Descroption:
        If solveTurbState_ == 1, this function solve and update nuTilda, and 
        is the same as calling turbulence.correct(). If solveTurbState_ == 0,
        this function compute residuals for turbulence variables, e.g., nuTildaRes_

    Input:
        options.isPC: 1 means computing residuals for preconditioner matrix.
        This essentially use the first order scheme for div(phi,nuTilda)

        p_, U_, phi_, etc: State variables in OpenFOAM
    
    Output:
        nuTildaRes_: If solveTurbState_ == 0, update the residual field variable

        nuTilda_: If solveTurbState_ == 1, update nuTilda
    */

    // Copy and modify based on the "correct" function

    word divNuTildaScheme = "div(phi,nuTilda)";

    label isPC = 0;

    label printToScreen = options.lookupOrDefault("printToScreen", 0);

    if (!solveTurbState_)
    {
        isPC = options.getLabel("isPC");

        if (isPC)
        {
            divNuTildaScheme = "div(pc)";
        }
    }

    // Stilda and fw of the cells (the sources only use the cell values).
    // grad(U) is shared with the flow residual
    volScalarField::Internal Stilda(
        IOobject("Stilda", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE, false),
        mesh_,
        dimensionedScalar(dimless / dimTime, 0.0));
    volScalarField::Internal fw(
        IOobject("fw", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE, false),
        mesh_,
        dimensionedScalar(dimless, 0.0));
    const volTensorField& gradU = DAUtility::cachedGrad(U_);
    this->calcStildaFw(gradU, Stilda, fw);

    volScalarField rho = this->rho();

    tmp<fvScalarMatrix> nuTildaEqn(
        fvm::ddt(phase_, rho, nuTilda_)
            + fvm::div(phaseRhoPhi_, nuTilda_, divNuTildaScheme)
            - fvm::laplacian(phase_ * rho * DnuTildaEff(), nuTilda_)
            - Cb2_ / sigmaNut_ * phase_ * rho * magSqr(fvc::grad(nuTilda_))
        == Cb1_ * phase_() * rho() * Stilda * nuTilda_() * betaFINuTilda_()
            - fvm::Sp(Cw1_ * phase_() * rho() * fw * nuTilda_() / sqr(y_()), nuTilda_));

    if (solveTurbState_)
    {
        // Linearize the source terms with nuTilda. The implicit and explicit
        // parts cancel at convergence, so this does not change the solution
        volScalarField::Internal sourceJac(
            IOobject("sourceJac", mesh_.time().timeName(), mesh_, IOobject::NO_READ, IOobject::NO_WRITE, false),
            mesh_,
            dimensionedScalar(dimless / dimTime, 0.0));
        this->calcSourceJac(gradU, Stilda, fw, sourceJac);
        nuTildaEqn.ref() += fvm::Sp(phase_() * rho() * sourceJac, nuTilda_)
            - phase_() * rho() * sourceJac * nuTilda_();
    }

    nuTildaEqn.ref().relax();

    if (solveTurbState_)
    {
        // get the solver performance info such as initial
        // and final residuals
        SolverPerformance<scalar> solverNuTilda = solve(nuTildaEqn);

        DAUtility::primalResidualControl(solverNuTilda, printToScreen, "nuTilda", daGlobalVar_.primalMaxRes);

        DAUtility::boundVar(allOptions_, nuTilda_, printToScreen);
        nuTilda_.correctBoundaryConditions();

        // ***************** NOTE*****************
        // In the original SA, it is correctNut(fv1) and fv1 is not
        // updated based on the latest nuTilda. We use correctNut which
        // recompute fv1 with the latest nuTilda
        this->correctNut();
    }
    else
    {
        // calculate residuals
        nuTildaRes_ = nuTildaEqn.ref() & nuTilda_;
        // need to normalize residuals
        normalizeResiduals(nuTildaRes);
    }

    return;
}

tmp<fvScalarMatrix> DASpalartAllmarasNEG::nuTildaPCEqn(const word varName)
{
    /*
    Description:
        return the (relaxed) fvMatrix of nuTilda with the div(pc) scheme, used by
        getFvMatrixFields and getFvMatrixCoupledCoeffs to compute the preconditioner matrix
    */

    if (varName != "nuTilda")
    {
        FatalErrorIn(
            "varName not valid. It has to be nuTilda")
            << exit(FatalError);
    }

    const volScalarField chi(this->chi());
    const volScalarField fv1(this->fv1(chi));

    const volScalarField Stilda(this->Stilda(chi, fv1));

    volScalarField rho = this->rho();

    tmp<fvScalarMatrix> nuTildaEqn(
        fvm::ddt(phase_, rho, nuTilda_)
            + fvm::div(phaseRhoPhi_, nuTilda_, "div(pc)")
            - fvm::laplacian(phase_ * rho * DnuTildaEff(), nuTilda_)
            - Cb2_ / sigmaNut_ * phase_ * rho * magSqr(fvc::grad(nuTilda_))
        == Cb1_ * phase_ * rho * Stilda * nuTilda_ * betaFINuTilda_
            - fvm::Sp(Cw1_ * phase_ * rho * fw(Stilda) * nuTilda_ / sqr(y_), nuTilda_));

    nuTildaEqn.ref().relax();

    return nuTildaEqn;
}

void DASpalartAllmarasNEG::getFvMatrixFields(
    const word varName,
    scalarField& diag,
    scalarField& upper,
    scalarField& lower)
{
    /*
    Description:
        return the diag(), upper(), and lower() scalarFields from the turbulence model's fvMatrix
        this will be use to compute the preconditioner matrix
    */

    tmp<fvScalarMatrix> nuTildaEqn(this->nuTildaPCEqn(varName));

    diag = nuTildaEqn().D();
    upper = nuTildaEqn().upper();
    lower = nuTildaEqn().lower();
}

void DASpalartAllmarasNEG::getFvMatrixCoupledCoeffs(
    const word varName,
    List<scalarField>& coupledCoeffs)
{
    /*
    Description:
        return the boundaryCoeffs of the coupled (processor) patches of the same fvMatrix as
        getFvMatrixFields (empty for the other patches). The coefficient of the neighbour cell
        across a coupled face is -boundaryCoeffs (see fvMatrix::operator&)
    */

    tmp<fvScalarMatrix> nuTildaEqn(this->nuTildaPCEqn(varName));

    coupledCoeffs.setSize(mesh_.boundary().size());
    forAll(mesh_.boundary(), patchI)
    {
        if (mesh_.boundary()[patchI].coupled())
        {
            coupledCoeffs[patchI] = nuTildaEqn().boundaryCoeffs()[patchI];
        }
        else
        {
            coupledCoeffs[patchI].clear();
        }
    }
}

void DASpalartAllmarasNEG::solveAdjointFP(
    const word varName,
    const scalarList& rhs,
    scalarList& dPsi)
{
    if (varName != "nuTilda")
    {
        FatalErrorIn(
            "varName not valid. It has to be nuTilda")
            << exit(FatalError);
    }

    const fvSolution& myFvSolution = mesh_.thisDb().lookupObject<fvSolution>("fvSolution");
    dictionary solverDictNuTilda = myFvSolution.subDict("solvers").subDict("nuTilda");

    // solve the fvMatrixT field with given rhs and solution
    if (!psiNuTildaPC_)
    {
        dPsiNuTilda_ == nuTilda_;
        const volScalarField chi(this->chi());
        const volScalarField fv1(this->fv1(chi));

        const volScalarField Stilda(this->Stilda(chi, fv1));

        volScalarField rho = this->rho();

        // for the PC, we need only fvm:: terms
        psiNuTildaPC_.reset(new fvScalarMatrix(
            fvm::ddt(phase_, rho, dPsiNuTilda_)
            + fvm::div(phaseRhoPhi_, dPsiNuTilda_, "div(phi,nuTilda)")
            - fvm::laplacian(phase_ * rho * DnuTildaEff(), dPsiNuTilda_)
            - Cb2_ / sigmaNut_ * phase_ * rho * magSqr(fvc::grad(dPsiNuTilda_))
            + fvm::Sp(Cw1_ * phase_ * rho * fw(Stilda) * dPsiNuTilda_ / sqr(y_), dPsiNuTilda_)));

        psiNuTildaPC_->relax();

        DAUtility::swapLists<scalar>(psiNuTildaPC_->upper(), psiNuTildaPC_->lower());

        // make sure the boundary contribution to source hrs is zero
        forAll(dPsiNuTilda_.boundaryField(), patchI)
        {
            forAll(dPsiNuTilda_.boundaryField()[patchI], faceI)
            {
                psiNuTildaPC_->boundaryCoeffs()[patchI][faceI] = 0.0;
            }
        }
    }

    // force to use zeros as the initial guess
    forAll(dPsiNuTilda_, cellI)
    {
        dPsiNuTilda_[cellI] = 0.0;
    }

    // set the rhs
    forAll(psiNuTildaPC_->source(), cellI)
    {
        psiNuTildaPC_->source()[cellI] = rhs[cellI];
    }

    // solve
    psiNuTildaPC_->solve(solverDictNuTilda);

    // return the solution
    forAll(dPsiNuTilda_, cellI)
    {
        dPsi[cellI] = dPsiNuTilda_[cellI];
    }
}

void DASpalartAllmarasNEG::getTurbSourceJacobian(
    const word varName,
    scalarField& dSdVar) const
{
    /*
    Description:
        Approximate derivative of the net source (production - destruction)
        per unit volume wrt nuTilda, with Stilda and fw frozen:
            d(P - D)/d(nuTilda) = phase*rho*(Cb1*beta*Stilda - 2*Cw1*fw*nuTilda/y^2)
        It is positive where the source alone makes nuTilda grow (a locally
        unstable pseudo-time mode). Used by the ANK solver of DANewtonKrylov
        to limit the local pseudo time step of nuTilda
    */

    if (varName != "nuTilda")
    {
        FatalErrorIn("getTurbSourceJacobian")
            << "varName not valid. It has to be nuTilda"
            << exit(FatalError);
    }

    const volScalarField chi(this->chi());
    const volScalarField fv1(this->fv1(chi));
    const volScalarField Stilda(this->Stilda(chi, fv1));
    const volScalarField fw(this->fw(Stilda));
    const volScalarField rho = this->rho();

    forAll(dSdVar, cellI)
    {
        dSdVar[cellI] =
            phase_[cellI] * rho[cellI]
            * (Cb1_.value() * betaFINuTilda_[cellI] * Stilda[cellI]
               - 2.0 * Cw1_.value() * fw[cellI] * nuTilda_[cellI] / sqr(y_[cellI]));
    }
}

void DASpalartAllmarasNEG::getTurbProdOverDestruct(volScalarField& PoD) const
{
    /*
    Description:
        Return the value of the production over destruction term from the turbulence model 
    */

    const volScalarField chi(this->chi());
    const volScalarField fv1(this->fv1(chi));

    const volScalarField Stilda(this->Stilda(chi, fv1));

    volScalarField rho = this->rho();

    volScalarField P = Cb1_ * phase_ * rho * Stilda * nuTilda_;
    volScalarField D = Cw1_ * phase_ * rho * fw(Stilda) * sqr(nuTilda_ / y_);

    forAll(P, cellI)
    {
        PoD[cellI] = P[cellI] / (D[cellI] + P[cellI] + 1e-16);
    }
}

void DASpalartAllmarasNEG::getTurbConvOverProd(volScalarField& CoP) const
{
    /*
    Description:
        Return the value of the convective over production term from the turbulence model 
    */

    const volScalarField chi(this->chi());
    const volScalarField fv1(this->fv1(chi));

    const volScalarField Stilda(this->Stilda(chi, fv1));

    volScalarField rho = this->rho();

    volScalarField P = Cb1_ * phase_ * rho * Stilda * nuTilda_;
    volScalarField C = fvc::div(phaseRhoPhi_, nuTilda_);

    forAll(P, cellI)
    {
        CoP[cellI] = C[cellI] / (P[cellI] + C[cellI] + 1e-16);
    }
}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// ************************************************************************* //
