/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
    Child class for the SpalartAllmaras model with the negative nuTilda
    modification (SA-neg), see Allmaras, Johnson, and Spalart, "Modifications
    and Clarifications for the Implementation of the Spalart-Allmaras Turbulence
    Model", ICCFD7-1902, 2012.

    The discrete SA equation may want nuTilda slightly below zero at a few cells,
    e.g., shock feet or cells with a poor wall distance. Clipping nuTilda at zero
    then stalls the Newton solver because the clipped field never satisfies the
    discrete equations. SA-neg allows nuTilda < 0 and damps it back toward zero.
    Where nuTilda >= 0, it is the standard SA model. Where nuTilda < 0:
        production:   Cb1*Omega*nuTilda (Omega instead of Stilda)
        destruction:  +Cw1*(nuTilda/y)^2 (fw = -1), which damps nuTilda toward zero
        diffusivity:  (nu + fn*nuTilda)/sigmaNut, fn = (Cn1 + chi^3)/(Cn1 - chi^3) > 0
        nut:          0, so these cells act as laminar for the flow equations
    Where nuTilda >= 0, Stilda uses the C1-smooth limiting of the same paper (eq. 11-12)
    instead of max(Stilda, Cs*Omega), whose kink slows down the Newton solver:
        Sbar = fv2*nuTilda/(kappa*y)^2
        Stilda = Omega + Sbar                                            if Sbar >= -Cv2*Omega
        Stilda = Omega + Omega*(Cv2^2*Omega + Cv3*Sbar)/((Cv3 - 2*Cv2)*Omega - Sbar)  otherwise

    To use it, set in constant/turbulenceProperties
        RAS
        {
            RASModel SpalartAllmarasNEG;
            Cn1      16; // optional, default 16
        }
    and set a negative nuTildaMin (e.g., -1e16) in primalVarBounds, otherwise nuTilda
    is still bounded at nuTildaMin and SA-neg behaves the same as the standard SA

    This file is modified from OpenFOAM's source code
    src/TurbulenceModels/turbulenceModels/RAS/SpalartAllmaras/SpalartAllmaras.H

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

#ifndef DASpalartAllmarasNEG_H
#define DASpalartAllmarasNEG_H

#include "DATurbulenceModel.H"
#include "DALocalJacobian.H"
#include "addToRunTimeSelectionTable.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                       Class DASpalartAllmarasNEG Declaration
\*---------------------------------------------------------------------------*/

class DASpalartAllmarasNEG
    : public DATurbulenceModel
{

protected:
    /// \name SA parameters
    //@{
    dimensionedScalar sigmaNut_;
    dimensionedScalar kappa_;
    dimensionedScalar Cb1_;
    dimensionedScalar Cb2_;
    dimensionedScalar Cw1_;
    dimensionedScalar Cw2_;
    dimensionedScalar Cw3_;
    dimensionedScalar Cv1_;
    dimensionedScalar Cv2_;
    dimensionedScalar Cv3_;
    dimensionedScalar Cn1_;
    //@}

    /// \name SA functions
    //@{
    tmp<volScalarField> chi() const;

    tmp<volScalarField> fv1(const volScalarField& chi) const;

    tmp<volScalarField> fv2(
        const volScalarField& chi,
        const volScalarField& fv1) const;

    tmp<volScalarField> Stilda(
        const volScalarField& chi,
        const volScalarField& fv1) const;

    tmp<volScalarField> fw(const volScalarField& Stilda) const;

    /// compute Stilda and fw of the cells from grad(U), with one local Jacobian per cell in reverse AD
    void calcStildaFw(
        const volTensorField& gradU,
        volScalarField::Internal& Stilda,
        volScalarField::Internal& fw) const;

    /// compute the source-term linearization missing in the implicit destruction term (primal solve only)
    void calcSourceJac(
        const volTensorField& gradU,
        const volScalarField::Internal& Stilda,
        const volScalarField::Internal& fw,
        volScalarField::Internal& sourceJac) const;

    //@}

    /// \name Augmented variables for residual computation
    //@{
    volScalarField& nuTilda_;
    volScalarField nuTildaRes_;
    //@}

    /// 3D wall distance
    const volScalarField& y_;

    /// beta field for field inversion
    volScalarField betaFINuTilda_;

    /// whether to solve for turb states
    label solveTurbState_ = 0;

    autoPtr<fvScalarMatrix> psiNuTildaPC_;

    volScalarField dPsiNuTilda_;

public:
    TypeName("SpalartAllmarasNEG");
    // Constructors

    //- Construct from components
    DASpalartAllmarasNEG(
        const word modelType,
        const fvMesh& mesh,
        const DAOption& daOption);

    //- Destructor
    virtual ~DASpalartAllmarasNEG()
    {
    }

    // Member functions

    /// Return the effective diffusivity for nuTilda
    tmp<volScalarField> DnuTildaEff() const;

    /// update the turbulence state for DAStateInfo::regStates_
    virtual void correctModelStates(wordList& modelStates) const;

    /// update nut based on other turbulence variables and update the BCs
    virtual void correctNut();

    /// update turbulence variable boundary values
    virtual void correctBoundaryConditions();

    /// update any intermediate variables that are dependent on state variables and are used in calcResiduals
    virtual void updateIntermediateVariables();

    /// update the original variable connectivity for the adjoint state residuals in stateCon
    virtual void correctStateResidualModelCon(List<List<word>>& stateCon) const;

    /// add the model residual connectivity to stateCon
    virtual void addModelResidualCon(HashTable<List<List<word>>>& allCon) const;

    /// compute the turbulence residuals
    virtual void calcResiduals(const dictionary& options);

    /// solve the residual equations and update the state
    virtual void correct(label printToScreen);

    /// return the (relaxed) fvMatrix of nuTilda with the div(pc) scheme for the preconditioner
    tmp<fvScalarMatrix> nuTildaPCEqn(const word varName);

    /// return the diag(), upper(), and lower() scalarFields from the turbulence model's fvMatrix
    virtual void getFvMatrixFields(
        const word varName,
        scalarField& diag,
        scalarField& upper,
        scalarField& lower);

    /// return the boundaryCoeffs of the coupled patches of the same fvMatrix as getFvMatrixFields
    virtual void getFvMatrixCoupledCoeffs(
        const word varName,
        List<scalarField>& coupledCoeffs);

    /// return the approximate derivative of the net source term wrt nuTilda
    virtual void getTurbSourceJacobian(
        const word varName,
        scalarField& dSdVar) const;

    /// return the value of the destruction term from the turbulence model
    virtual void getTurbProdOverDestruct(volScalarField& PoD) const;

    /// return the value of the convective over production term from the turbulence model
    virtual void getTurbConvOverProd(volScalarField& CoP) const;

    /// solve the fvMatrixT field with given rhs and solution
    virtual void solveAdjointFP(
        const word varName,
        const scalarList& rhs,
        scalarList& dPsi);
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
