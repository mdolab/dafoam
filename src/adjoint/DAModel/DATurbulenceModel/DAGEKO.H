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

#ifndef DAGEKO_H
#define DAGEKO_H

#include "DATurbulenceModel.H"
#include "addToRunTimeSelectionTable.H"

namespace Foam
{

/// Generalized k-omega transport and discrete adjoint residuals.
class DAGEKO : public DATurbulenceModel
{
    const dictionary& gekoCoeffs_;
    Switch wallDistanceFree_;
    Switch productionLimiter_;
    Switch katoLaunder_;
    Switch writeCalibrationFields_;
    Switch machineLearning_;
    dimensionedScalar Cmu_;
    dimensionedScalar Comega2_;
    dimensionedScalar sigmakTilde_;
    dimensionedScalar sigmaOmegaTilde_;
    dimensionedScalar CRealize_;
    dimensionedScalar kappa_;
    dimensionedScalar CFbTurb_;
    dimensionedScalar CFbLam_;
    dimensionedScalar Aplus_;
    dimensionedScalar Cc1_;
    dimensionedScalar Cc2_;
    dimensionedScalar CPKlim_;
    // OpenFOAM owns the two states. DAFoam registers their residuals and wall production.
    volScalarField& k_;
    volScalarField& omega_;
    volScalarField kRes_;
    volScalarField omegaRes_;
    volScalarField G_;
    labelList wallPatches_;
    scalarList omegaNearWall_;

    // JST solves for the near-wall omega cells as independent Newton unknowns.
    const bool constrainOmegaNearWall_;
    labelList omegaNearWallCells_;
    scalarList omegaNearWallTarget_;

    // Frozen-coefficient omega source slope at the last JST residual evaluation.
    scalarField omegaSourceSlope_;

    /// Update wall production without losing the perturbed omega state.
    void correctOmegaBoundaryConditions();

    /// Restore the saved near-wall values after boundary manipulation.
    void setOmegaNearWall();

    // Spatial calibration fields override their uniform dictionary values.
    volScalarField CSEP_;
    volScalarField CNW_;
    volScalarField CMIX_;
    volScalarField CJET_;

    // Optional source corrections.
    autoPtr<volScalarField> CkPtr_;
    autoPtr<volScalarField> ComegaPtr_;

    /// Compute k production from strain and rotation, returning unlimited omega production.
    tmp<volScalarField> production(const volScalarField& S, const volScalarField& rotation, volScalarField& G) const;

    /// Solve or evaluate both residuals, or return the requested preconditioner matrix.
    tmp<fvScalarMatrix> assemble(const dictionary& options, const word& matrixName, bool solveTurbState = false);

public:
    TypeName("GEKO");

    /// Read GEKO parameters and calibration fields for the selected mesh.
    DAGEKO(const word modelType, const fvMesh& mesh, const DAOption& daOption);

    /// Replace nut by the two transported states in the adjoint state list.
    void correctModelStates(wordList& modelStates) const override;

    /// Include the strain-rate stencil wherever a residual depends on nut.
    void correctStateResidualModelCon(List<List<word>>& stateCon) const override;

    /// Register the k and omega residual stencils for Jacobian coloring.
    void addModelResidualCon(HashTable<List<List<word>>>& allCon) const override;

    /// Refresh k boundaries before computing wall production in assemble().
    void correctBoundaryConditions() override;

    /// Recompute viscosity after a state perturbation.
    void updateIntermediateVariables() override;

    /// Advance both transport equations and report residuals when requested.
    void correct(label printToScreen) override;

    /// Update realizability-limited eddy viscosity and thermal diffusivity.
    void correctNut() override;

    /// Evaluate the primal or adjoint equations using DAFoam solver options.
    void calcResiduals(const dictionary& options) override;

    /// Extract the local preconditioner coefficients for k or omega.
    void getFvMatrixFields(const word varName, scalarField& diag, scalarField& upper, scalarField& lower) override;

    /// Extract the processor boundary coefficients for k or omega.
    void getFvMatrixCoupledCoeffs(const word varName, List<scalarField>& coupledCoeffs) override;

    /// Return the local volumetric source slope for the ANK pseudo-time limit.
    void getTurbSourceJacobian(const word varName, scalarField& dSdVar) const override;

    /// Fill the local k production and normalized turbulence diagnostics.
    void getTurbProdTerm(volScalarField& prodTerm) const override;
    void getTurbProdOverDestruct(volScalarField& PoD) const override;
    void getTurbConvOverProd(volScalarField& CoP) const override;
};

} // End namespace Foam
#endif
