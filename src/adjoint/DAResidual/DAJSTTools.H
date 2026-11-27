/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Helper functions for the JST (Jameson-Schmidt-Turkel) scheme used by
        DARhoJSTFoam (DAResidualRhoJSTFoam and DANewtonKrylov). Ported from
        rhoJSTFoam's JSTSensor.H.

        - JSTShockSensor: the pressure shock sensor at faces,
          |p_N - p_P| / |p_N + p_P|, bounded to [0, 1]
        - JSTWeightDissipation: the extra 2nd order dissipation coefficient
          max(max(a_P, a_N) - w0, 0) for cells with asymmetric linear
          interpolation weights, with the weight asymmetry of each cell
              a_P = |sum_f (w_Pf - 0.5)*S_Pf| / sum_f |S_Pf|
          It stabilizes the weighted central flux on cells with very
          different neighbour sizes (e.g., snappyHexMesh tets). It is zero on
          non-coupled boundaries and on good meshes (a_P < w0)

        Example:
            surfaceScalarField sensor(JSTShockSensor(p, smallP));
            surfaceScalarField epsW(JSTWeightDissipation(mesh, 0.1));

\*---------------------------------------------------------------------------*/

#ifndef DAJSTTools_H
#define DAJSTTools_H

#include "fvCFD.H"
#include "orthogonalSnGrad.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

//- Return the JST pressure shock sensor at faces.
//  p: pressure, smallP: small number to avoid dividing by zero
inline tmp<surfaceScalarField> JSTShockSensor(
    const volScalarField& p,
    const dimensionedScalar& smallP)
{
    const fvMesh& mesh = p.mesh();

    // |p_N - p_P| (orthogonal snGrad without non-orthogonal corrections)
    surfaceScalarField sDiff(
        mag(fv::orthogonalSnGrad<scalar>(mesh).snGrad(p)) / mesh.deltaCoeffs());
    // |p_N + p_P|
    surfaceScalarField sSum(2.0 * linearInterpolate(p));

    tmp<surfaceScalarField> tsensor(
        new surfaceScalarField("sensor", sDiff / (sSum + smallP)));
    tsensor.ref().setOriented(false);
    tsensor.ref() = min(max(tsensor(), scalar(0)), scalar(1));

    return tsensor;
}

//- Return the weight dissipation coefficient at faces (see the description
//  above). mesh: the fvMesh, w0: the weight asymmetry threshold (jst_w0)
inline tmp<surfaceScalarField> JSTWeightDissipation(
    const fvMesh& mesh,
    const scalar w0)
{
    const surfaceScalarField& w = mesh.weights();
    const surfaceVectorField& Sf = mesh.Sf();
    const surfaceScalarField& magSf = mesh.magSf();
    const labelUList& owner = mesh.owner();
    const labelUList& neighbour = mesh.neighbour();

    // sum_f (w_Pf - 0.5)*S_Pf and sum_f |S_Pf| of each cell. The neighbour
    // weight is 1 - w and its outward area vector is -Sf
    vectorField sumWS(mesh.nCells(), vector::zero);
    scalarField sumMagS(mesh.nCells(), scalar(0));
    forAll(owner, faceI)
    {
        const vector ws((w[faceI] - 0.5) * Sf[faceI]);
        sumWS[owner[faceI]] += ws;
        sumWS[neighbour[faceI]] += ws;
        sumMagS[owner[faceI]] += magSf[faceI];
        sumMagS[neighbour[faceI]] += magSf[faceI];
    }
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];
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
            mesh.time().timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE,
            false),
        mesh,
        dimensionedScalar("a", dimless, 0.0));
    forAll(a, cellI)
    {
        a[cellI] = mag(sumWS[cellI]) / max(sumMagS[cellI], scalar(VSMALL));
    }
    a.correctBoundaryConditions();

    // face coefficient max(max(a_P, a_N) - w0, 0), zero on non-coupled
    // boundaries (no dissipation flux there)
    tmp<surfaceScalarField> tepsW(
        new surfaceScalarField(
            IOobject(
                "epsW",
                mesh.time().timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE,
                false),
            mesh,
            dimensionedScalar("epsW", dimless, 0.0)));
    surfaceScalarField& epsW = tepsW.ref();
    forAll(owner, faceI)
    {
        epsW[faceI] =
            max(max(a[owner[faceI]], a[neighbour[faceI]]) - w0, scalar(0));
    }
    forAll(mesh.boundary(), patchI)
    {
        const fvPatch& patch = mesh.boundary()[patchI];
        if (patch.coupled())
        {
            const scalarField aN(a.boundaryField()[patchI].patchNeighbourField());
            const labelUList& faceCells = patch.faceCells();
            scalarField& epsWP = epsW.boundaryFieldRef()[patchI];
            forAll(epsWP, faceI)
            {
                epsWP[faceI] =
                    max(max(a[faceCells[faceI]], aN[faceI]) - w0, scalar(0));
            }
        }
    }

    return tepsW;
}

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
