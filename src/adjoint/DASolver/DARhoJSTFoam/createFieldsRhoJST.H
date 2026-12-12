/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Create the fields of DARhoJSTFoam

\*---------------------------------------------------------------------------*/

Info << "Reading thermophysical properties\n"
     << endl;

pThermoPtr_.reset(psiThermo::New(mesh));
psiThermo& thermo = pThermoPtr_();

volScalarField& e = thermo.he();
if (e.name() != "e")
{
    FatalErrorIn("createFieldsRhoJST")
        << "DARhoJSTFoam requires energy sensibleInternalEnergy in "
        << "constant/thermophysicalProperties" << abort(FatalError);
}

Info << "Reading field U\n"
     << endl;

UPtr_.reset(
    new volVectorField(
        IOobject(
            "U",
            runTime.timeName(),
            mesh,
            IOobject::MUST_READ,
            IOobject::AUTO_WRITE),
        mesh));
volVectorField& U = UPtr_();

// rotating zones (MRF) from constant/MRFProperties (inactive if absent). Set
// the rotating wall velocities before computing the conservative variables
MRFPtr_.reset(new IOMRFZoneListDF(mesh));
MRFPtr_->correctBoundaryVelocity(U);

// conservative variables
rhoPtr_.reset(
    new volScalarField(
        IOobject(
            "rho",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::AUTO_WRITE),
        thermo.rho()));
volScalarField& rho = rhoPtr_();

rhoUPtr_.reset(
    new volVectorField(
        IOobject(
            "rhoU",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE),
        rho* U));
volVectorField& rhoU = rhoUPtr_();

rhoEPtr_.reset(
    new volScalarField(
        IOobject(
            "rhoE",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE),
        rho*(e + 0.5 * magSqr(U))));

// JST mass flux (also used by the turbulence model and BCs such as
// inletOutlet), momentum and energy fluxes, and the wave speed amaxSf,
// updated in DAResidualRhoJSTFoam::calcJSTFluxes
phiPtr_.reset(
    new surfaceScalarField(
        IOobject(
            "phi",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE),
        fvc::flux(rhoU)));
surfaceScalarField& phi = phiPtr_();

phiUpPtr_.reset(
    new surfaceVectorField(
        IOobject(
            "phiUp",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE),
        mesh,
        dimensionedVector("phiUp", phi.dimensions() * dimVelocity, vector::zero)));

phiEpPtr_.reset(
    new surfaceScalarField(
        IOobject(
            "phiEp",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE),
        mesh,
        dimensionedScalar("phiEp", phi.dimensions() * dimVelocity * dimVelocity, 0.0)));

amaxSfPtr_.reset(
    new surfaceScalarField(
        IOobject(
            "amaxSf",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE),
        mesh,
        dimensionedScalar("amaxSf", dimVelocity* dimArea, 0.0)));

// alpha porosity term (1/s), the momentum sink alphaPorosity*rhoU
alphaPorosityPtr_.reset(
    new volScalarField(
        IOobject(
            "alphaPorosity",
            runTime.timeName(),
            mesh,
            IOobject::READ_IF_PRESENT,
            IOobject::AUTO_WRITE),
        mesh,
        dimensionedScalar("alphaPorosity", dimensionSet(0, 0, -1, 0, 0, 0, 0), pTraits<scalar>::zero),
        zeroGradientFvPatchField<scalar>::typeName));

// fvSource terms (e.g., actuator disk), computed by DAFvSource
fvSourcePtr_.reset(
    new volVectorField(
        IOobject(
            "fvSource",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE),
        mesh,
        dimensionedVector("fvSource", dimensionSet(1, -2, -2, 0, 0, 0, 0), vector::zero),
        zeroGradientFvPatchField<vector>::typeName));

fvSourceEnergyPtr_.reset(
    new volScalarField(
        IOobject(
            "fvSourceEnergy",
            runTime.timeName(),
            mesh,
            IOobject::NO_READ,
            IOobject::NO_WRITE),
        mesh,
        dimensionedScalar("fvSourceEnergy", dimensionSet(1, -1, -3, 0, 0, 0, 0), 0.0),
        zeroGradientFvPatchField<scalar>::typeName));

Info << "Creating turbulence model\n"
     << endl;

turbulencePtr_.reset(
    compressible::turbulenceModel::New(
        rho,
        U,
        phi,
        thermo));

// ************************************************************************* //
