#ifndef prismSubdivision_H
#define prismSubdivision_H

#include "volFields.H"
#include "layerParameters.H"
#include "bitSet.H"

// Subdivide complete snapped-wall prism columns without moving the wall mesh.
bool subdividePrisms
(
    Foam::fvMesh& mesh,
    const Foam::layerParameters& parameters,
    const Foam::label target,
    const Foam::scalar requestedGrowth,
    const Foam::dictionary& quality,
    const Foam::scalar minimumCoverage,
    const Foam::volScalarField& seedCounts,
    Foam::bitSet& rejected
);

#endif
