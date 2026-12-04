/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#ifdef CODI_ADR
#include "DAInputBatch.H"
#include "DAInputVolCoord.H"
#include "DASolver.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{
namespace
{

// The factory-created input reads its slice from this mesh's registry. Stack
// ownership removes the entry at the end of each pass, including on unwinding.
class inputSlice
    : public regIOobject
{
public:
    const double* const values;
    const label begin;
    const label length;

    inputSlice(
        const fvMesh& mesh,
        const double* x,
        const label start,
        const label count)
        : regIOobject(
            IOobject(
                "DAFoamInputSlice",
                mesh.time().timeName(),
                mesh,
                IOobject::NO_READ,
                IOobject::NO_WRITE)),
          values(x),
          begin(start),
          length(count)
    {
        if (!registered())
        {
            FatalErrorInFunction << "Cannot register input slice" << exit(FatalError);
        }
    }

    bool writeData(Ostream&) const override
    {
        return false;
    }
};

class DAInputBatch
    : public DAInputVolCoord
{
    const inputSlice& slice() const
    {
        return mesh_.lookupObject<inputSlice>("DAFoamInputSlice");
    }

public:
    TypeName("inputBatch");
    using DAInputVolCoord::DAInputVolCoord;

    label size() override
    {
        return slice().length;
    }

    // Only the selected inputs carry AD identifiers.
    void run(const scalarList& input) override
    {
        const inputSlice& batch = slice();
        scalarList full(DAInputVolCoord::size());
        forAll(full, i)
        {
            full[i] = batch.values[i];
        }
        forAll(input, i)
        {
            full[batch.begin + i] = input[i];
        }
        DAInputVolCoord::run(full);
    }
};

defineTypeNameAndDebug(DAInputBatch, 0);
addToRunTimeSelectionTable(DAInput, DAInputBatch, dictionary);
} // End anonymous namespace

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

void calcXvJacTVecProduct(
    DASolver& solver,
    const word& inputName,
    const double* values,
    const word& outputName,
    const word& outputType,
    const double* seed,
    double* product)
{
    /*
    Description:
        Evaluate the transposed coordinate product using the supplied output seed.
        Each pass activates a group of whole mesh points on every rank.
    */

    const label nBatches = solver.getDAOption().getAllOptions().getOrDefault<label>("nXvADBatches", -1);
    if (nBatches != -1 && nBatches < 1)
    {
        FatalErrorInFunction << "nXvADBatches must be -1 or a positive integer" << exit(FatalError);
    }
    const label localSize = solver.getDAIndex().nLocalXv;
    const label points = localSize / 3;
    // Use the same number of sweeps on every rank, even for uneven partitions.
    const label passes = nBatches > 1 ? min(nBatches, returnReduce(points, maxOp<label>())) : 1;
    if (passes <= 1)
    {
        solver.calcJacTVecProduct(inputName, "volCoord", values, outputName, outputType, seed, product);
        return;
    }
    Info << "Computing d[" << outputName << "]/d[" << inputName << "]^T * psi " << solver.getRunTime().elapsedCpuTime() << " s" << endl;
    List<double> result(localSize);
    const label base = points / passes;
    const label remainder = points % passes;
    label begin = 0;
    for (label pass = 0; pass < passes; ++pass)
    {
        const label count = 3 * (base + (pass < remainder));
        inputSlice batch(solver.getMesh(), values, begin, count);
        solver.calcJacTVecProduct(
            inputName,
            "inputBatch",
            count ? values + begin : values,
            outputName,
            outputType,
            seed,
            count ? result.begin() + begin : nullptr);
        begin += count;
    }
    forAll(result, i)
    {
        product[i] = result[i];
    }
}

} // End namespace Foam
#endif

// ************************************************************************* //
