/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Compact reverse-mode AD recording of a small local computation, e.g.,
        the flux of one face. In the reverse AD mode, the operations between
        start() and finish() are replaced in the tape by their local Jacobian
        (one statement per output with its derivatives to the inputs), so the
        intermediate variables of the local computation are not stored. This
        is CoDiPack's preaccumulation, the same approach as
        DAUtility::movePoints. It does nothing if the tape is not recording,
        or in the original and forward AD modes.

        All the AD variables that the outputs depend on must be added as
        inputs. Variables assigned between start() and finish() must be
        outputs or local temporaries, and the outputs must not be used before
        finish(). An output can also be an input, e.g., when it is updated in
        place. The inputs and outputs can be scalars, vectors or tensors.

        Example:

            DALocalJacobian localJac;
            localJac.start(a, U);       // inputs
            b = a * (U & U) + sqr(a);
            localJac.finish(b);         // outputs

\*---------------------------------------------------------------------------*/

#ifndef DALocalJacobian_H
#define DALocalJacobian_H

#include "scalar.H"
#include "VectorSpace.H"
#ifdef CODI_ADR
#include <algorithm>
#endif

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                       Class DALocalJacobian Declaration
\*---------------------------------------------------------------------------*/

class DALocalJacobian
{

#ifdef CODI_ADR
    /// CoDiPack preaccumulation of the local computation
    codi::PreaccumulationHelper<scalar> helper_;

    /// add a scalar input or output
    void addInput(const scalar& s)
    {
        helper_.addInput(s);
    }
    void addOutput(scalar& s)
    {
        helper_.addOutput(s);
    }

    /// add all the components of a vector or tensor input or output
    template<class Form, class Cmpt, direction Ncmpts>
    void addInput(const VectorSpace<Form, Cmpt, Ncmpts>& v)
    {
        for (direction i = 0; i < Ncmpts; i++)
        {
            helper_.addInput(v[i]);
        }
    }
    template<class Form, class Cmpt, direction Ncmpts>
    void addOutput(VectorSpace<Form, Cmpt, Ncmpts>& v)
    {
        for (direction i = 0; i < Ncmpts; i++)
        {
            helper_.addOutput(v[i]);
        }
    }
#endif

public:
    /// start the local computation with (some of) its inputs
    template<class... Inputs>
    void start(const Inputs&... inputs)
    {
#ifdef CODI_ADR
        helper_.start();
        (addInput(inputs), ...);
#else
        (static_cast<void>(inputs), ...);
#endif
    }

    /// add more inputs of the local computation
    template<class... Inputs>
    void addInputs(const Inputs&... inputs)
    {
#ifdef CODI_ADR
        (addInput(inputs), ...);
#else
        (static_cast<void>(inputs), ...);
#endif
    }

    /// finish the local computation and store its Jacobian for the outputs
    template<class... Outputs>
    void finish(Outputs&... outputs)
    {
#ifdef CODI_ADR
        (addOutput(outputs), ...);
        // the same AD variable can be added more than once (e.g., shared by
        // two inputs), so keep each identifier once in the local Jacobian
        auto& ids = helper_.inputData;
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        // keep the adjoints of the inputs in case they are already seeded
        helper_.finish(true);
#else
        (static_cast<void>(outputs), ...);
#endif
    }
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
