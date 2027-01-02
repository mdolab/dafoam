/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Rigid mesh motion for the unsteady DARhoJSTFoam adjoint.

        The design points x0 are the undeformed mesh. OpenFOAM's solidBody
        motion solver in constant/dynamicMeshDict gives the moved points
        x(x0, t), e.g., pitch (oscillatingRotatingMotion), plunge
        (oscillatingLinearMotion), or a mix of motions (multiMotion).

        The BDF2 residual of step n depends on x0 through three time levels:
        x(n) (volumes and face areas), x(n-1), and x(n-2) (old volumes and
        swept face volumes). Every function here runs in all the AD modes, so
        AD differentiates the motion, the mesh metrics, and the mesh fluxes.

\*---------------------------------------------------------------------------*/

#ifndef DAMeshMotion_H
#define DAMeshMotion_H

#include "fvMesh.H"
#include "points0MotionSolver.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

/*---------------------------------------------------------------------------*\
                    Class DAMeshMotion Declaration
\*---------------------------------------------------------------------------*/

class DAMeshMotion
{

private:
    /// get the rigid motion solver of the mesh
    static points0MotionSolver& solver(fvMesh& mesh);

public:
    /// check the motion type and set the clock for the mesh fluxes
    static void init(fvMesh& mesh);

    /// set the design points and update the mesh at the current time step
    static void setPoints(fvMesh& mesh, const pointField& points0);

    /// move the mesh to a physical time step, including its two old time levels
    static void move(fvMesh& mesh, const label step);
};

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

} // End namespace Foam

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

#endif

// ************************************************************************* //
