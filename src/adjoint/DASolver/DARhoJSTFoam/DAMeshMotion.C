/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

\*---------------------------------------------------------------------------*/

#include "DAMeshMotion.H"
#include "DAUtility.H"
#include "dynamicMotionSolverFvMesh.H"
#include "solidBodyMotionSolver.H"
#include "surfaceFields.H"

// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

namespace Foam
{

points0MotionSolver& DAMeshMotion::solver(fvMesh& mesh)
{
    /*
    Description:
        Get the motion solver that the mesh created from dynamicMeshDict

    Input:
        mesh: the moving mesh

    Output:
        return: the motion solver, which owns the design points points0
    */

    const motionSolver& motion = dynamic_cast<dynamicMotionSolverFvMesh&>(mesh).motion();
    return dynamic_cast<points0MotionSolver&>(const_cast<motionSolver&>(motion));
}

void DAMeshMotion::init(fvMesh& mesh)
{
    /*
    Description:
        Check that the whole mesh moves rigidly, and set the old time step of
        the backward scheme, which is used by the mesh flux. Call this after
        setting the physical time step in Time

    Input:
        mesh: the moving mesh
    */

    const motionSolver& motion = dynamic_cast<dynamicMotionSolverFvMesh&>(mesh).motion();
    if (!isA<solidBodyMotionSolver>(motion) || !DAMeshMotion::solver(mesh).moveAllCells())
    {
        FatalErrorInFunction
            << "The moving mesh adjoint requires motionSolver solidBody for the whole mesh in dynamicMeshDict"
            << exit(FatalError);
    }

    // Each increment shifts the time steps, so two of them set both steps to deltaT
    Time& runTime = const_cast<Time&>(mesh.time());
    ++runTime;
    ++runTime;
    runTime.setTime(0.0, 0);
}

void DAMeshMotion::setPoints(fvMesh& mesh, const pointField& points0)
{
    /*
    Description:
        Set the design points and update the mesh at the current time step

    Input:
        mesh: the moving mesh
        points0: the undeformed mesh points, which can carry AD seeds
    */

    DAMeshMotion::solver(mesh).points0() = points0;
    DAMeshMotion::move(mesh, mesh.time().timeIndex());
}

void DAMeshMotion::move(fvMesh& mesh, const label step)
{
    /*
    Description:
        Move the mesh through the levels step-2, step-1, and step, so that the
        volumes V, V0, V00, and the mesh fluxes phi, phi0 do not depend on the
        previous mesh position. This allows visiting the steps in any order.
        Levels before time zero use the position at time zero

    Input:
        mesh: the moving mesh
        step: the physical time step

    Output:
        The mesh geometry and its history. Time is set to this step
    */

    // OpenFOAM shifts the old volumes only if the time index increases. Use
    // increasing indices that are larger than any physical time step
    static label moveIndex = 1000000;

    Time& runTime = const_cast<Time&>(mesh.time());
    for (label k = 2; k >= 0; k--)
    {
        runTime.setTime(max(step - k, 0) * runTime.deltaTValue(), ++moveIndex);
        DAUtility::movePoints(mesh, DAMeshMotion::solver(mesh).newPoints());
        if (k == 1)
        {
            // allocate the second old volume before the last movement shifts it
            mesh.V00();
        }
    }
    runTime.setTime(step * runTime.deltaTValue(), step);
    // the mesh flux belongs to this step, otherwise OpenFOAM resets it to zero
    mesh.setPhi()->timeIndex() = step;
}

} // End namespace Foam

// ************************************************************************* //
