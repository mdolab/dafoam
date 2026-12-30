#!/usr/bin/env python
"""
Check the final CD for a heaving NACA0012
using DARhoJSTFoam with OpenFOAM's dynamicMotionSolverFvMesh.
"""

from mpi4py import MPI
import os
from testFuncs import reg_write_dict
from dafoam import PYDAFOAM

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/NACA0012DynamicMeshV4")
if gcomm.rank == 0:
    os.system("rm -rf 0 system processor* *.bin")
    os.system("cp -r 0.compressible 0")
    os.system("cp -r system.rhoJST system")
    os.system("cp constant/turbulenceProperties.sa constant/turbulenceProperties")
    os.system("cp constant/dynamicMeshDict.rhoJST constant/dynamicMeshDict")
gcomm.Barrier()

# Freestream conditions for 0.1 mm heave at 500 Hz
T0 = 300.0
U0 = 100.0
p0 = 101325.0
rho0 = p0 / (287.0 * T0)
A0 = 0.1

daOptions = {
    "designSurfaces": ["wing"],
    "solverName": "DARhoJSTFoam",
    "useAD": {"mode": "none"},
    "rhoJST": {
        # Preserve the wall treatment used for the reference results.
        "wallDissipation": "extrapolate",
        # Four physical steps exercise the initial backward Euler step and BDF2.
        "unsteady": {"active": True, "deltaT": 5e-5, "endTime": 2e-4, "writeInterval": 4},
        "NewtonKrylov": {
            # Keep the linear solves consistent with the reference time history.
            "gmresRelTol": 0.01,
            "gmresMaxIters": 100,
            "asmOverlap": 2,
            "globalPCIters": 2,
            "localPCIters": 3,
            "ANK_maxIters": 60,
            "NK_maxIters": 0,
            "finalRelTol": 1e-5,
        },
    },
    "primalBC": {"useWallFunction": False},
    "function": {
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
        },
    },
}

DASolver = PYDAFOAM(options=daOptions, comm=gcomm)
DASolver()

funcDict = {}
DASolver.evalFunctions(funcDict)

if gcomm.rank == 0:
    reg_write_dict(funcDict, 1e-10, 1e-12)
