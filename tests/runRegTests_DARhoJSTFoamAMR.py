#!/usr/bin/env python
"""
Check steady and final instantaneous drag on a Mach 2.5 wedge
using DARhoJSTFoam with OpenFOAM's dynamicRefineFvMesh.
"""

from mpi4py import MPI
import os
import numpy as np
from testFuncs import reg_write_dict
from dafoam import PYDAFOAM

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/SupersonicWedgeAMR")

daOptions = {
    "designSurfaces": ["walls"],
    "solverName": "DARhoJSTFoam",
    "useAD": {"mode": "none"},
    "decomposeParDict": {"method": "simple", "simpleCoeffs": {"n": [2, 2, 1], "delta": 0.001}},
    "rhoJST": {
        # Preserve the wall treatment used for the reference results.
        "wallDissipation": "extrapolate",
        "shockSensor": "pressure",
        # The Mach 2.5 inlet exceeds the default velocity bound of 500 m/s.
        "stateBounds": {"U": [-1000.0, 1000.0]},
        # Exercise the blended shock switch on the Mach 2.5 wedge.
        "jst_coeffs": {"jst_k2": 1.0, "jst_k4": 0.02, "jst_omega": 0.5},
        "NewtonKrylov": {
            "ANK_maxIters": 80,
            "NK_maxIters": 30,
            "finalRelTol": 1e-8,
        },
    },
    "function": {
        "drag": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["walls"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": 1.0,
            "timeOp": "final",
        },
    },
}

funcDict = {}
for mode in ["steady", "unsteady"]:
    # Start each solve from the same coarse mesh and freestream.
    if gcomm.rank == 0:
        os.system("rm -rf 0 system processor* *.bin")
        os.system("cp -r 0.compressible 0")
        os.system("cp -r system.rhoJST system")
        os.system("cp constant/turbulenceProperties.sa constant/turbulenceProperties")
        os.system("cp constant/dynamicMeshDict.rhoJST constant/dynamicMeshDict")
    gcomm.Barrier()

    if mode == "unsteady":
        # Refine before step five and continue BDF2 on the adapted mesh.
        daOptions["rhoJST"]["unsteady"] = {"active": True, "deltaT": 3e-5, "endTime": 2.1e-4, "writeInterval": 7}

    DASolver = PYDAFOAM(options=daOptions, comm=gcomm)
    initialCells = gcomm.allreduce(DASolver.solver.getNLocalCells())
    DASolver()
    finalCells = gcomm.allreduce(DASolver.solver.getNLocalCells())
    if DASolver.primalFail or not initialCells < finalCells < 8 * initialCells:
        raise RuntimeError(f"{mode} AMR solve failed or did not refine locally")
    if mode == "unsteady":
        endTime = daOptions["rhoJST"]["unsteady"]["endTime"]
        np.testing.assert_allclose(DASolver.solver.getPrevPrimalSolTime(), endTime, rtol=1e-12)

    funcs = {}
    DASolver.evalFunctions(funcs)
    assert np.isfinite(funcs["drag"])
    funcDict[mode + "Drag"] = funcs["drag"]
    del DASolver
    gcomm.Barrier()

if gcomm.rank == 0:
    reg_write_dict(funcDict, 1e-8, 1e-10)
