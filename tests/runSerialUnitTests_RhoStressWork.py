#!/usr/bin/env python
"""
Check adiabatic wall temperature and stress work in plane Couette flow.
"""

from mpi4py import MPI
import os
import subprocess
import numpy as np
from dafoam import PYDAFOAM

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/CouetteFlow")
subprocess.run(["blockMesh"], check=True)

# Keep SA on its zero solution. Monitor wall temperature because the
# transverse velocities are zero and their relative residuals are noisy.
daOptions = {
    "solverName": "DARhoSimpleCFoam",
    "printDAOptions": False,
    "adjStateOrdering": "state",
    "primalVarBounds": {"nuTildaMin": 0.0},
    "primalMinIters": 600,
    "primalMinResTol": 1.0e-9,
    "primalFuncStdTol": {"Tw": {"stdTol": 1e-10, "slopeTol": 1e-11, "nStepsFrac": 0.1, "normalize": False}},
    "function": {
        "Tw": {
            "type": "patchMean",
            "source": "patchToFace",
            "patches": ["insulated"],
            "varName": "T",
            "varType": "scalar",
            "index": 0,
            "scale": 1.0,
        },
    },
}

# Omit the option on the first run to check the default energy equation.
for useStressWork in [False, True]:
    if useStressWork:
        daOptions["useStressWork"] = True

    DASolver = PYDAFOAM(options=daOptions, comm=gcomm)
    DASolver()
    if DASolver.primalFail:
        raise RuntimeError("DARhoSimpleCFoam failed in the Couette test")

    funcs = {}
    DASolver.evalFunctions(funcs)
    # The insulated wall temperature rise is Pr * Uwall^2 / (2 * Cp).
    rise = 0.7 * 230.0**2 / (2 * 1005.0) if useStressWork else 0.0
    np.testing.assert_allclose(funcs["Tw"], 220.0 + rise, rtol=0, atol=5e-6)

    # Serial blockMesh orders the four cells in each layer consecutively.
    # The half-cell distance at the cold wall shifts the profile by rise / (4 * N^2).
    states = DASolver.getStates()
    nCells = DASolver.solver.getNLocalCells()
    T = slice(4 * nCells, 5 * nCells)
    y = (np.arange(8) + 0.5) / 8
    expected = 220.0 + rise * (1.0 - y**2 + 0.25 / 8**2)
    np.testing.assert_allclose(states[T], np.repeat(expected, 4), rtol=0, atol=2e-5)

    # At fixed state, stress work changes the energy residual by -mu * (dU/dy)^2.
    power = 1.5e-5 * (230.0 / 1.0e-4) ** 2
    for solver in [DASolver.solver, DASolver.solverAD]:
        residuals = []
        for active in [False, True]:
            DASolver.setOption("useStressWork", active)
            DASolver.updateDAOption()
            DASolver.setStates(states)
            res = np.empty_like(states)
            solver.getResiduals(res)
            residuals.append(res[T])
        np.testing.assert_allclose(residuals[int(useStressWork)], 0.0, atol=1e-5 * power)
        np.testing.assert_allclose(residuals[1] - residuals[0], -power, rtol=1e-5)

    print("RhoStressWork test passed!", useStressWork, funcs["Tw"])
    del DASolver
