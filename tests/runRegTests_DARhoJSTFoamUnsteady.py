#!/usr/bin/env python
"""
Check the unsteady (dual time stepping, BDF2) primal of DARhoJSTFoam: an impulsively started transonic NACA0012
at 3 deg angle of attack, run for 20 time steps. Verify the final CD and CL, and the time-averaged CD.
"""

from mpi4py import MPI
import os
import numpy as np
from testFuncs import reg_write_dict

import openmdao.api as om
from mphys.core import Multipoint
from dafoam.mphys import DAFoamBuilder
from mphys.scenarios import ScenarioAerodynamic

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/NACA0012V4")
if gcomm.rank == 0:
    os.system("rm -rf 0 system processor* *.bin")
    os.system("cp -r 0.compressible 0")
    os.system("cp -r system.rhoJST system")
    os.system("cp -r constant/turbulenceProperties.sa constant/turbulenceProperties")
gcomm.Barrier()

# Mach 0.75 freestream at 300 K and 3 deg angle of attack
T0 = 300.0
U0 = float(0.75 * np.sqrt(1.4 * 287.0 * T0))
p0 = 101325.0
rho0 = p0 / (287.0 * T0)
A0 = 0.1
alpha = 3.0 * np.pi / 180.0
# plain floats: the DAFoam options do not accept numpy types
cosA, sinA = float(np.cos(alpha)), float(np.sin(alpha))
UInf = [U0 * cosA, U0 * sinA, 0.0]
nuTilda0 = 4.5e-5

daOptions = {
    "designSurfaces": ["wing"],
    "solverName": "DARhoJSTFoam",
    # primal only
    "useAD": {"mode": "none"},
    "rhoJST": {
        # 20 time steps of 5e-5 s (about a quarter of the chord flow-through time), write the last step only
        "unsteady": {"active": True, "deltaT": 5e-5, "endTime": 1e-3, "writeInterval": 20},
        "shockSensor": "entropy",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.0156},
        # each time step: ANK until the residual drops 1e-5 relative to the initial residual of that step
        "NewtonKrylov": {
            "ANK_maxIters": 50,
            "NK_maxIters": 0,
            "finalRelTol": 1e-5,
        },
    },
    "primalInitCondition": {"U": UInf},
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inout"], "value": UInf},
        "T0": {"variable": "T", "patches": ["inout"], "value": [T0]},
        "p0": {"variable": "p", "patches": ["inout"], "value": [p0]},
        "nuTilda0": {"variable": "nuTilda", "patches": ["inout"], "value": [nuTilda0]},
        "useWallFunction": False,
        "thermo:mu": 1.8e-5,
    },
    "function": {
        # the values of the last time step
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": [cosA, sinA, 0.0],
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
        },
        "CL": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": [-sinA, cosA, 0.0],
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
        },
        # the average of all time steps
        "CDMean": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": [cosA, sinA, 0.0],
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
            "timeOp": "average",
        },
    },
    "normalizeStates": {"U": U0, "p": p0, "T": T0, "nuTilda": 1e-3},
}


class Top(Multipoint):
    def setup(self):
        dafoam_builder = DAFoamBuilder(daOptions, None, scenario="aerodynamic")
        dafoam_builder.initialize(self.comm)

        # primal only: one scenario without design variables
        self.mphys_add_scenario("cruise", ScenarioAerodynamic(aero_builder=dafoam_builder))


prob = om.Problem()
prob.model = Top()
prob.setup(mode="rev")
prob.run_model()

if gcomm.rank == 0:
    funcDict = {name: prob.get_val(f"cruise.aero_post.{name}").copy() for name in ("CD", "CL", "CDMean")}
    reg_write_dict(funcDict, 1e-10, 1e-12)
