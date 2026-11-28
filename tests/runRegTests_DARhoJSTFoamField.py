#!/usr/bin/env python
"""Check channel drag and its SST betaK field derivatives at two fixed field indices."""

import os

from mpi4py import MPI
import numpy as np
import openmdao.api as om
from mphys.core import Multipoint
from mphys.scenarios import ScenarioAerodynamic

from dafoam.mphys import DAFoamBuilder
from testFuncs import reg_write_dict, replace_text_in_file

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/ConvergentChannel")
if gcomm.rank == 0:
    os.system("rm -rf 0/* processor* *.bin")
    os.system("cp -r 0.compressible/* 0/")
    os.system("cp -r system.subsonic/* system/")
    os.system("cp -r constant/turbulenceProperties.sst constant/turbulenceProperties")
# Use the same adiabatic walls as the JST channel regression.
replace_text_in_file(
    "0/T",
    "        type            fixedValue;\n        value           uniform 310;",
    "        type            zeroGradient;",
)
gcomm.Barrier()

nCells = 343
# Fixed betaK indices for the four-rank regression. Index 82 samples a negative
# wall sensitivity and index 146 samples the strongest positive sensitivity.
fieldIndices = [80, 146]
U0 = 50.0
p0 = 101325.0
daOptions = {
    "solverName": "DARhoJSTFoam",
    "designSurfaces": ["walls"],
    "rhoJST": {
        "lowMach": True,
        "MachRef": 0.15,
        "shockSensor": "pressure",
        "jst_coeffs": {"jst_k2": 0.5, "jst_k4": 0.02},
        "RK4": {"active": True, "maxIters": 50, "maxCo": 0.5},
        "ANK": {"active": True, "maxIters": 300, "relTol": 1e-4},
        "NK": {"active": True, "maxIters": 100, "relTol": 1e-12},
    },
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inlet"], "value": [U0, 0.0, 0.0]},
        "p0": {"variable": "p", "patches": ["outlet"], "value": [p0]},
        "thermo:mu": 1e-5,
        "useWallFunction": False,
    },
    "function": {
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["walls"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": 1.0 / (0.5 * (p0 / (287.0 * 300.0)) * U0**2),
        }
    },
    "normalizeStates": {"U": U0, "p": p0, "T": 300.0, "k": 0.06, "omega": 400.0},
    "adjEqnOption": {"gmresRelTol": 1e-10, "jacMatReOrdering": "natural"},
    "inputInfo": {
        "betaK": {
            "type": "field",
            "fieldName": "betaFIK",
            "fieldType": "scalar",
            "distributed": False,
            "components": ["solver", "function"],
        }
    },
}


class Top(Multipoint):
    def setup(self):
        dafoam_builder = DAFoamBuilder(daOptions, mesh_options=None, scenario="aerodynamic")
        dafoam_builder.initialize(self.comm)
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])
        self.mphys_add_scenario("cruise", ScenarioAerodynamic(aero_builder=dafoam_builder))

    def configure(self):
        # The replicated field has one scalar per channel cell.
        self.dvs.add_output("betaK", val=np.ones(nCells), distributed=False)
        self.connect("betaK", "cruise.betaK")
        self.add_design_var("betaK", lower=-5.0, upper=10.0, scaler=1.0, indices=fieldIndices)
        self.add_objective("cruise.aero_post.CD", scaler=1.0)


prob = om.Problem()
prob.model = Top()
prob.setup(mode="rev")
om.n2(prob, show_browser=False, outfile="mphys_aero.html")
prob.run_model()

# Save drag before check_totals perturbs the two field entries.
funcName = "cruise.aero_post.CD"
if gcomm.rank == 0:
    funcDict = {"CD": prob.get_val(funcName).copy()}

results = prob.check_totals(
    of=[funcName],
    wrt=["betaK"],
    compact_print=True,
    step=1e-2,
    form="central",
    step_calc="abs",
)

if gcomm.rank == 0:
    deriv = results[(funcName, "betaK")]
    derivDict = {"CD": {"betaK-Adjoint": deriv["J_rev"][0], "betaK-FD": deriv["J_fd"][0]}}
    reg_write_dict(funcDict, 1e-8, 1e-10)
    reg_write_dict(derivDict, 1e-5, 5e-11)
