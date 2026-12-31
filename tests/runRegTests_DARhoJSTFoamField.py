#!/usr/bin/env python
"""Check channel drag and its GEKO CSEP field derivatives at two fixed field indices."""

import os

from mpi4py import MPI
import numpy as np
import openmdao.api as om
from mphys.core import Multipoint
from mphys.scenarios import ScenarioAerodynamic

from dafoam.mphys import DAFoamBuilder
from testFuncs import reg_write_dict, replace_text_in_file, run_tests

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/ConvergentChannel")
if gcomm.rank == 0:
    os.system("rm -rf 0/* processor* *.bin")
    os.system("cp -r 0.compressible/* 0/")
    os.system("cp -r system.subsonic/* system/")
    os.system("cp -r constant/turbulenceProperties.sst constant/turbulenceProperties")
    replace_text_in_file("constant/turbulenceProperties", "kOmegaSST", "GEKO")
# Use the same adiabatic walls as the JST channel regression.
replace_text_in_file(
    "0/T",
    "        type            fixedValue;\n        value           uniform 310;",
    "        type            zeroGradient;",
)
gcomm.Barrier()

nCells = 343
# The four-rank field uses processor-local cell ordering concatenated by rank.
# The baseline gradient at CSEP = 1.75 has its minimum at 147 and maximum at 152.
fieldIndices = [147, 152]
U0 = 50.0
p0 = 101325.0
daOptions = {
    "solverName": "DARhoJSTFoam",
    # Start both forward seeds and the adjoint from the same decomposed case.
    "decomposeParDict": {"args": ["-force"]},
    "useAD": {"mode": "reverse", "dvName": "CSEP", "seedIndex": 0},
    "printDAOptions": False,
    "designSurfaces": ["walls"],
    "rhoJST": {
        # Preserve the wall treatment used for the reference results.
        "wallDissipation": "extrapolate",
        "lowMach": True,
        "MachRef": 0.15,
        "shockSensor": "pressure",
        "jst_coeffs": {"jst_k2": 0.5, "jst_k4": 0.02},
        "NewtonKrylov": {
            "ANK_maxIters": 300,
            "ANK_exitTol": 1e-4,
            "NK_maxIters": 100,
            "finalRelTol": 1e-12,
        },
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
    "adjEqnOption": {"gmresRelTol": 1e-13, "gmresAbsTol": 1e-25, "jacMatReOrdering": "natural"},
    "inputInfo": {
        "CSEP": {
            "type": "field",
            "fieldName": "CSEP",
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
        self.dvs.add_output("CSEP", val=np.full(nCells, 1.75), distributed=False)
        self.connect("CSEP", "cruise.CSEP")
        self.add_design_var("CSEP", lower=0.5, upper=3.0, scaler=1.0, indices=fieldIndices)
        self.add_objective("cruise.aero_post.CD", scaler=1.0)


funcDict = {}
derivDict = {}
dvNames = ["CSEP"]
dvIndices = [fieldIndices]
funcNames = ["cruise.aero_post.functionals.CD"]

# Compare both GEKO field sensitivities with independent forward solves.
run_tests(om, Top, gcomm, daOptions, funcNames, dvNames, dvIndices, funcDict, derivDict)

if gcomm.rank == 0:
    # Check the unrounded derivatives before writing the fixed-precision reference values.
    derivatives = derivDict[funcNames[0]]
    for index in fieldIndices:
        adjoint = derivatives[f"CSEP{index}-Adjoint"][0]
        forward = derivatives[f"CSEP{index}-ForwardAD"]
        np.testing.assert_allclose(adjoint, forward, rtol=1e-8, atol=0.0, equal_nan=False)
    reg_write_dict(funcDict, 1e-8, 1e-10)
    reg_write_dict(derivDict, 1e-8, 1e-16)
