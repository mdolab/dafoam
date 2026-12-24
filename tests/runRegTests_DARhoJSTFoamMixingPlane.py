#!/usr/bin/env python
"""Compare JST adjoint and forward AD derivatives for rotor shape and stator outlet pressure."""

import math
import os
import tempfile
from pathlib import Path

import openmdao.api as om
from dafoam.mphys import DAFoamBuilder
from mphys import MPhysVariables
from mphys.core import Multipoint
from mphys.scenarios import ScenarioAerodynamic
from mpi4py import MPI
from pygeo import geo_utils
from pygeo.mphys import OM_DVGEOCOMP

from testFuncs import reg_write_dict, run_tests
from turboMixingPlane.compressor import prepare_case, rotorBlades

gcomm = MPI.COMM_WORLD

# Build a fresh case beside the fixtures so other compressor tests are unaffected.
testDir = Path.cwd()
if gcomm.rank == 0:
    work = tempfile.TemporaryDirectory(dir="reg_test_files-main")
    prepare_case(Path(work.name), testDir / "reg_test_files-main")
case = gcomm.bcast(work.name if gcomm.rank == 0 else None, root=0)
os.chdir(case)

# Convert the inward rotor passage flux to positive full-annulus kg/s.
functions = {
    "MFR": {
        "type": "massFlowRate",
        "source": "patchToFace",
        "patches": ["inlet"],
        "scale": -float(rotorBlades),
    },
}
for name, quantity in [("TPR", "totalPressureRatio"), ("TTR", "totalTemperatureRatio")]:
    functions[name] = {
        "type": quantity,
        "source": "patchToFace",
        "patches": ["inlet", "outlet"],
        "inletPatches": ["inlet"],
        "outletPatches": ["outlet"],
        "scale": 1.0,
    }
functions["CMZ"] = {
    "type": "moment",
    "source": "patchToFace",
    "patches": ["bladeR"],
    "axis": [0.0, 0.0, 1.0],
    "center": [0.0, 0.0, 0.0],
    "scale": 1.0,
}

daOptions = {
    "solverName": "DARhoJSTFoam",
    "designSurfaces": ["bladeR"],
    "useAD": {"mode": "reverse", "dvName": "shape", "seedIndex": 0},
    "printDAOptions": False,
    "maxCorrectBCCalls": 3,
    "primalMinResTol": 1e-11,
    "rhoJST": {
        "shockSensor": "entropy",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.04},
        "NewtonKrylov": {
            "ANKD_maxIters": 100,
            "ANK_maxIters": 300,
            "ANK_exitTol": 1e-4,
            "NK_maxIters": 100,
            "globalPCIters": 2,
            "finalRelTol": 1e-11,
        },
    },
    "primalBC": {"useWallFunction": True, "thermo:mu": 1.8e-5},
    "function": functions,
    "adjEqnOption": {"gmresRelTol": 1e-13, "gmresAbsTol": 1e-20, "pcFillLevel": 2, "jacMatReOrdering": "natural"},
    "adjStateOrdering": "cell",
    "normalizeStates": {"U": 100.0, "p": 100000.0, "nuTilda": 1e-3, "T": 300.0},
    "inputInfo": {
        "aero_vol_coords": {"type": "volCoord", "components": ["solver", "function"]},
        "pOut": {
            "type": "patchVar",
            "varName": "p",
            "varType": "scalar",
            "patches": ["outlet"],
            "components": ["solver", "function"],
        },
    },
    "decomposeParDict": {"args": ["-force"], "preservePatches": ["per1R", "per2R", "per1S", "per2S"]},
}


meshOptions = {"gridFile": os.getcwd(), "fileType": "OpenFOAM", "symmetryPlanes": [], "evalMode": "exact"}
# The global lattice encloses every rotor point. Only bladeR is a design surface.
ffd = testDir / "reg_test_files-main/CompressorFluid/FFD/globalFFD.xyz"


class Top(Multipoint):
    """Connect the rotor FFD and stator back pressure to the two-row stage."""

    def setup(self):
        """Warp the volume mesh from the rotor surface coordinates."""
        builder = DAFoamBuilder(daOptions, meshOptions, scenario="aerodynamic")
        builder.initialize(self.comm)
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])
        self.add_subsystem("mesh", builder.get_mesh_coordinate_subsystem())
        self.add_subsystem("geometry", OM_DVGEOCOMP(file=str(ffd), type="ffd"))
        self.mphys_add_scenario("stage", ScenarioAerodynamic(aero_builder=builder))
        self.connect("mesh.x_aero0", "geometry.x_aero0_geometry_input")
        self.connect("geometry.x_aero0_geometry_output", "stage.x_aero")

    def configure(self):
        """Move one rotor FFD point in y (m) and vary outlet pressure (Pa)."""
        points = self.mesh.mphys_get_surface_mesh()
        self.geometry.nom_add_discipline_coords(MPhysVariables.Aerodynamics.Surface.Geometry, points)
        dvGeo = self.geometry.nom_getDVGeo()
        self.stage.coupling.solver.add_dvgeo(dvGeo)
        indices = dvGeo.getLocalIndex(0)[2, 2, 2].flatten()
        self.geometry.nom_addLocalDV(dvName="shape", pointSelect=geo_utils.PointSelect("list", indices), axis="y")
        self.dvs.add_output("shape", val=[0.0])
        self.connect("shape", "geometry.shape")
        self.add_design_var("shape")
        self.dvs.add_output("pOut", val=[99000.0])
        self.connect("pOut", "stage.pOut")
        self.add_design_var("pOut")
        self.add_objective("stage.aero_post.TPR")
        for name in functions:
            if name != "TPR":
                self.add_constraint("stage.aero_post." + name, lower=0.0)


funcDict = {}
derivDict = {}
funcNames = ["stage.aero_post.functionals." + name for name in functions]
dvNames = ["shape", "pOut"]
run_tests(om, Top, gcomm, daOptions, funcNames, dvNames, [[0], [0]], funcDict, derivDict)

os.chdir(testDir)
gcomm.Barrier()
if gcomm.rank == 0:
    # Both AD modes hold the mixing-plane overlap fractions fixed during differentiation.
    # Compare each derivative directly as well as against its stored reference.
    for dv in dvNames:
        errors = []
        for name, deriv in derivDict.items():
            adjoint = deriv[dv + "0-Adjoint"][0]
            forward = deriv[dv + "0-ForwardAD"]
            assert math.isfinite(adjoint) and adjoint != 0.0, (name, dv, adjoint)
            errors.append(abs((forward - adjoint) / adjoint))
            assert errors[-1] < 1e-8, (name, dv, adjoint, forward)
        print("Maximum relative difference between forward AD and adjoint", dv, max(errors))

    reg_write_dict(funcDict, 1e-9, 1e-11)
    reg_write_dict(derivDict, 1e-8, 1e-14)
    work.cleanup()
