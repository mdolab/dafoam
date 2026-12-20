#!/usr/bin/env python
"""
Run Python tests for optimization integration
"""

from mpi4py import MPI
import os
import numpy as np
from testFuncs import *

import openmdao.api as om
from mphys import MPhysVariables
from mphys.core import Multipoint
from dafoam.mphys import DAFoamBuilder
from mphys.scenarios import ScenarioAerodynamic
from pygeo.mphys import OM_DVGEOCOMP
from pygeo import geo_utils

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/ConvergentChannel")
if gcomm.rank == 0:
    os.system("rm -rf 0/* processor* *.bin")
    os.system("cp -r 0.incompressible/* 0/")
    os.system("cp -r system.incompressible/* system/")
    os.system("cp -r constant/turbulenceProperties.sa constant/turbulenceProperties")
    # replace_text_in_file("system/fvSchemes", "meshWave;", "meshWaveFrozen;")
gcomm.Barrier()

# aero setup
U0 = 10.0
p0 = 0.0
nuTilda0 = 4.5e-5
nCells = 343

daOptions = {
    "designSurfaces": ["walls"],
    "solverName": "DASimpleFoam",
    # The flow meets its tolerance near 280, while the forward derivatives still change.
    # Use the same 421 iterations for every seed and the adjoint's primal solve.
    "primalMinIters": 420,
    "primalMinResTol": 1.0e-12,
    # Start each seed from the same fields as the adjoint.
    "decomposeParDict": {"args": ["-force"]},
    "primalMinResTolDiff": 1e4,
    "printDAOptions": False,
    "useAD": {"mode": "reverse", "seedIndex": 0, "dvName": "shape"},
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inlet"], "value": [U0, 0.0, 0.0]},
        "p0": {"variable": "p", "patches": ["outlet"], "value": [p0]},
        "nuTilda0": {"variable": "nuTilda", "patches": ["inlet"], "value": [nuTilda0]},
        "useWallFunction": True,
        "transport:nu": 1.5e-5,
    },
    "function": {
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["walls"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": 0.1,
        },
        "HFX": {
            "type": "wallHeatFlux",
            "source": "patchToFace",
            "patches": ["walls"],
            "scale": 0.001,
        },
    },
    "adjEqnOption": {"gmresRelTol": 1e-16, "gmresAbsTol": 1e-30, "pcFillLevel": 1, "jacMatReOrdering": "rcm"},
    "normalizeStates": {"U": U0, "p": U0 * U0 / 2.0, "phi": 1.0, "nuTilda": 1e-3},
    "inputInfo": {
        "aero_vol_coords": {"type": "volCoord", "components": ["solver", "function"]},
        "beta": {
            "type": "field",
            "fieldName": "betaFINuTilda",
            "fieldType": "scalar",
            "distributed": False,
            "components": ["solver", "function"],
        },
        "fv_source": {
            "type": "field",
            "fieldName": "fvSource",
            "fieldType": "vector",
            "distributed": False,
            "components": ["solver", "function"],
        },
        "u_in": {
            "type": "patchVar",
            "varName": "U",
            "varType": "vector",
            "patches": ["inlet"],
            "components": ["solver", "function"],
        },
    },
}

meshOptions = {
    "gridFile": os.getcwd(),
    "fileType": "OpenFOAM",
    # point and normal for the symmetry plane
    "symmetryPlanes": [],
}


class Top(Multipoint):
    def setup(self):
        dafoam_builder = DAFoamBuilder(daOptions, meshOptions, scenario="aerodynamic")
        dafoam_builder.initialize(self.comm)

        ################################################################################
        # MPHY setup
        ################################################################################

        # ivc to keep the top level DVs
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])

        # create the mesh and cruise scenario because we only have one analysis point
        self.add_subsystem("mesh", dafoam_builder.get_mesh_coordinate_subsystem())

        # add the geometry component, we dont need a builder because we do it here.
        self.add_subsystem("geometry", OM_DVGEOCOMP(file="FFD/FFD.xyz", type="ffd"))

        self.mphys_add_scenario("cruise", ScenarioAerodynamic(aero_builder=dafoam_builder))

        self.connect(
            "mesh.x_aero0",
            "geometry.x_aero0_geometry_input",
        )
        self.connect(
            "geometry.x_aero0_geometry_output",
            "cruise.x_aero",
        )

    def configure(self):

        # create geometric DV setup
        points = self.mesh.mphys_get_surface_mesh()

        # add pointset
        self.geometry.nom_add_discipline_coords(MPhysVariables.Aerodynamics.Surface.Geometry, points)

        # add the dv_geo object to the builder solver. This will be used to write deformed FFDs and forward AD
        self.cruise.coupling.solver.add_dvgeo(self.geometry.nom_getDVGeo())

        # geometry setup
        pts = self.geometry.nom_getDVGeo().getLocalIndex(0)
        indexList = pts[1, 0, 1].flatten()
        PS = geo_utils.PointSelect("list", indexList)
        self.geometry.nom_addLocalDV(dvName="shape", pointSelect=PS)

        # add the design variables to the dvs component's output
        # create an all zero beta array beta0 (beta0 is a global array)
        beta0 = np.zeros(nCells)
        # read the beta field from the 0 folder (serial) or processor*/0 (parallel) into beta0
        self.cruise.coupling.solver.DASolver.solver.getOFFieldGlobal("betaFINuTilda", "scalar", beta0)
        # need to sum all processors' beta0 into the global beta
        gcomm.Allreduce(MPI.IN_PLACE, beta0, op=MPI.SUM)
        self.dvs.add_output("shape", val=np.zeros(1))
        self.dvs.add_output("beta", val=beta0)
        self.dvs.add_output("fv_source", val=np.zeros(nCells * 3))
        self.dvs.add_output("u_in", val=np.array([10.0, 0.0, 0.0]))

        # manually connect the dvs output to the geometry and cruise
        self.connect("shape", "geometry.shape")
        self.connect("beta", "cruise.beta")
        self.connect("fv_source", "cruise.fv_source")
        self.connect("u_in", "cruise.u_in")

        # define the design variables to the top level
        self.add_design_var("shape", lower=-10.0, upper=10.0, scaler=1.0)
        self.add_design_var("beta", lower=-50.0, upper=50.0, scaler=1.0, indices=[0, 200])
        self.add_design_var("fv_source", lower=-50.0, upper=50.0, scaler=1.0, indices=[100, 300])
        self.add_design_var("u_in", lower=-50.0, upper=50.0, scaler=1.0, indices=[0])

        # add constraints and the objective
        self.add_objective("cruise.aero_post.CD", scaler=1.0)


funcDict = {}
derivDict = {}

dvNames = ["shape", "beta", "fv_source", "u_in"]
dvIndices = [[0], [0, 200], [100, 300], [0]]
funcNames = [
    "cruise.aero_post.CD",
    "cruise.aero_post.HFX",
]

# run the adjoint and forward ref
run_tests(om, Top, gcomm, daOptions, funcNames, dvNames, dvIndices, funcDict, derivDict)

# write the test results
if gcomm.rank == 0:
    reg_write_dict(derivDict, 1e-8, 1e-12)
