#!/usr/bin/env python
"""
Compare steady JST adjoint and forward AD derivatives of NACA0012 lift and drag.
"""

from mpi4py import MPI
import os
import numpy as np
from testFuncs import reg_write_dict, replace_text_in_file, run_tests

import openmdao.api as om
from mphys import MPhysVariables
from mphys.core import Multipoint
from dafoam.mphys import DAFoamBuilder
from mphys.scenarios import ScenarioAerodynamic
from pygeo.mphys import OM_DVGEOCOMP

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/NACA0012V4")
if gcomm.rank == 0:
    os.system("rm -rf 0 system processor* *.bin")
    os.system("cp -r 0.compressible 0")
    os.system("cp -r system.rhoJST system")
    # Exercise DAFoam's automatic substitution of exactDistanceFrozen at startup.
    replace_text_in_file("system/fvSchemes", "meshWave;", "exactDistance;")
    os.system("cp -r constant/turbulenceProperties.sa constant/turbulenceProperties")
    replace_text_in_file("constant/turbulenceProperties", "SpalartAllmaras;", "SpalartAllmarasNEG;")
gcomm.Barrier()

# Mach 0.75 freestream at 300 K.
T0 = 300.0
U0 = float(0.75 * np.sqrt(1.4 * 287.0 * T0))
p0 = 101325.0
rho0 = p0 / (287.0 * T0)
A0 = 0.1
twist0 = 3.0
nuTilda0 = 4.5e-5

daOptions = {
    "designSurfaces": ["wing"],
    "solverName": "DARhoJSTFoam",
    # Start the adjoint and each forward seed from the same decomposed case.
    "decomposeParDict": {"args": ["-force"]},
    "useAD": {"mode": "reverse", "dvName": "twist", "seedIndex": 0},
    "printDAOptions": False,
    "rhoJST": {
        # Preserve the wall treatment used for the reference results.
        "wallDissipation": "extrapolate",
        "shockSensor": "entropy",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.0156},
        # Run all four modes: ANKD (flow update, then the SA model's own nuTilda solve), ANK, ANKE (exact
        # Jacobian-vector products), then NK.
        "NewtonKrylov": {
            "ANKD_maxIters": 100,
            "ANK_maxIters": 300,
            "ANK_exitTol": 1e-3,
            "ANKE_maxIters": 100,
            "ANKE_exitTol": 1e-4,
            "NK_maxIters": 100,
            "finalRelTol": 1e-13,
        },
    },
    "primalInitCondition": {"U": [U0, 0.0, 0.0]},
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inout"], "value": [U0, 0.0, 0.0]},
        "T0": {"variable": "T", "patches": ["inout"], "value": [T0]},
        "p0": {"variable": "p", "patches": ["inout"], "value": [p0]},
        "nuTilda0": {"variable": "nuTilda", "patches": ["inout"], "value": [nuTilda0]},
        "useWallFunction": False,
        "thermo:mu": 1.8e-5,
    },
    "function": {
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "parallelToFlow",
            "patchVelocityInputName": "patchV",
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
        },
        "CL": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "normalToFlow",
            "patchVelocityInputName": "patchV",
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
        },
    },
    # Use the same tolerance for the tangent and adjoint solves to compare about 12 digits.
    "adjEqnOption": {"gmresRelTol": 1.0e-13, "pcFillLevel": 1, "jacMatReOrdering": "natural"},
    "adjStateOrdering": "cell",
    "normalizeStates": {"U": U0, "p": p0, "T": T0, "nuTilda": 1e-3},
    "inputInfo": {
        "aero_vol_coords": {"type": "volCoord", "components": ["solver", "function"]},
        "patchV": {
            "type": "patchVelocity",
            "patches": ["inout"],
            "flowAxis": "x",
            "normalAxis": "y",
            "components": ["solver", "function"],
        },
    },
}

meshOptions = {
    "gridFile": os.getcwd(),
    "fileType": "OpenFOAM",
    # point and normal for the symmetry plane
    "symmetryPlanes": [[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [[0.0, 0.0, 0.1], [0.0, 0.0, 1.0]]],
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
        self.add_subsystem("geometry", OM_DVGEOCOMP(file="FFD/wingFFD.xyz", type="ffd"))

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

        # Propagate the twist seed through the FFD and volume mesh.
        self.cruise.coupling.solver.add_dvgeo(self.geometry.nom_getDVGeo())

        # geometry setup
        self.geometry.nom_addRefAxis(name="wingAxis", xFraction=0.25, alignIndex="k")

        # Rotate both spanwise FFD sections together for the 2-D incidence perturbation.
        def twist(val, geo):
            """Apply the twist angle in degrees to both sections of geo in place."""
            for i in range(2):
                geo.rot_z["wingAxis"].coef[i] = -val[0]

        self.geometry.nom_addGlobalDV(dvName="twist", value=np.ones(1) * twist0, func=twist)

        # add the design variables to the dvs component's output
        self.dvs.add_output("twist", val=np.ones(1) * twist0)
        self.dvs.add_output("patchV", val=np.array([U0, 0.0]))
        # manually connect the dvs output to the geometry and cruise
        self.connect("twist", "geometry.twist")
        self.connect("patchV", "cruise.patchV")

        # define the design variables to the top level
        self.add_design_var("twist", lower=-10.0, upper=10.0, scaler=1.0)
        self.add_design_var("patchV", lower=[200.0, -10.0], upper=[350.0, 10.0], scaler=1.0)

        # add constraints and the objective
        self.add_objective("cruise.aero_post.CD", scaler=1.0)
        self.add_constraint("cruise.aero_post.CL", equals=0.3)


funcDict = {}
derivDict = {}
dvNames = ["twist", "patchV"]
dvIndices = [[0], [0, 1]]
funcNames = ["cruise.aero_post.functionals.CD", "cruise.aero_post.functionals.CL"]

# Compare the adjoint with one forward solve per design direction.
run_tests(om, Top, gcomm, daOptions, funcNames, dvNames, dvIndices, funcDict, derivDict)

if gcomm.rank == 0:
    reg_write_dict(funcDict, 1e-10, 1e-12)
    reg_write_dict(derivDict, 1e-8, 1e-12)
