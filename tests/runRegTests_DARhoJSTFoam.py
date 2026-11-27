#!/usr/bin/env python
"""
Run Python tests for DARhoJSTFoam: the adjoint total derivatives are verified
against central finite differences (FD) of the primal solutions (DARhoJSTFoam's
ANK/NK primal solver runs in the original, non-AD mode only, so the forward-mode
AD reference used by the other *Forward tests is not available).

Same channel case as runRegTests_DARhoSimpleFoamForward.py, but aero only:
no actuator disk (fvSource) and adiabatic walls (no heated wall). DARhoJSTFoam
supports only the SpalartAllmaras model (no fv3), and no wall functions are used
(the iterative wall function adds noise to the FD).
"""

from mpi4py import MPI
import os
import numpy as np
from testFuncs import *

import openmdao.api as om
from mphys import MPhysVariables
from mphys.core import Multipoint
from dafoam.mphys import DAFoamBuilder, OptFuncs
from mphys.scenarios import ScenarioAerodynamic
from pygeo.mphys import OM_DVGEOCOMP
from pygeo import geo_utils

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/ConvergentChannel")
if gcomm.rank == 0:
    os.system("rm -rf 0/* processor* *.bin")
    os.system("cp -r 0.compressible/* 0/")
    os.system("cp -r system.subsonic/* system/")
    os.system("cp -r constant/turbulenceProperties.sa constant/turbulenceProperties")
# adiabatic walls (no heated wall)
replace_text_in_file(
    "0/T",
    "        type            fixedValue;\n        value           uniform 310;",
    "        type            zeroGradient;",
)
gcomm.Barrier()

# aero setup
# Mach 0.3 at T = 300 K: U0 = 0.3*sqrt(1.4*287*300)
U0 = 104.0
p0 = 101325.0
# Normalize wall forces by the reference dynamic pressure and the 1 m² inlet area.
rhoRef = p0 / (287.0 * 300.0)
forceScale = 1.0 / (0.5 * rhoRef * U0**2 * 1.0)
nuTilda0 = 4.5e-4
nPatchFaces = 49

daOptions = {
    "designSurfaces": ["walls"],
    "solverName": "DARhoJSTFoam",
    "rhoJST": {
        "jst_coeffs": {
            "jst_k2": 0.5,
            "jst_k4": 0.02,
            "jst_sigma": 6.0,
            "jst_w0": 0.1,
            "jst_zeta": 1.0,
        },
        "ANK": {
            "maxIters": 300,  # Case override (default 200)
            "relTol": 1e-3,  # Case override (default 1e-8)
            "secondOrdSwitchTol": 1e-2,  # Case override (default 0.0)
            "CFL0": 5.0,
            "CFLMin0": 1.0,
            "CFLLimit": 1e5,
            "CFLFactor": 10.0,
            "CFLExponent": 0.5,
            "CFLCutback": 0.5,
            "stepMin": 0.01,
            "constCFLStep": 0.4,
            "physicalLSTol": 0.2,
            "physicalLSTolTurb": 0.99,
            "unsteadyLSTol": 1.0,
            "PCUpdateTol": 0.5,
            "JacobianLag": 10,
            "linResMax": 0.1,
            "charTimeStep": "none",  # Choices are "none" and "VLR".
            "charTimeStepPhi": 0.1,
            # "MachInf": 0.3,  # Required only for "VLR". Use the case Mach number.
            # "nuTildaRef": 0.01,  # Example override. By default use NK's value or 1000 * mean(mu/rho).
            # GMRES and preconditioner
            "GMRESRelTol": 0.05,
            "GMRESMaxIters": 40,
            "GMRESRestart": 40,  # Defaults to GMRESMaxIters when omitted.
            "ASMOverlap": 1,
            "GlobalPCIters": 1,
            "LocalPCIters": 1,
            "PCFillLevel": 2,
            "JacMatReOrdering": "natural",
        },
        "NK": {
            "active": True,  # Case override (default False)
            "maxIters": 100,
            "relTol": 1e-13,  # Case override (default 1e-8)
            "absTol": 1e-16,
            "CFL0": 10.0,
            "CFLMax": 1e8,
            "PCLag": 1,
            # "nuTildaRef": 0.01,  # Example override. Default is 1000 * mean(mu/rho).
            # GMRES and preconditioner
            "GMRESRelTol": 0.05,
            "GMRESMaxIters": 100,
            "GMRESRestart": 100,  # Defaults to GMRESMaxIters when omitted.
            "ASMOverlap": 1,
            "GlobalPCIters": 1,
            "LocalPCIters": 1,
            "PCFillLevel": 1,
            "JacMatReOrdering": "natural",
        },
    },
    "printDAOptions": False,
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inlet"], "value": [U0, 0.0, 0.0]},
        "p0": {"variable": "p", "patches": ["outlet"], "value": [p0]},
        "nuTilda0": {"variable": "nuTilda", "patches": ["inlet"], "value": [nuTilda0]},
        "useWallFunction": False,
        "thermo:mu": 1.0e-5,
    },
    "function": {
        "CD": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["walls"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": forceScale,
        },
        "CL": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["walls"],
            "directionMode": "fixedDirection",
            "direction": [0.0, 1.0, 0.0],
            "scale": forceScale,
        },
        "CMZ": {
            "type": "moment",
            "source": "patchToFace",
            "patches": ["walls"],
            "axis": [0.0, 0.0, 1.0],
            "center": [0.5, 0.5, 0.5],
            "scale": 1.0,
        },
        "TP1": {
            "type": "totalPressure",
            "source": "patchToFace",
            "patches": ["inlet"],
            "scale": 1.0 / (0.5 * U0 * U0),
        },
    },
    "adjEqnOption": {"gmresRelTol": 1.0e-12, "jacMatReOrdering": "natural"},
    "normalizeStates": {"U": U0, "p": p0, "nuTilda": 1e-3, "T": 300.0},
    "inputInfo": {
        "patchV": {
            "type": "patchVelocity",
            "patches": ["inlet"],
            "flowAxis": "x",
            "normalAxis": "y",
            "components": ["solver", "function"],
        },
        "nutilda_in": {
            "type": "patchVar",
            "varName": "nuTilda",
            "varType": "scalar",
            "patches": ["inlet"],
            "components": ["solver", "function"],
        },
        "patchPField": {
            "type": "patchField",
            "patches": ["outlet"],
            "fieldName": "p",
            "fieldType": "scalar",
            "distributed": False,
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

        # add the dv_geo object to the builder solver. This will be used to write deformed FFDs
        self.cruise.coupling.solver.add_dvgeo(self.geometry.nom_getDVGeo())

        # add the design variables to the dvs component's output
        self.dvs.add_output("patchV", val=np.array([U0, 0.0]))
        self.dvs.add_output("nutilda_in", val=np.array([nuTilda0]))
        self.dvs.add_output("patchPField", val=np.ones(nPatchFaces) * p0)
        # manually connect the dvs output to the geometry and cruise
        self.connect("patchV", "cruise.patchV")
        self.connect("nutilda_in", "cruise.nutilda_in")
        self.connect("patchPField", "cruise.patchPField")

        # define the design variables to the top level
        self.add_design_var("patchV", lower=-200.0, upper=200.0, scaler=1.0)
        self.add_design_var("nutilda_in", lower=-50.0, upper=50.0, scaler=1.0)
        self.add_design_var("patchPField", lower=-1000000.0, upper=1000000.0, scaler=1.0, indices=[20])

        # add constraints and the objective
        self.add_objective("cruise.aero_post.TP1", scaler=1.0)


prob = om.Problem()
prob.model = Top()
prob.setup(mode="rev")
om.n2(prob, show_browser=False, outfile="mphys_aero.html")
prob.run_model()

# Record the converged primal values before check_totals perturbs the inputs.
if gcomm.rank == 0:
    funcDict = {name: prob.get_val(f"cruise.aero_post.{name}").copy() for name in daOptions["function"]}

funcNames = [
    "cruise.aero_post.functionals.TP1",
    "cruise.aero_post.functionals.CMZ",
]
derivDict = {name: {} for name in funcNames}

# Use an absolute FD step suited to each design variable's scale.
for dvName, indices, step in [
    ("patchV", [0, 1], 1e-3),
    ("nutilda_in", [0], 1e-6),
    ("patchPField", [20], 1.0),
]:
    results = prob.check_totals(
        of=funcNames,
        wrt=[dvName],
        compact_print=True,
        step=step,
        form="central",
        step_calc="abs",
    )
    if gcomm.rank == 0:
        for funcName in funcNames:
            deriv = results[(funcName, dvName)]
            # Columns follow the selected design indices (column 0 is pressure face 20).
            for col, index in enumerate(indices):
                derivDict[funcName][f"{dvName}{index}-Adjoint"] = deriv["J_rev"][0, col]
                derivDict[funcName][f"{dvName}{index}-FD"] = deriv["J_fd"][0, col]

if gcomm.rank == 0:
    reg_write_dict(funcDict, 1e-10, 1e-12)
    reg_write_dict(derivDict, 1e-6, 1e-10)
