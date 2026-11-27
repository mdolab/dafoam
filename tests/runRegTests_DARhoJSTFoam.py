#!/usr/bin/env python
"""
Run Python tests for DARhoJSTFoam: the adjoint total derivatives are verified
against central finite differences (FD) of the primal solutions (DARhoJSTFoam's
ANK/NK primal solver runs in the original, non-AD mode only, so the forward-mode
AD reference used by the other *Forward tests is not available).

Same case and functions as runRegTests_DARhoSimpleFoamForward.py, but aero only:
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
# DARhoJSTFoam settings: the viscous stress scheme and the JST coefficients in fvSchemes,
# and the ANK/NK primal solver options in fvSolution
replace_text_in_file(
    "system/fvSchemes",
    "    div(pc)                                             bounded Gauss upwind;",
    "    div(pc)                                             bounded Gauss upwind;\n"
    + "    div(tauMC)                                          Gauss linear;",
)
replace_text_in_file(
    "system/fvSchemes",
    "wallDist",
    "jst_k2 0.5;\njst_k4 0.02;\njst_sigma 6;\njst_w0 0.1;\njst_zeta 1;\n\nwallDist",
)
replace_text_in_file(
    "system/fvSolution",
    "potentialFlow",
    "ANK\n{\n    active true;\n    maxIters 300;\n    relTol 1e-3;\n    secondOrdSwitchTol 1e-2;\n}\n"
    + "NewtonKrylov\n{\n    active true;\n    maxIters 100;\n    relTol 1e-13;\n    PCFillLevel 1;\n}\n"
    + "potentialFlow",
)
gcomm.Barrier()

# aero setup
# Mach 0.3 at T = 300 K: U0 = 0.3*sqrt(1.4*287*300)
U0 = 104.0
p0 = 101325.0
nuTilda0 = 4.5e-4
nPatchFaces = 49

daOptions = {
    "designSurfaces": ["walls"],
    "solverName": "DARhoJSTFoam",
    "primalMinResTol": 1.0e-11,
    "primalMinResTolDiff": 1e4,
    "printDAOptions": False,
    "useAD": {"mode": "reverse", "seedIndex": 0, "dvName": "shape"},
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inlet"], "value": [U0, 0.0, 0.0]},
        "p0": {"variable": "p", "patches": ["outlet"], "value": [p0]},
        "nuTilda0": {"variable": "nuTilda", "patches": ["inlet"], "value": [nuTilda0]},
        "useWallFunction": False,
        "thermo:mu": 1.0e-5,
    },
    "function": {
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
    "adjEqnOption": {"gmresRelTol": 1.0e-12, "pcFillLevel": 1, "jacMatReOrdering": "natural"},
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


def run_tests_fd(om, Top, comm, funcNames, dvNames, dvIndices, fdSteps, funcDict, derivDict):
    """
    Compute the adjoint total derivatives and verify them against central finite
    differences: dF/dx_i ~ (F(x + h e_i) - F(x - h e_i)) / (2 h)

    Inputs:
        dvNames, dvIndices: the design variables and the indices to check, e.g.,
        ["patchV"], [[0, 1]]
        fdSteps: the FD step for each design variable, e.g., [1e-3]

    Outputs:
        funcDict: the function values at the baseline
        derivDict: derivDict[funcName]["<dvName><index>-Adjoint"] and
        derivDict[funcName]["<dvName><index>-FD"]
    """

    # adjoint-deriv
    prob = om.Problem()
    prob.model = Top()
    prob.setup(mode="rev")
    om.n2(prob, show_browser=False, outfile="mphys_aero.html")
    prob.run_model()
    totals = prob.compute_totals(of=funcNames)

    if comm.rank == 0:
        print(totals)
    for funcName in funcNames:
        funcDict[funcName] = prob.get_val(funcName)
        derivDict[funcName] = {}

    # FD-deriv, each primal is warm started from the previous solution
    for i, dvName in enumerate(dvNames):
        h = fdSteps[i]
        x0 = prob.get_val(dvName).copy()
        for tempI, index in enumerate(dvIndices[i]):
            funcVals = []
            for sign in [1.0, -1.0]:
                x = x0.copy()
                x[index] += sign * h
                prob.set_val(dvName, x)
                prob.run_model()
                funcVals.append({f: prob.get_val(f)[0] for f in funcNames})
            prob.set_val(dvName, x0)

            for funcName in funcNames:
                adj = totals[(funcName, dvName)][0][tempI]
                fd = (funcVals[0][funcName] - funcVals[1][funcName]) / (2.0 * h)
                derivDict[funcName]["%s%i-Adjoint" % (dvName, index)] = [adj]
                derivDict[funcName]["%s%i-FD" % (dvName, index)] = fd
                if comm.rank == 0:
                    print(
                        "%s wrt %s[%i]: Adjoint %.12e FD %.12e RelErr %.3e"
                        % (funcName, dvName, index, adj, fd, abs(adj - fd) / max(abs(fd), 1e-16))
                    )

    # run the baseline again so the case is left at the baseline solution
    prob.run_model()


funcDict = {}
derivDict = {}

dvNames = ["patchV", "nutilda_in", "patchPField"]
dvIndices = [[0, 1], [0], [20]]
fdSteps = [1e-3, 1e-6, 1.0]
funcNames = [
    "cruise.aero_post.functionals.TP1",
    "cruise.aero_post.functionals.CMZ",
]

# run the adjoint and FD ref
run_tests_fd(om, Top, gcomm, funcNames, dvNames, dvIndices, fdSteps, funcDict, derivDict)

# write the test results
if gcomm.rank == 0:
    reg_write_dict(derivDict, 1e-6, 1e-10)
