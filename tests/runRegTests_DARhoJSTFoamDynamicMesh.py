#!/usr/bin/env python
"""
Compare checkpointed BDF2 adjoint and forward AD shape and field derivatives for a
NACA0012 that pitches and plunges with a rigid mesh. Check final CL and mean CD.
"""

from mpi4py import MPI
import os
import numpy as np
from testFuncs import reg_write_dict, run_tests

import openmdao.api as om
from mphys import MPhysVariables
from dafoam.mphys.mphys_dafoam import DAFoamBuilderUnsteady
from pygeo.mphys import OM_DVGEOCOMP

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/NACA0012DynamicMeshV4")
if gcomm.rank == 0:
    os.system("rm -rf 0 system processor* *.bin")
    os.system("cp -r 0.compressible 0")
    os.system("cp -r system.rhoJST system")
    os.system("cp constant/turbulenceProperties.sa constant/turbulenceProperties")
    # Pitch by 1 deg about the quarter chord and plunge by 1 mm
    os.system("cp constant/dynamicMeshDict.rhoJST.rigid constant/dynamicMeshDict")
gcomm.Barrier()

# Freestream conditions
T0 = 300.0
U0 = 100.0
p0 = 101325.0
rho0 = p0 / (287.0 * T0)
A0 = 0.1

daOptions = {
    "designSurfaces": ["wing"],
    "solverName": "DARhoJSTFoam",
    "useAD": {"mode": "reverse"},
    "decomposeParDict": {"args": ["-force"]},
    "unsteadyCompOutput": {"CL": ["CL"], "CDMean": ["CDMean"]},
    "adjEqnOption": {"gmresRelTol": 1e-13, "gmresAbsTol": 1e-20, "pcFillLevel": 1, "jacMatReOrdering": "natural"},
    "adjStateOrdering": "cell",
    "inputInfo": {
        "aero_vol_coords": {"type": "volCoord", "components": ["solver", "function"]},
        "betaFINuTilda": {
            "type": "field",
            "fieldName": "betaFINuTilda",
            "fieldType": "scalar",
            "distributed": False,
            "components": ["solver", "function"],
        },
    },
    "rhoJST": {
        # Preserve the wall treatment used for the reference results.
        "wallDissipation": "extrapolate",
        # Four physical steps exercise the initial backward Euler step, BDF2, and one checkpoint boundary.
        "unsteady": {"active": True, "deltaT": 5e-5, "endTime": 2e-4, "writeInterval": 4, "checkpointInterval": 3},
        "NewtonKrylov": {
            # Keep the linear solves consistent with the reference time history.
            "gmresRelTol": 0.01,
            "gmresMaxIters": 100,
            "asmOverlap": 2,
            "globalPCIters": 2,
            "localPCIters": 3,
            "ANK_maxIters": 60,
            "NK_maxIters": 0,
            "finalRelTol": 1e-5,
        },
    },
    "primalBC": {"useWallFunction": False},
    "function": {
        # the value of the last time step
        "CL": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": [0.0, 1.0, 0.0],
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
        },
        # Average the final two steps, including the checkpoint boundary.
        "CDMean": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": [1.0, 0.0, 0.0],
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
            "timeOp": "average",
            "nStepsFrac": 0.5,
        },
    },
    "normalizeStates": {"U": U0, "p": p0, "T": T0, "nuTilda": 1e-3},
}

meshOptions = {
    "gridFile": os.getcwd(),
    "fileType": "OpenFOAM",
    "useRotations": False,
    # point and normal for the symmetry plane
    "symmetryPlanes": [[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [[0.0, 0.0, 0.1], [0.0, 0.0, 1.0]]],
}

nCells = 4032
# The four-rank field uses processor-local cell ordering concatenated by rank.
# These cells have large derivatives for CL (0) and for CDMean (3504).
fieldIndices = [0, 3504]


class Top(om.Group):
    def setup(self):
        # The forward reference uses the original trajectory, independently
        # checking the adjoint's replay of the missing intermediate steps.
        if daOptions["useAD"]["mode"] == "forward":
            daOptions["rhoJST"]["unsteady"]["checkpointInterval"] = 1
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])
        self.add_subsystem("geometry", OM_DVGEOCOMP(file="FFD/FFD.xyz", type="ffd"), promotes=["*"])
        self.add_subsystem(
            "cruise", DAFoamBuilderUnsteady(solver_options=daOptions, mesh_options=meshOptions), promotes=["*"]
        )
        self.connect("x_aero0_geometry_output", "x_aero")

    def configure(self):
        points = self.cruise.get_surface_mesh()
        self.geometry.nom_add_discipline_coords(MPhysVariables.Aerodynamics.Surface.Geometry, points)
        self.cruise.solver.add_dvgeo(self.geometry.nom_getDVGeo())
        # Move one upper FFD point of both spanwise sections in y
        pts = self.geometry.nom_getDVGeo().getLocalIndex(0)
        shapes = [{pts[2, 1, k]: np.array([0.0, 1.0, 0.0]) for k in range(pts.shape[2])}]
        self.geometry.nom_addShapeFunctionDV(dvName="shape", shapes=shapes)
        self.dvs.add_output("x_aero0_geometry_input", val=points, distributed=True)
        self.dvs.add_output("shape", val=np.zeros(1))
        # The replicated field has one scalar per cell
        self.dvs.add_output("betaFINuTilda", val=np.ones(nCells), distributed=False)
        self.add_design_var("shape", lower=-0.1, upper=0.1)
        self.add_design_var("betaFINuTilda", lower=-5.0, upper=10.0, indices=fieldIndices)
        self.add_objective("CDMean")
        self.add_constraint("CL", equals=0.2)


funcDict = {}
derivDict = {}
funcNames = ["CL", "CDMean"]
dvNames = ["shape", "betaFINuTilda"]
dvIndices = [[0], fieldIndices]
run_tests(om, Top, gcomm, daOptions, funcNames, dvNames, dvIndices, funcDict, derivDict)

if gcomm.rank == 0:
    reg_write_dict(funcDict, 1e-10, 1e-12)
    reg_write_dict(derivDict, 1e-8, 1e-16)
    # Check the two AD modes directly, independently of the stored references.
    for name in funcNames:
        pair = derivDict[name]
        for dv in [f"{dvName}{i}" for dvName, indices in zip(dvNames, dvIndices) for i in indices]:
            adjoint = pair[f"{dv}-Adjoint"][0]
            forward = pair[f"{dv}-ForwardAD"]
            print(f"{name} {dv} relative error: {abs(adjoint - forward) / abs(forward):.4e}")
            np.testing.assert_allclose(adjoint, forward, rtol=1e-10, atol=0.0, equal_nan=False)
