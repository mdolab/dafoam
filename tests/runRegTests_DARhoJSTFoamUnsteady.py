#!/usr/bin/env python
"""
Compare checkpointed BDF2 adjoint and forward AD twist derivatives for a
20-step impulsively started transonic NACA0012. Check final CD, CL and mean CD.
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
    "useAD": {"mode": "reverse"},
    "decomposeParDict": {"args": ["-force"]},
    "unsteadyCompOutput": {"CD": ["CD"], "CL": ["CL"], "CDMean": ["CDMean"]},
    "adjEqnOption": {"gmresRelTol": 1e-13, "gmresAbsTol": 1e-20, "pcFillLevel": 1, "jacMatReOrdering": "natural"},
    "adjStateOrdering": "cell",
    "inputInfo": {"aero_vol_coords": {"type": "volCoord", "components": ["solver", "function"]}},
    "rhoJST": {
        # 20 time steps of 5e-5 s (about a quarter of the chord flow-through time), write the last step only
        "unsteady": {"active": True, "deltaT": 5e-5, "endTime": 1e-3, "writeInterval": 20, "checkpointInterval": 6},
        "shockSensor": "entropy",
        # Cover the mirrored wall state and its unsteady adjoint.
        "wallDissipation": "mirror",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.0156},
        # each time step: ANK until the residual drops 1e-5 relative to the initial residual of that step
        "NewtonKrylov": {
            # Keep the linear solves consistent with the reference time history.
            "gmresRelTol": 0.01,
            "gmresMaxIters": 100,
            "asmOverlap": 2,
            "globalPCIters": 2,
            "localPCIters": 3,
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
        # Average the final four steps, including a checkpoint boundary.
        "CDMean": {
            "type": "force",
            "source": "patchToFace",
            "patches": ["wing"],
            "directionMode": "fixedDirection",
            "direction": [cosA, sinA, 0.0],
            "scale": 1.0 / (0.5 * rho0 * U0 * U0 * A0),
            "timeOp": "average",
            "nStepsFrac": 0.2,
        },
    },
    "normalizeStates": {"U": U0, "p": p0, "T": T0, "nuTilda": 1e-3},
}


meshOptions = {
    "gridFile": os.getcwd(),
    "fileType": "OpenFOAM",
    # point and normal for the symmetry plane
    "symmetryPlanes": [[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], [[0.0, 0.0, 0.1], [0.0, 0.0, 1.0]]],
}


class Top(om.Group):
    def setup(self):
        # The forward reference uses the original trajectory, independently
        # checking the adjoint's replay of the missing intermediate steps.
        if daOptions["useAD"]["mode"] == "forward":
            daOptions["rhoJST"]["unsteady"]["checkpointInterval"] = 1
        self.add_subsystem("dvs", om.IndepVarComp(), promotes=["*"])
        self.add_subsystem("geometry", OM_DVGEOCOMP(file="FFD/wingFFD.xyz", type="ffd"), promotes=["*"])
        self.add_subsystem(
            "cruise", DAFoamBuilderUnsteady(solver_options=daOptions, mesh_options=meshOptions), promotes=["*"]
        )
        self.connect("x_aero0_geometry_output", "x_aero")

    def configure(self):
        points = self.cruise.get_surface_mesh()
        self.geometry.nom_add_discipline_coords(MPhysVariables.Aerodynamics.Surface.Geometry, points)
        self.cruise.solver.add_dvgeo(self.geometry.nom_getDVGeo())
        self.geometry.nom_addRefAxis(name="wingAxis", xFraction=0.25, alignIndex="k")

        def twist(val, geo):
            """Rotate both spanwise sections equally, keeping the initial freestream fixed."""
            geo.rot_z["wingAxis"].coef[:] = -val[0]

        self.geometry.nom_addGlobalDV(dvName="twist", value=np.zeros(1), func=twist)
        self.dvs.add_output("x_aero0_geometry_input", val=points, distributed=True)
        self.dvs.add_output("twist", val=np.zeros(1))
        self.add_design_var("twist", lower=-5.0, upper=5.0)
        self.add_objective("CDMean")
        self.add_constraint("CL", equals=0.2)
        self.add_constraint("CD", upper=0.1)


funcDict = {}
derivDict = {}
funcNames = ["CD", "CL", "CDMean"]
run_tests(om, Top, gcomm, daOptions, funcNames, ["twist"], [[0]], funcDict, derivDict)

if gcomm.rank == 0:
    reg_write_dict(funcDict, 1e-10, 1e-12)
    reg_write_dict(derivDict, 1e-8, 1e-12)
    # Check the two AD modes directly, independently of the stored references.
    for name in funcNames:
        pair = derivDict[name]
        adjoint = pair["twist0-Adjoint"][0]
        forward = pair["twist0-ForwardAD"]
        print(f"{name} twist relative error: {abs(adjoint - forward) / abs(forward):.4e}")
        np.testing.assert_allclose(adjoint, forward, rtol=1e-12, atol=0.0, equal_nan=False)
