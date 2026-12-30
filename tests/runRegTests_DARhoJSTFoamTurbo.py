#!/usr/bin/env python
"""
Compare JST adjoint and forward AD derivatives of TPR, MFR and CMZ with respect
to blade shape and outlet pressure for an MRF compressor passage with
totalPressureDF and totalTemperatureDF inlet conditions.
"""

from mpi4py import MPI
import os
import numpy as np
from testFuncs import reg_write_dict, run_tests

import openmdao.api as om
from mphys import MPhysVariables
from mphys.core import Multipoint
from dafoam.mphys import DAFoamBuilder
from mphys.scenarios import ScenarioAerodynamic
from pygeo.mphys import OM_DVGEOCOMP
from pygeo import geo_utils

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/CompressorFluid")
if gcomm.rank == 0:
    os.system("rm -rf 0 processor* *.bin")
    os.system("cp -r 0.compressible 0")
    # inlet: total pressure and temperature (explicit isentropic BCs), velocity extrapolated from the
    # interior; outlet: static pressure equal to the inlet total pressure (101000 Pa), so the rotor
    # drives a forward flow through both boundaries (no backflow)
    os.system("cp -r 0/U.transonic 0/U")
    os.system("cp -r 0/p.transonic 0/p")
    os.system("cp -r 0/T.transonic 0/T")
    os.system("sed -i 's/pressureInletVelocity;/pressureInletOutletVelocity;/' 0/U")
    os.system("sed -i 's/totalPressure;/totalPressureDF;/; s/uniform 105000/uniform 101000/' 0/p")
    os.system("sed -i 's/totalTemperature;/totalTemperatureDF;/; /gamma/d' 0/T")
    # JST: internal energy and the JST fvSchemes/fvSolution of the NACA0012 DARhoJSTFoam test
    os.system("cp -r constant/thermophysicalProperties.e constant/thermophysicalProperties")
    # subsonic rotor speed, omega = -500 rad/s
    os.system("cp -r constant/MRFProperties.subsonic constant/MRFProperties")
    os.system("cp -r ../NACA0012V4/system.rhoJST/fvSolution system/fvSolution")
    os.system("cp -r ../NACA0012V4/system.rhoJST/fvSchemes system/fvSchemes")
    os.system("cp -r constant/turbulenceProperties.sa constant/turbulenceProperties")
gcomm.Barrier()

daOptions = {
    "designSurfaces": ["blade"],
    "solverName": "DARhoJSTFoam",
    "useAD": {"mode": "reverse", "dvName": "shape", "seedIndex": 0},
    "printDAOptions": False,
    # Two boundary updates leave a measurable error in the blade shape derivatives.
    "maxCorrectBCCalls": 3,
    "primalMinResTol": 1.0e-12,
    "primalMinResTolDiff": 1e4,
    "rhoJST": {
        # Preserve the wall treatment used for the reference results.
        "wallDissipation": "extrapolate",
        "shockSensor": "entropy",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.04},
        "NewtonKrylov": {
            "ANKD_maxIters": 100,
            "ANK_maxIters": 300,
            "ANK_exitTol": 1e-5,
            "NK_maxIters": 100,
            "finalRelTol": 1e-12,
        },
    },
    "primalBC": {
        "useWallFunction": True,
        "thermo:mu": 1.8e-5,
    },
    "function": {
        "TPR": {
            "type": "totalPressureRatio",
            "source": "patchToFace",
            "patches": ["inlet", "outlet"],
            "inletPatches": ["inlet"],
            "outletPatches": ["outlet"],
            "scale": 1.0,
        },
        "MFR": {
            "type": "massFlowRate",
            "source": "patchToFace",
            "patches": ["inlet"],
            "scale": -1.0,
        },
        "CMZ": {
            "type": "moment",
            "source": "patchToFace",
            "patches": ["blade"],
            "axis": [0.0, 0.0, 1.0],
            "center": [0.0, 0.0, 0.0],
            "scale": 1.0 / (0.5 * 10.0 * 10.0 * 1.0 * 1.0),
        },
    },
    "adjEqnOption": {"gmresRelTol": 1.0e-14, "gmresAbsTol": 1e-20, "pcFillLevel": 1, "jacMatReOrdering": "natural"},
    "adjStateOrdering": "cell",
    "normalizeStates": {"U": 100.0, "p": 100000.0, "nuTilda": 1e-3, "T": 300.0},
    "inputInfo": {
        "aero_vol_coords": {"type": "volCoord", "components": ["solver", "function"]},
        # outlet static pressure (fixedValue BC)
        "pOut": {
            "type": "patchVar",
            "varName": "p",
            "varType": "scalar",
            "patches": ["outlet"],
            "components": ["solver", "function"],
        },
    },
    # Start each seed from the same fields and preserve the periodic patches.
    "decomposeParDict": {"args": ["-force"], "preservePatches": ["per1", "per2"]},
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
        self.add_subsystem("geometry", OM_DVGEOCOMP(file="FFD/localFFD.xyz", type="ffd"))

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

        # Propagate the blade shape seed through the FFD and volume mesh.
        self.cruise.coupling.solver.add_dvgeo(self.geometry.nom_getDVGeo())

        # Select one FFD point of the blade
        pts = self.geometry.nom_getDVGeo().getLocalIndex(0)
        indexList = pts[1, 1, 1].flatten()
        PS = geo_utils.PointSelect("list", indexList)
        self.geometry.nom_addLocalDV(dvName="shape", pointSelect=PS, axis="y")

        # add the design variables to the dvs component's output
        self.dvs.add_output("shape", val=np.array([0.0]))
        self.dvs.add_output("pOut", val=np.array([101000.0]))
        # manually connect the dvs output to the geometry and cruise
        self.connect("shape", "geometry.shape")
        self.connect("pOut", "cruise.pOut")

        # define the design variables to the top level
        self.add_design_var("shape", lower=-10.0, upper=10.0, scaler=1.0)
        self.add_design_var("pOut", lower=90000.0, upper=110000.0, scaler=1e-5)

        # add constraints and the objective
        self.add_objective("cruise.aero_post.CMZ", scaler=1.0)
        self.add_constraint("cruise.aero_post.MFR", equals=0.1)
        self.add_constraint("cruise.aero_post.TPR", lower=1.0)


funcDict = {}
derivDict = {}
dvNames = ["shape", "pOut"]
dvIndices = [[0], [0]]
funcNames = ["cruise.aero_post.functionals." + name for name in ("TPR", "MFR", "CMZ")]

# Compare all three adjoint totals against each forward direction.
run_tests(om, Top, gcomm, daOptions, funcNames, dvNames, dvIndices, funcDict, derivDict)

if gcomm.rank == 0:
    reg_write_dict(funcDict, 1e-10, 1e-12)
    reg_write_dict(derivDict, 1e-8, 1e-12)
