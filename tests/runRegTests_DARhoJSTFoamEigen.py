#!/usr/bin/env python
"""
Check the global stability analysis of DARhoJSTFoam: converge the steady subsonic NACA0012 flow with SST,
then compute the two eigenvalues of the flow Jacobian nearest a real shift with computeEigenvalues.
Verify the steady CD and CL, and the real and imaginary parts of the eigenvalues.
"""

from mpi4py import MPI
import os
import numpy as np
from testFuncs import reg_write_dict, replace_text_in_file
from dafoam import PYDAFOAM

gcomm = MPI.COMM_WORLD

os.chdir("./reg_test_files-main/NACA0012V4")
if gcomm.rank == 0:
    os.system("rm -rf 0 system processor* *.bin eigenvalues.csv")
    os.system("cp -r 0.compressible 0")
    os.system("cp -r system.rhoJST system")
    os.system("cp -r constant/turbulenceProperties.sst constant/turbulenceProperties")
    # Use the JST upwind scheme for both SST transport equations.
    replace_text_in_file("system/fvSchemes", "div(phi,nuTilda)", "div(phi,k) bounded Gauss upwind;\n    div(phi,omega)")
    # Relax k and omega during the segregated ANKD startup.
    with open("system/fvSolution", "a") as f:
        f.write("\nrelaxationFactors { equations { k 0.7; omega 0.7; } }\n")
gcomm.Barrier()

# Mach 0.5 freestream at 300 K and 3 deg angle of attack
T0 = 300.0
U0 = float(0.5 * np.sqrt(1.4 * 287.0 * T0))
p0 = 101325.0
rho0 = p0 / (287.0 * T0)
A0 = 0.1
alpha = 3.0 * np.pi / 180.0
# plain floats: the DAFoam options do not accept numpy types
cosA, sinA = float(np.cos(alpha)), float(np.sin(alpha))
UInf = [U0 * cosA, U0 * sinA, 0.0]
k0, omega0 = 0.33, 2171.0

daOptions = {
    "designSurfaces": ["wing"],
    "solverName": "DARhoJSTFoam",
    # primal and eigenvalues only
    "useAD": {"mode": "none"},
    "rhoJST": {
        "shockSensor": "entropy",
        # Cover the zero momentum jump at the walls. The default is extrapolate.
        "wallDissipation": "zeroGradient",
        "jst_coeffs": {"jst_k2": 0.25, "jst_k4": 0.0156},
        # the eigenvalue problem is linearized about the steady state, so converge it tightly
        "NewtonKrylov": {
            "ANKD_maxIters": 100,
            "ANK_maxIters": 300,
            "ANK_exitTol": 1e-3,
            "NK_maxIters": 200,
            "gmresMaxIters": 200,
            "finalRelTol": 1e-10,
        },
    },
    "primalInitCondition": {"U": UInf},
    "primalBC": {
        "U0": {"variable": "U", "patches": ["inout"], "value": UInf},
        "T0": {"variable": "T", "patches": ["inout"], "value": [T0]},
        "p0": {"variable": "p", "patches": ["inout"], "value": [p0]},
        "k0": {"variable": "k", "patches": ["inout"], "value": [k0]},
        "omega0": {"variable": "omega", "patches": ["inout"], "value": [omega0]},
        "useWallFunction": True,
        "thermo:mu": 1.8e-5,
    },
    "function": {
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
    },
}

DASolver = PYDAFOAM(options=daOptions, comm=gcomm)
DASolver()
if DASolver.primalFail:
    raise RuntimeError("The steady flow failed to converge")

funcs = {}
DASolver.evalFunctions(funcs)

# two eigenvalues nearest the shift (1/s), at most 20 Krylov-Schur iterations
eigenvalues = DASolver.computeEigenvalues(2, shift=100.0, oscillatory=False, maxIters=20)

if gcomm.rank == 0:
    funcDict = {"CD": funcs["CD"], "CL": funcs["CL"]}
    # sort so that the order of a conjugate pair does not matter
    eigenvalues = np.sort_complex(eigenvalues)
    eigenDict = {"eigenReal": eigenvalues.real, "eigenImag": eigenvalues.imag}
    reg_write_dict(funcDict, 1e-8, 1e-12)
    # the eigenvalues converge to the Krylov-Schur tolerance only
    reg_write_dict(eigenDict, 1e-5, 1e-8)
