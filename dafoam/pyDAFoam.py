#!/usr/bin/env python

"""

DAFoam  : Discrete Adjoint with OpenFOAM
Version : v5

Description:
The Python interface to DAFoam. It controls the adjoint
solvers and external modules for design optimization

"""

__version__ = "5.2.2"

import subprocess
import os
import sys
import copy
import shutil
import numpy as np
from mpi4py import MPI
from collections import OrderedDict
import petsc4py
from petsc4py import PETSc

petsc4py.init(sys.argv)

import openmdao.api as om


class DAOPTION(object):
    """
    Define a set of options to use in PYDAFOAM and set their initial values.
    This class will be used by PYDAFOAM._getDefOptions()

    NOTE: Give an initial value for a new option, this help PYDAFOAM determine the type of this
    option. If it is a list, give at least one default value. If it is a dict, you can leave it
    blank, e.g., {}. Also, use ## to add comments before the new option such that these comments
    will be  picked up by Doxygen. If possible, give examples.

    NOTE: We group these options into three categories.
    - The basic options are those options that will be used for EVERY solvers and EVERY cases.
    - The intermediate options are options that will be used in some of solvers for special
      situation (e.g., primalVarBounds to prevent solution from divergence).
    - The advanced options will be used in special situation to improve performance, e.g.,
      maxResConLv4JacPCMat to reduce memory of preconditioner. Its usage is highly case dependent.
      It may also include options that have a default value that is rarely changed, except for
      very special situation.
    """

    def __init__(self):

        # *********************************************************************************************
        # *************************************** Basic Options ***************************************
        # *********************************************************************************************

        ## The name of the DASolver to use for primal and adjoint computation.
        ## See dafoam/src/adjoint/DASolver for more details
        ## Currently support:
        ## - DASimpleFoam:            Incompressible steady-state flow solver for Navier-Stokes equations
        ## - DASimpleTFoam:           Incompressible steady-state flow solver for Navier-Stokes equations with temperature
        ## - DAPisoFoam:              Incompressible transient flow solver for Navier-Stokes equations
        ## - DAPimpleFoam:            Incompressible transient flow solver for Navier-Stokes equations
        ## - DARhoSimpleFoam:         Compressible steady-state flow solver for Navier-Stokes equations (subsonic)
        ## - DARhoSimpleCFoam:        Compressible steady-state flow solver for Navier-Stokes equations (transonic)
        ## - DATurboFoam:             Compressible steady-state flow solver for Navier-Stokes equations (turbomachinery)
        ## - DASolidDisplacementFoam: Steady-state structural solver for linear elastic equations
        self.solverName = "DASimpleFoam"

        ## The convergence residual tolerance for the primal solver. If the primal can not converge to 2 orders
        ## of magnitude (default) higher than this tolerance, the primal solution will return fail=True
        self.primalMinResTol = 1.0e-8

        ## The convergence function std and slope tolerances for the primal solver, defined per function.
        ## The keys are the function names (defined in "function") and each value is a dict with:
        ## stdTol: the tolerance of the function oscillation standard deviation
        ## slopeTol: the tolerance of the function least-squares slope. Default: the same as stdTol
        ## nStepsFrac: the fraction of elapsed iterations to use as the std/slope window. Default: 0.2, i.e.,
        ##          we always use the last 20% of elapsed iterations to compute the std and slope
        ## normalize: True: divide the std and slope by the window mean (relative values); False: use the
        ##          absolute std and slope, e.g., for CM whose mean can be close to zero. Default: True
        ## The case is converged only if all functions satisfy their own stdTol and slopeTol.
        ## An empty dict (default) deactivates this convergence check. Example
        ## "primalFuncStdTol": {
        ##     "CD": {"stdTol": 1e-4, "slopeTol": 1e-5, "nStepsFrac": 0.2, "normalize": True},
        ##     "CM": {"stdTol": 1e-5, "normalize": False},
        ## }
        self.primalFuncStdTol = {}

        ## The boundary condition for primal solution. The keys should include "variable", "patch",
        ## and "value". For turbulence variable, one can also set "useWallFunction" [bool].
        ## Note that setting "primalBC" will overwrite any values defined in the "0" folder.
        ## The primalBC setting will be printed to screen for each primal solution during the optimization
        ## Example
        ##    "primalBC": {
        ##        "U0": {"variable": "U", "patches": ["inlet"], "value": [10.0, 0.0, 0.0]},
        ##        "p0": {"variable": "p", "patches": ["outlet"], "value": [101325.0]},
        ##        "nuTilda0": {"variable": "nuTilda", "patches": ["inlet"], "value": [1.5e-4]},
        ##        "useWallFunction": True,
        ##    },
        self.primalBC = {}

        ## A general function to read the initial values from DAOption, and set
        ## the corresponding values to the initial field.
        ## Example
        ## "primalInitCondition":
        ## {
        ##     "U": [10.0, 0.0, 0.0],
        ##     "p": 101325.0
        ## }
        self.primalInitCondition = {}

        ## Replace the initial U with a potential-flow solution (after primalInitCondition and primalBC are set).
        ## This avoids the startup transient from a uniform field that can push cells near junctions onto the
        ## primalVarBounds. No OpenFOAM setting is needed. UMax caps |U| (direction kept) to remove the
        ## potential-flow singularities at sharp corners. The default 1e16 effectively disables the cap.
        ## The velocity potential solve is incompressible. For compressible cases (detected automatically
        ## from fluidThermo), one isentropic correction estimates T and p from the change in each cell's
        ## speed after capping. T stays above or equal to half its initial value. The initializer then
        ## updates rho and energy before computing mass flux. The primal solver resolves any remaining
        ## mass imbalance. writeFields: write PhiPotential, UPotential, pPotential, and TPotential
        ## to the start time folder for inspection.
        ## Example
        ## "potentialFlowInit": {"active": True, "UMax": 1.5 * U0}
        self.potentialFlowInit = {"active": False, "UMax": 1e16, "nNonOrthCorr": 20, "writeFields": False}

        ## State normalization for dRdWT computation. Typically, we set far field value for each state
        ## variable. NOTE: If you forget to set normalization value for a state variable, the adjoint
        ## may not converge or it may be inaccurate! For "phi", use 1.0 to normalization
        ## Example
        ##     normalizeStates = {"U": 10.0, "p": 101325.0, "phi": 1.0, "nuTilda": 1.e-4}
        self.normalizeStates = {}

        ## Information on objective and constraint functions. Each function requires a different input form
        ## But for all functions, we need to give a name to the function, e.g., CD or any
        ## other preferred name. Then, define the type of function (e.g., force, moment; we need to use
        ## the reserved type names), how to select the discrete mesh faces to compute the function
        ## (e.g., we select them from the name of a patch patchToFace), the name of the patch (wing)
        ## for patchToFace, the scaling factor "scale". For forces, we need to project the force vector to a
        ## specific direction. For transient functions with "timeOp": "average", users can optionally set
        ## "nStepsFrac" to average over the last fraction of available samples; the default is 0.2.
        ## The following example defines that CD is the force that is parallel to flow
        ## (parallelToFlow). Alternative, we can also use fixedDirection and provide a direction key for
        ## force, i.e., "directionMode": "fixedDirection", "direction": [1.0, 0.0, 0.0]. Since we select
        ## parallelToFlow, we need to prescribe the name of angle of patchVelocityInputName to determine
        ## the flow direction.
        ## NOTE: if patchVelocity not added in inputInfo, we can NOT use parallelToFlow.
        ## For this case, we have to use "directionMode": "fixedDirection".
        ## Example
        ##     "function": {
        ##         "CD": {
        ##             "type": "force",
        ##             "source": "patchToFace",
        ##             "patches": ["wing"],
        ##             "directionMode": "parallelToFlow",
        ##             "patchVelocityInputName": "patchV",
        ##             "scale": 1.0 / (0.5 * UmagIn * UmagIn * ARef),
        ##         },
        ##         "CL": {
        ##             "type": "force",
        ##             "source": "patchToFace",
        ##             "patches": ["wing"],
        ##             "directionMode": "normalToFlow",
        ##             "patchVelocityInputName": "patchV",
        ##             "scale": 1.0 / (0.5 * UmagIn * UmagIn * ARef),
        ##         },
        ##         "CMZ": {
        ##             "type": "moment",
        ##             "source": "patchToFace",
        ##             "patches": ["wing"],
        ##             "axis": [0.0, 0.0, 1.0],
        ##             "center": [0.25, 0.0, 0.05],
        ##             "scale": 1.0 / (0.5 * UmagIn * UmagIn * ARef * LRef),
        ##         },
        ##         "TPR": {
        ##             "type": "totalPressureRatio",
        ##             "source": "patchToFace",
        ##             "patches": ["inlet", "outlet"],
        ##             "inletPatches": ["inlet"],
        ##             "outletPatches": ["outlet"],
        ##             "scale": 1.0,
        ##         },
        ##         "TTR": {
        ##             "type": "totalTemperatureRatio",
        ##             "source": "patchToFace",
        ##             "patches": ["inlet", "outlet"],
        ##             "inletPatches": ["inlet"],
        ##             "outletPatches": ["outlet"],
        ##             "scale": 1.0,
        ##         },
        ##         "MFR": {
        ##             "part1": {
        ##                 "type": "massFlowRate",
        ##                 "source": "patchToFace",
        ##                 "patches": ["inlet"],
        ##                 "scale": -1.0,
        ##                 "addToAdjoint": True,
        ##             }
        ##         },
        ##        "TP": {
        ##            "type": "totalPressure",
        ##            "source": "patchToFace",
        ##            "patches": ["inlet"],
        ##            "scale": 1.0 / (0.5 * U0 * U0),
        ##        },
        ##        "NU": {
        ##            "type": "wallHeatFlux",
        ##            "source": "patchToFace",
        ##            "patches": ["ubend"],
        ##            "scale": 1.0,
        ##        },
        ##        "VMS": {
        ##            "type": "vonMisesStressKS",
        ##            "source": "boxToCell",
        ##            "min": [-10.0, -10.0, -10.0],
        ##            "max": [10.0, 10.0, 10.0],
        ##            "scale": 1.0,
        ##            "coeffKS": 2.0e-3,
        ##        },
        ##        "M": {
        ##            "type": "mass",
        ##            "source": "boxToCell",
        ##            "min": [-10.0, -10.0, -10.0],
        ##            "max": [10.0, 10.0, 10.0],
        ##            "scale": 1.0,
        ##        },
        ##        "THRUST": {
        ##            "type": "variableVolSum",
        ##            "source": "boxToCell",
        ##            "min": [-50.0, -50.0, -50.0],
        ##            "max": [50.0, 50.0, 50.0],
        ##            "varName": "fvSource",
        ##            "varType": "vector",
        ##            "component": 0,
        ##            "isSquare": 0,
        ##            "scale": 1.0,
        ##        },
        ##        "COP": {
        ##            "type": "centerOfPressure",
        ##            "source": "patchToFace",
        ##            "patches": ["wing"],
        ##            "axis": [1.0, 0.0, 0.0],
        ##            "forceAxis": [0.0, 1.0, 0.0],
        ##            "center": [0, 0, 0],
        ##            "scale": 1.0,
        ##            "addToAdjoint": True,
        ##        },
        ##    },
        ## For moment, if a momentCenter input exists in inputInfo, the moment center is dynamically
        ## updated from that input for all moment functions.
        self.function = {}

        ## General input information. Different type of inputs require different keys
        ## For patchVelocity, we need to set a list of far field patch names from which the angle of
        ## attack is computed, this is usually a far field patch. Also, we need to prescribe
        ## flow and normal axies, and alpha = atan( U_normal / U_flow ) at patches
        ## Example
        ##     inputInfo = {
        ##         "aero_vol_coords" : {"type": "volCoord", "addToSolver": True},
        ##         "patchV" = {
        ##             "type": "patchVelocity",
        ##             "patches": ["farField"],
        ##             "flowAxis": "x",
        ##             "normalAxis": "y",
        ##             "addToSolver": True,
        ##         },
        ##         "mc" = {
        ##             "type": "momentCenter",
        ##             "addToSolver": True,
        ##         },
        ##         "ux0" = {
        ##             "type": "patchVariable",
        ##             "patches": ["inlet"],
        ##             "variable": "U",
        ##             "comp": 0,
        ##             "addToSolver": True,
        ##         },
        ##     }
        self.inputInfo = {}

        ## General input information. Different type of outputs require different keys
        ## Example
        ##     outputInfo = {
        ##         "T_conduct" : {"type": "thermalVar", "patches": ["wing"]},
        ##         "f_aero": {"type": "surfForce", "patches": ["wing"]}
        ##     }
        self.outputInfo = {}

        ## List of patch names for the design surface. These patch names need to be of wall type
        ## and shows up in the constant/polyMesh/boundary file
        self.designSurfaces = ["ALL_OPENFOAM_WALL_PATCHES"]

        # *********************************************************************************************
        # ****************************** Intermediate Options *****************************************
        # *********************************************************************************************

        ## Information for the finite volume source term, which will be added in the momentum equation
        ## We support multiple source terms
        ## Example
        ## "fvSource": {
        ##     "disk1": {
        ##         "type": "actuatorDisk", # Actuator disk source. This is a child class in DAFvSource
        ##         "source": "cylinderAnnulusToCell", # Define a volume to add the fvSource term
        ##         "p1": [-0.4, -0.1, 0.05],  # p1 and p2 define the axis and width
        ##         "p2": [-0.1, -0.1, 0.05],  # p2-p1 should be streamwise
        ##         "innerRadius": 0.01,
        ##         "outerRadius": 0.5,
        ##         "rotDir": "left",
        ##         "scale": 50.0,
        ##         "POD": 0.7, # pitch/diameter
        ##     },
        ##     "disk2": {
        ##         "type": "actuatorDisk",
        ##         "source": "cylinderAnnulusToCell",
        ##         "p1": [-0.4, 0.1, 0.05],
        ##         "p2": [-0.1, 0.1, 0.05],
        ##         "innerRadius": 0.01,
        ##         "outerRadius": 0.5,
        ##         "rotDir": "right",
        ##         "scale": 25.0,  # scale the source such the integral equals desired thrust
        ##         "POD": 1.0,
        ##     },
        ##    "line1":
        ##    {
        ##        "type": "actuatorPoint",
        ##        "smoothFunction": "hyperbolic", # or gaussian
        ##        "center": [-0.55, 0.0, 0.05],  # center and size define a rectangular
        ##        "size": [0.2, 0.2, 0.1],
        ##        "amplitude": [0.0, 0.2, 0.0],
        ##        "thrustDirIdx": 0,
        ##        "periodicity": 0.1,
        ##        "eps": 10.0,
        ##        "scale": 10.0  # scale the source such the integral equals desired thrust
        ##    },
        ##    "gradP"
        ##    {
        ##        "type": "uniformPressureGradient",
        ##        "value": 1e-3,
        ##        "direction": [1.0, 0.0, 0.0],
        ##    },
        ## },
        self.fvSource = {}

        ## Whether to ONLY prepare the primal solution. If true, we will only set the initial and boudnary fields,
        ## deform the mesh based on the setup in runScript.py, we will also save the mesh and updated BC and IC
        ## to the disk without calling the primal. Later, one can run the native OpenFOAM solver based on the
        ## prepared case
        self.prepareCaseOnly = False

        ## The adjoint equation solution method. Options are: Krylov or fixedPoint
        self.adjEqnSolMethod = "Krylov"

        ## whether the dynamic mesh is activated. The default is False, but if we need to use
        ## DAPimpleDyMFoam, we need to set this flaf to True
        self.dynamicMesh = {
            "active": False,
            "mode": "rotation",
            "center": [0.25, 0.0, 0.0],
            "axis": "z",
            "omega": 0.1,
            "s": 2.0,
            "t0": 0.35,
        }

        ## The variable upper and lower bounds for primal solution. The key is variable+"Max/Min".
        ## Setting the bounds increases the robustness of primal solution for compressible solvers.
        ## Also, we set lower bounds for turbulence variables to ensure they are physical
        ## Example
        ##     primalValBounds = {"UMax": 1000, "UMin": -1000, "pMax": 1000000}
        self.primalVarBounds = {
            "UMax": 1000.0,
            "UMin": -1000.0,
            "pMax": 500000.0,
            "pMin": 20000.0,
            "p_rghMax": 500000.0,
            "p_rghMin": 20000.0,
            "eMax": 55000.0,  # e = Cp*(T-Tref) - T*R in OF2506
            "eMin": -220000.0,
            "TMax": 1000.0,
            "TMin": 100.0,
            "hMax": 200000.0,  # h = Cp*(T-Tref) in OF2506
            "hMin": -200000.0,
            "DMax": 1e16,
            "DMin": -1e16,
            "rhoMax": 5.0,
            "rhoMin": 0.2,
            "nuTildaMax": 1e16,
            "nuTildaMin": 1e-16,
            "kMax": 1e16,
            "kMin": 1e-16,
            "omegaMax": 1e16,
            "omegaMin": 1e-16,
            "epsilonMax": 1e16,
            "epsilonMin": 1e-16,
            "ReThetatMax": 1e16,
            "ReThetatMin": 1e-16,
            "gammaIntMax": 1e16,
            "gammaIntMin": 1e-16,
        }

        ## The discipline name. The default is "aero". If we need to couple two solvers using
        ## DAFoam, e.g., aero+thermal, we need to set it to something like "thermal"
        self.discipline = "aero"

        ## The step size for finite-difference computation of partial derivatives. The default values
        ## will work for most of the case.
        self.adjPartDerivFDStep = {
            "State": 1.0e-6,
        }

        ## Which options to use to improve the adjoint equation convergence of transonic conditions
        ## This is used only for transonic solvers such as DARhoSimpleCFoam
        self.transonicPCOption = -1

        ## Options for unsteady adjoint. mode can be hybrid or timeAccurate
        ## Here nTimeInstances is the number of time instances and periodicity is the
        ## periodicity of flow oscillation (hybrid adjoint only)
        self.unsteadyAdjoint = {
            "mode": "None",
            "PCMatPrecomputeInterval": 100,
            "PCMatUpdateInterval": 1,
            "reduceIO": True,
            "additionalOutput": ["None"],
            "additionalOldTime": ["None"],
            "readZeroFields": True,
        }

        ## The interval of recomputing the pre-conditioner matrix dRdWTPC for solveAdjoint
        ## By default, dRdWTPC will be re-computed each time the solveAdjoint function is called
        ## However, one can increase the lag to skip it and reuse the dRdWTPC computed previously.
        ## This obviously increses the speed because the dRdWTPC computation takes about 30% of
        ## the adjoint total runtime. However, setting a too large lag value will decreases the speed
        ## of solving the adjoint equations. One needs to balance these factors
        self.adjPCLag = 10000

        ## Whether to use AD: Mode options: forward, reverse, or fd. If forward mode AD is used
        ## seedIndex selects the input direction. DARhoJSTFoam solves the linearized
        ## residual at each converged state. Other solvers propagate the seed through the primal iterations.
        ## dvName is the name of design variable to set the seed for the forward AD
        ## setting seedIndex to -1 for dFdField will assign seeds for all design variables.
        ## If reverse mode is used, the adjoint will be computed by a Jacobian free approach
        ## refer to: Kenway et al. Effective adjoint approach for computational fluid dynamics,
        ## Progress in Aerospace Science, 2019.
        self.useAD = {"mode": "reverse", "dvName": "None", "seedIndex": -9999}

        ## Number of reverse AD passes for mesh-coordinate (Xv) inputs. -1 disables
        ## batching, and 1 also uses a single pass. With the default of 4 passes,
        ## each rank activates about a quarter of its mesh points per pass. Reusing
        ## tape storage across passes can reduce peak memory at the cost of repeated
        ## evaluations at the same linearization point.
        self.nXvADBatches = 4

        ## whether to use the constrainHbyA in the pEqn. The DASolvers are similar to OpenFOAM's native
        ## solvers except that we directly compute the HbyA term without any constraints. In other words,
        ## we comment out the constrainHbyA line in the pEqn. However, some cases may diverge without
        ## the constrainHbyA, e.g., the MRF cases with the SST model. Here we have an option to add the
        ## constrainHbyA back to the primal and adjoint solvers.
        self.useConstrainHbyA = True

        ## Include molecular and modeled turbulent stress work in the total
        ## energy balance of DARhoSimpleCFoam. Use linear interpolation and
        ## matching normal-gradient and Laplacian corrections on a fixed mesh.
        ## The default retains the original energy equation.
        self.useStressWork = False

        ## Freeze the initial wall distance during mesh perturbations for parallel adjoints.
        ## At startup, map meshWave, Poisson and exactDistance to meshWaveFrozen, PoissonFrozen and exactDistanceFrozen.
        ## Set False to use the method specified in fvSchemes without substitution.
        self.wallDistanceFrozen = True

        ## whether to use the ddtCorr term for unsteady solvers. We notice that adding this term
        ## will degrade the adjoint accuracy, so it is set to false by default.
        self.useDdtCorr = False

        ## whether to save surface forces. This is primarly use to plot the spanwise lift plot for wings
        self.writeSurfForces = {"active": False, "patchNames": ["None"]}

        ## parameters for regression models
        ## we support defining multiple regression models. Each regression model can have only one output
        ## but it can have multiple input features. Refer to src/adjoint/DARegression/DARegression.C for
        ## a full list of supported input features. There are two supported regression model types:
        ## neural network and radial basis function. We can shift and scale the inputs and outputs
        ## we can also prescribe a default output value. The default output will be used in resetting
        ## when they are nan, inf, or out of the prescribe upper and lower bounds
        self.regressionModel = {
            "active": False,
            # "model1": {
            #    "modelType": "neuralNetwork",
            #    "inputNames": ["PoD", "VoS", "PSoSS", "chiSA"],
            #    "outputName": "betaFINuTilda",
            #    "hiddenLayerNeurons": [20, 20],
            #    "inputShift": [0.0],
            #    "inputScale": [1.0],
            #    "outputShift": 1.0,
            #    "outputScale": 1.0,
            #    "outputUpperBound": 1e1,
            #    "outputLowerBound": -1e1,
            #    "activationFunction": "sigmoid",  # other options are relu and tanh
            #    "printInputInfo": True,
            #    "defaultOutputValue": 1.0,
            # },
            # "model2": {
            #    "modelType": "radialBasisFunction",
            #    "inputNames": ["KoU2", "ReWall", "CoP", "TauoK"],
            #    "outputName": "betaFIOmega",
            #    "nRBFs": 50,
            #    "inputShift": [0.0],
            #    "inputScale": [1.0],
            #    "outputShift": 1.0,
            #    "outputScale": 1.0,
            #    "outputUpperBound": 1e1,
            #    "outputLowerBound": -1e1,
            #    "printInputInfo": True,
            #    "defaultOutputValue": 1.0,
            # },
        }

        ## whether to use step-averaged state variables. This can be useful when the primal solution
        ## exhibits LCO. To make this work, users need to setup function-fieldAverage in system/controlDict
        ## for all state variables
        self.useMeanStates = False

        # *********************************************************************************************
        # ************************************ Advance Options ****************************************
        # *********************************************************************************************

        ## The current objective function name. This variable will be reset in DAFoamFunctions
        ## Then, we know which objective function is used in solve_linear in DAFoamSolver
        self.solveLinearFunctionName = "None"

        ## Whether to print all DAOption defined in the C++ layer to screen before optimization.
        self.printDAOptions = True

        ## Whether running the optimization in the debug mode, which prints extra information.
        self.debug = False

        ## Whether to write Jacobian matrices to file for debugging
        ## Example:
        ##    writeJacobians = ["dRdWT", "dFdW"]
        ## This will write the dRdWT and dFdW matrices to the disk
        self.writeJacobians = ["None"]

        ## The print interval of primal and adjoint solution, e.g., how frequent to print the primal
        ## solution steps, how frequent to print the dRdWT partial derivative computation.
        self.printInterval = 100

        ## The print interval of unsteady primal solvers, e.g., for DAPisoFoam
        self.printIntervalUnsteady = 1

        ## The number of significant digits for the primal screen prints, e.g., residuals and
        ## function values. The field files still use writePrecision in system/controlDict
        self.printPrecision = 8

        ## Users can adjust primalMinResTolDiff to tweak how much difference between primalMinResTol
        ## and the actual primal convergence is consider to be fail=True for the primal solution.
        self.primalMinResTolDiff = 1.0e2

        ## Whether to use graph coloring to accelerate partial derivative computation. Unless you are
        ## debugging the accuracy of partial computation, always set it to True
        self.adjUseColoring = True

        # DARhoJSTFoam runs the NewtonKrylov modes ANKD, ANK, ANKE, and NK in order (see below).
        #
        # Flow and JST settings
        #   unsteady: Time-accurate primal with dual time stepping and the second order backward time derivative
        #     (backward Euler for the first step). Each time step runs the NewtonKrylov modes until finalRelTol,
        #     relative to the initial residual of that step (e.g., finalRelTol 1e-4). Keep ddtSchemes steadyState.
        #     The time controls below are used instead of system/controlDict. Use DAFoamBuilderUnsteady for MPhys totals.
        #     active: Set True to run unsteady.
        #     deltaT, endTime: The physical time step and end time in seconds (required when active).
        #     writeInterval: Write the fields every writeInterval time steps (and at the last step).
        #     Moving mesh: set the motion in constant/dynamicMeshDict. Derivatives support rigid motion of the whole
        #       mesh (motionSolver solidBody), e.g., pitch, plunge, or multiMotion to mix them.
        #     checkpointInterval: Save an in-memory checkpoint every K physical steps for AD.
        #       The default (1) stores every state and skips replay. Larger K saves fewer checkpoints
        #       and caches one longer interval. For 20 steps and K = 6, the adjoint starts with
        #       steps 20 and 19, replaying 19 from checkpoint 18. Disk output follows writeInterval.
        #   lowMach: Enable for low-Mach flows (e.g., Ma < 0.3) when standard JST dissipation is too strong.
        #   MachRef: Required with lowMach=True. Set it to the inlet or freestream Mach number.
        #   shockSensor: Use "pressure" for pressure jumps or "entropy" for variations in p/rho^gamma.
        #     To match ADflow's viscous JST settings, use "entropy" with jst_k2=0.25, jst_k4=0.0156, and jst_omega=1.
        #     For supersonic flows, use "pressure" with jst_k2=0.5.
        #   wallDissipation: Momentum jump at the no-slip walls in the 4th order dissipation. It mostly changes the
        #     friction drag, and does not change the velocity boundary condition. Slip walls always use "zeroGradient".
        #     "zeroGradient": Same momentum behind the wall as in the wall cell (no jump). Overpredicts the friction drag
        #       for a first-cell y+ of about 1 to 5.
        #     "mirror": Mirrored state behind the walls, as ADflow's halo cells. Use it for y+ below 3 only. It
        #       underpredicts the friction drag with wall functions (y+ above 20).
        #     "extrapolate" (default): Continue the near-wall momentum slope through the walls. Use it for y+ below 1 or above 30.
        #   jst_coeffs:
        #     jst_k2: Increase to damp oscillations near shocks.
        #     jst_k4: Increase to damp high-frequency oscillations in smooth regions.
        #     jst_sigma: Increase for more damping in the approximate linear solves if GMRES struggles.
        #     jst_maxWeightSkew: Bound of |w - 0.5| of the central flux weights w (times MachRef if lowMach).
        #       Larger skews make the central flux anti-dissipative on poor meshes (thin warped prism layers,
        #       layer terminations) and can stall the solver. The default 1/6 keeps the linear weights of
        #       regular faces, 2:1 octree transitions, and growth ratios up to 2.
        #     jst_normalizeLaplacian: Scale the undivided Laplacian of the 4th order dissipation by 6/nFaces of
        #       the cell (no change on hexahedra), so the many-faced polyhedra of snappyHexMesh layer terminations
        #       do not get nFaces times too much 4th order dissipation.
        #     jst_omega: Between 0 and 1. Lower it to reduce overshoots and oscillations at strong shocks (0 is the
        #       TVD switch of Swanson and Turkel 1992, which spreads shocks the most). 1 is the standard JST switch.
        #
        # NewtonKrylov: the solver runs four modes in order: ANKD (ANK with the turbulence decoupled), ANK, ANKE (ANK
        # exact: exact Jacobian-vector products, as in NK), and NK. A mode ends at its maxIters or once the residual relative to the first
        # cold-start residual is <= its exitTol, whichever comes first. maxIters 0 skips a mode. The last mode that runs
        # ignores its exitTol and runs to finalRelTol. By default, ANK runs to 1e-4, then NK to finalRelTol.
        # Steady runs do not use the time controls in system/controlDict.
        #
        # Mode controls
        #   ANKD_maxIters, ANKD_exitTol: Set ANKD_maxIters > 0 if ANK stalls at the start (e.g., the turbulence
        #     variables limit the step). Each ANKD iteration updates the flow variables, then the turbulence variables
        #     with the turbulence model's own solve (needs solvers and relaxationFactors entries for the turbulence
        #     variables in system/fvSolution). Skipped for laminar and unsteady cases. Set ANKD_exitTol to 0 to run
        #     exactly ANKD_maxIters iterations.
        #   ANK_maxIters, ANK_exitTol: Raise maxIters if the residual is still falling when the limit is reached.
        #   ANKE_maxIters, ANKE_exitTol: Set ANKE_maxIters > 0 to use the exact Jacobian-vector products if late ANK
        #     progress stalls.
        #   NK_maxIters: Newton iterations to refine the solution. NK always follows the previous mode, no matter whether
        #     that mode ended at its exitTol or maxIters. Set to 0 for ANK only, e.g., for loose tolerances or unsteady
        #     cases.
        #   NK_maxItersToHalveRes: NK must halve its residual within this number of iterations, otherwise it is stalled: the
        #     solver stops, prints a warning, and still reports the functions. The residual may rise in between. Lower it
        #     to waste less time on a stalled run, raise it to be more patient, or set it to 0 to turn off the check.
        #   finalRelTol, finalAbsTol: The final CFD convergence tolerances. The solver stops at either one in any mode.
        #
        # Settings shared by all modes (same names as adjEqnOption)
        #   gmresRelTol: Lower for a more accurate linear update at higher cost per nonlinear step.
        #   gmresMaxIters: Raise if GMRES hits its limit while the linear residual is still decreasing.
        #   gmresRestart (optional): Defaults to gmresMaxIters. Lower to save memory at the cost of more restarts.
        #   asmOverlap: Increase overlap if GMRES slows with more MPI ranks. Larger overlaps cost memory.
        #   globalPCIters: Increase for more Schwarz sweeps per GMRES iteration at higher parallel cost.
        #   localPCIters: Increase for a more accurate subdomain solve at higher local cost.
        #   pcFillLevel: Increase ILU fill if GMRES stalls and more memory is available.
        #   jacMatReOrdering (optional, default "natural"): Keep mesh ordering on boundary-layer grids. Try "rcm" or "nd" if ILU is weak.
        #   nuTildaRef, kRef, omegaRef (optional): Override with a representative magnitude in the variable's units
        #     if it is poorly scaled. Defaults are 1000 * mean(mu/rho), 0.01 * (mean(|rhoU|)/mean(rho))**2,
        #     and max(omega), respectively.
        #
        # Advanced ANK controls (ANKD, ANK, ANKE)
        #   ANK_CFL0 (optional, default 5.0): Starting CFL for a cold flow. ANK-only warm solves reuse the last converged CFL.
        #   ANK_CFLMin0 (optional, default 1.0): Lower the initial CFL floor if steps are still rejected at minimum CFL.
        #   ANK_CFLMax (optional, default 1e5): Lower the maximum CFL if instability appears late in the ramp.
        #   ANK_CFLFactor (optional, default 10.0): Reduce toward 1 for slower CFL growth after a residual decrease.
        #   ANK_CFLExponent (optional, default 0.5): Lower if the minimum CFL rises too quickly as the residual falls.
        #   ANK_CFLCutback (optional, default 0.5): Lower for a larger CFL reduction after a small or rejected step.
        #   ANK_stepMin (optional, default 0.01): Raise to reject smaller step fractions and cut CFL sooner above its floor.
        #   ANK_constCFLStep (optional, default 0.4): Raise to require a larger accepted step before ramping CFL.
        #   ANK_physicalLSTol (optional, default 0.2): Lower to limit fractional changes in density and total energy per step.
        #   ANK_physicalLSTolTurb (optional, default 0.99): Lower to limit fractional decreases in turbulence variables per step.
        #   ANK_unsteadyLSTol (optional, default 1.0): Lower below 1 to require more residual decrease in the pseudo-time line search.
        #   ANK_PCUpdateTol (optional, default 0.5): Raise toward 1 to rebuild after a smaller residual drop since the last rebuild.
        #   ANK_PCLag (optional, default 10): Max iterations between preconditioner rebuilds. Lower if GMRES slows between rebuilds.
        #   ANK_linResMax (optional, default 0.1): Lower to trigger CFL cutback and a rebuild for smaller linear residual ratios.
        #   ANK_MachInf (optional, low-Mach ANK): Defaults to MachRef. Override for a separate time-step reference.
        #   ANK_charTimeStepPhi (optional, default 0.1): Raise to increase the local Mach-number floor (sqrt(phi) * ANK_MachInf) near stagnation.
        #
        # Advanced NK controls
        #   NK_CFLMax (optional, default 1e8): Lower to cap CFL growth if large NK steps are repeatedly rejected.
        #   NK_PCLag (optional, default 1): Raise to reuse the preconditioner for more steps if rebuilds dominate runtime.
        self.rhoJST = {
            "unsteady": {
                "active": False,
                "deltaT": -1.0,
                "endTime": -1.0,
                "writeInterval": 100,
                "checkpointInterval": 1,
            },
            "lowMach": False,
            "MachRef": -1.0,
            "shockSensor": "pressure",
            "wallDissipation": "mirror",
            # Dimensional [min, max] bounds shared by all NewtonKrylov modes.
            # rho: kg/m^3. U: m/s, applied to each signed velocity component.
            # T: K. Both temperature limits apply to the conservative update.
            "stateBounds": {
                "rho": [0.2, 5.0],
                "U": [-500.0, 500.0],
                "T": [100.0, 1000.0],
            },
            "jst_coeffs": {
                "jst_k2": 0.5,
                "jst_k4": 0.02,
                "jst_sigma": 6.0,
                "jst_maxWeightSkew": 1.0 / 6.0,
                "jst_normalizeLaplacian": True,
                "jst_omega": 1.0,
            },
            "NewtonKrylov": {
                "ANKD_maxIters": 100,
                "ANKD_exitTol": 1e-2,
                "ANK_maxIters": 200,
                "ANK_exitTol": 1e-4,
                "ANKE_maxIters": 0,
                "ANKE_exitTol": 0.0,
                "NK_maxIters": 100,
                "NK_maxItersToHalveRes": 50,
                "finalRelTol": 1e-8,
                "finalAbsTol": 1e-16,
                "gmresRelTol": 0.05,
                "gmresMaxIters": 50,
                "asmOverlap": 1,
                "globalPCIters": 1,
                "localPCIters": 1,
                "pcFillLevel": 2,
            },
        }

        ## The Petsc options for solving the adjoint linear equation. These options should work for
        ## most of the case. If the adjoint does not converge, try to increase pcFillLevel to 2, or
        ## try "jacMatReOrdering": "nd"
        self.adjEqnOption = {
            "globalPCIters": 0,
            "asmOverlap": 1,
            "localPCIters": 1,
            "jacMatReOrdering": "rcm",
            "pcFillLevel": 1,
            "gmresMaxIters": 1000,
            "gmresRestart": 1000,
            "gmresRelTol": 1.0e-6,
            "gmresAbsTol": 1.0e-14,
            "gmresTolDiff": 1.0e2,
            "useNonZeroInitGuess": False,
            "useMGSO": False,
            "printInfo": 1,
            "fpMaxIters": 1000,
            "fpRelTol": 1e-6,
            "fpMinResTolDiff": 1.0e2,
            "fpPCUpwind": False,
            "dynAdjustTol": False,
            "KSPCalcEigen": 0,
            "KSPCalcSingularVal": 0,
            "readPCMat": 0,
        }

        ## Normalization for residuals. We should normalize all residuals!
        self.normalizeResiduals = [
            "URes",
            "pRes",
            "p_rghRes",
            "nuTildaRes",
            "phiRes",
            "TRes",
            "DRes",
            "kRes",
            "omegaRes",
            "epsilonRes",
            "alpha.waterRes",
        ]

        ## The maximal connectivity level for the dRdWTPC matrix. Reducing the connectivity level
        ## reduce the memory usage, however, it may slow down the adjoint equation convergence.
        ## The default value should have the best convergence speed but not optimal memory usage.
        self.maxResConLv4JacPCMat = {
            "pRes": 2,
            "phiRes": 1,
            "URes": 2,
            "TRes": 2,
            "nuTildaRes": 2,
            "kRes": 2,
            "epsilonRes": 2,
            "omegaRes": 2,
            "p_rghRes": 2,
            "DRes": 2,
            "gammaIntRes": 2,
            "ReThetatRes": 2,
            "alpha.waterRes": 2,
        }

        ## The min bound for Jacobians, any value that is smaller than the bound will be set to 0
        ## Setting a large lower bound for preconditioner (PC) can help to reduce memory.
        self.jacLowerBounds = {
            "dRdW": 1.0e-30,
            "dRdWPC": 1.0e-30,
        }

        ## The maximal iterations of tractionDisplacement boundary conditions
        self.maxTractionBCIters = 100

        ## decomposeParDict option. This file will be automatically written such that users
        ## can run optimization with any number of CPU cores without the need to manually
        ## change decomposeParDict
        self.decomposeParDict = {
            "method": "scotch",
            "simpleCoeffs": {"n": [2, 2, 1], "delta": 0.001},
            "kahipCoeffs": {"config": "fast", "imbalance": 0.01},
            "preservePatches": ["None"],
            "singleProcessorFaceSets": ["None"],
            "args": ["None"],
        }

        ## The ordering of state variable. Options are: state or cell. Most of the case, the state
        ## odering is the best choice.
        self.adjStateOrdering = "state"

        ## The threshold for check mesh call
        self.checkMeshThreshold = {
            "maxAspectRatio": 1000.0,
            "maxNonOrth": 70.0,
            "maxSkewness": 4.0,
            "maxIncorrectlyOrientedFaces": 0,
        }

        ## Whether to write deformed FFDs to the disk during optimization, i.e., DVGeo.writeTecplot
        self.writeDeformedFFDs = False

        ## Whether to write deformed constraints to disk during optimization, i.e., DVCon.writeTecplot
        self.writeDeformedConstraints = False

        ## Whether to write adjoint variables in OpenFOAM field format for post-processing
        self.writeAdjointFields = False

        ## The max number of correctBoundaryConditions calls in the updateOFField function.
        self.maxCorrectBCCalls = 2

        ## Whether to write the primal solutions for minor iterations (i.e., line search).
        ## The default is False. If set it to True, it will write flow fields (and the deformed geometry)
        ## for each primal solution. This will significantly increases the IO runtime, so it should never
        ## be True for production runs. However, it is useful for debugging purpose (e.g., to find out
        ## the poor quality mesh during line search)
        self.writeMinorIterations = False

        ## Write the flow solution in VTK format after each successful MPhys primal solve.
        ## Full example:
        ## "writeVTK": {
        ##     "active": True,
        ##     "fields": ["U", "p"],
        ##     "patches": ["wing", "body"],
        ##     "internal": False,
        ##     "slices": {"x": [0.1, 0.5], "z": [0.0]},
        ## }
        ## Options:
        ## active: whether to write VTK. Default is False, i.e., nothing is written.
        ## fields: names of the fields to write. If omitted, all available fields are written.
        ## patches: names of the boundary patches to write. If omitted, all physical patches are written.
        ##          Patch outputs are written to VTK/<scenario_name>, which is overwritten by each new
        ##          primal solve of that scenario.
        ## internal: whether to also write the internal (volume) field to VTK/<scenario_name>.
        ##           Default is False because the volume output can be large.
        ## slices: cutting planes to write, given as {normal: [locations]}, where normal is "x", "y",
        ##         or "z". The above example writes three planes: x=0.1, x=0.5, and z=0.0. Each plane is
        ##         written as one .vtp file to postProcessing/<scenario_name>/<time>. If omitted,
        ##         no slices are written.
        self.writeVTK = {"active": False}

        ## number of minimal primal iterations. The primal has to run this many iterations, even the primal residual
        ## has reduced below the tolerance. The default is 1: the primal has to run for at least one iteration
        self.primalMinIters = 1

        ## tensorflow related functions
        self.tensorflow = {
            "active": False,
            # "model1": {
            #    "predictBatchSize": 1000
            # }
        }

        ## Whether to use OpenFOAMs snGrad() function or to manually compute distance for wall interfaces
        self.wallDistanceMethod = "default"

        ## the component output for the unsteady solvers. This will be used in mphys_dafoam's
        ## DAFoamBuilderUnsteady to determine the component's output
        ##
        ## Example
        ##     "unsteadyCompOutput": {"output1": ["function1", "function2"], "output2": ["function3"]}
        ##
        ## here we have two outputs and they can be used as objective or constraints.
        ## the first output is the summation of function1 and function2, here function1 and function2
        ## should be the function name defined in the function dict in DAOption
        self.unsteadyCompOutput = {}


class PYDAFOAM(object):
    """
    Main class for pyDAFoam

    Parameters
    ----------

    comm : mpi4py communicator
        An optional argument to pass in an external communicator.

    options : dictionary
        The list of options to use with pyDAFoam.

    """

    def __init__(self, comm=None, options=None):
        """
        Initialize class members
        """

        assert not os.getenv("WM_PROJECT") is None, "$WM_PROJECT not found. Please source OpenFOAM-v1812/etc/bashrc"

        self.version = __version__

        Info(" ")
        Info("-------------------------------------------------------------------------------")
        Info("|                               DAFoam v%s                                 |" % self.version)
        Info("-------------------------------------------------------------------------------")
        Info(" ")

        # name
        self.name = "PYDAFOAM"

        # register solver names and set their types
        self._solverRegistry()

        # initialize options for adjoints
        self._initializeOptions(options)

        # initialize comm for parallel communication
        self._initializeComm(comm)

        # Initialize families
        self.families = OrderedDict()

        # Default it to fault, after calling setSurfaceCoordinates, set it to true
        self._updateGeomInfo = False

        # Use double data type: 'd'
        self.dtype = "d"

        # run decomposePar for parallel runs
        self.runDecomposePar()

        # initialize the pySolvers
        self.solverInitialized = 0
        self._initSolver()

        # set the primal initial and boundary condition after initializing the solver
        self.setPrimalInitialConditions()
        self.setPrimalBoundaryConditions()

        # initialize the number of primal and adjoint calls
        self.nSolvePrimals = 1
        self.nSolveAdjoints = 1

        # flags for primal and adjoint failure
        self.primalFail = 0
        self.adjointFail = 0

        # initialize mesh information and read grids
        # NOTE: faces is only needed to build the reduced patch connectivity below, so we keep it
        # local and let it be freed after __init__ to save memory
        faces = self._readMeshInfo()

        # check if the combination of options is valid.
        self._checkOptions()

        # get the reduced point connectivities for the base patches in the mesh
        self._computeBasicFamilyInfo(faces)

        # Add a couple of special families.
        self.allSurfacesGroup = "allSurfaces"
        self.addFamilyGroup(self.allSurfacesGroup, self.basicFamilies)

        self.allWallsGroup = "allWalls"
        self.addFamilyGroup(self.allWallsGroup, self.wallList)

        # Set the design surfaces group
        self.designSurfacesGroup = "designSurfaces"
        if "ALL_OPENFOAM_WALL_PATCHES" in self.getOption("designSurfaces"):
            self.addFamilyGroup(self.designSurfacesGroup, self.wallList)
        else:
            self.addFamilyGroup(self.designSurfacesGroup, self.getOption("designSurfaces"))

        # By Default we don't have an external mesh object or a
        # geometric manipulation object
        self.mesh = None

        # preconditioner matrix
        self.dRdWTPC = None

        # a KSP object which may be used outside of the pyDAFoam class
        self.ksp = None

        # a flag used in deformDynamicMesh for runMode=runOnce
        self.dynamicMeshDeformed = 0

        if self.getOption("tensorflow")["active"]:
            TensorFlowHelper.options = self.getOption("tensorflow")
            TensorFlowHelper.initialize()
            # pass this helper function to the C++ layer
            self.solver.initTensorFlowFuncs(
                TensorFlowHelper.predict, TensorFlowHelper.calcJacVecProd, TensorFlowHelper.setModelName
            )
            self.solverAD.initTensorFlowFuncs(
                TensorFlowHelper.predict, TensorFlowHelper.calcJacVecProd, TensorFlowHelper.setModelName
            )

        if self.getOption("printDAOptions"):
            self.solver.printAllOptions()

        Info("pyDAFoam initialization done!")

        return

    def _solverRegistry(self):
        """
        Register solver names and set their types. For a new solver, first identify its
        type and add their names to the following dict
        """

        self.solverRegistry = {
            "Incompressible": ["DASimpleFoam", "DAPimpleFoam", "DAPimpleDyMFoam", "DAInterFoam", "DATopoChtFoam"],
            "Compressible": [
                "DARhoSimpleFoam",
                "DARhoSimpleCFoam",
                "DATurboFoam",
                "DARhoPimpleFoam",
                "DAHisaFoam",
                "DARhoJSTFoam",
            ],
            "Solid": ["DASolidDisplacementFoam", "DAHeatTransferFoam", "DAScalarTransportFoam"],
        }

    def __call__(self):
        """
        Solve the primal
        """

        Info("Running Primal Solver %03d" % self.nSolvePrimals)

        self.deletePrevPrimalSolTime()

        # self.primalFail: if the primal solution fails, assigns 1, otherwise 0
        self.primalFail = 0
        if self.getOption("useAD")["mode"] == "forward":
            if self.getOption("solverName") == "DARhoJSTFoam":
                # Newton-Krylov runs in double precision. Differentiate the converged residual
                # with the seeded ADF solver, using the same primal state as the adjoint.
                self.primalFail = self.solver.solvePrimal()
                unsteady = self.getOption("rhoJST")["unsteady"]
                steps = 1
                if unsteady["active"]:
                    steps = round(unsteady["endTime"] / unsteady["deltaT"])
                    levels = np.empty(3 * self.getNLocalAdjointStates())
                for step in range(1, steps + 1):
                    if self.primalFail:
                        break
                    if unsteady["active"]:
                        self.loadJSTStep(step, levels)
                    else:
                        self.solverAD.updateOFFields(self.getStates())
                    pc = PETSc.Mat().create(self.comm)
                    try:
                        self.solver.calcdRdWT(1, pc)
                        self.primalFail = self.solverAD.solveForward(pc)
                    finally:
                        pc.destroy()
            else:
                self.primalFail = self.solverAD.solvePrimal()
        else:
            self.primalFail = self.solver.solvePrimal()

        if self.getOption("writeMinorIterations"):
            self.renameSolution(self.nSolvePrimals)

        self.nSolvePrimals += 1

        return

    def loadJSTStep(self, step, levels):
        """Replay a physical JST step into the supplied three-state buffer and load the AD solver."""
        order = self.solver.getJSTStep(step, levels)
        if not order:
            raise Error(f"JST replay failed at step {step}")
        self.solverAD.setJSTStep(step, order, levels)

    def computeEigenvalues(self, nModes=None, shift=0.0, tol=1e-4, linearTol=1e-7, oscillatory=False, maxIters=20):
        """
        Global linear stability analysis of a steady DARhoJSTFoam flow: compute the
        eigenvalues and eigenvectors of the flow Jacobian at the converged steady solution.

        What is computed: the eigenvalue problem
            L * v = lambda * v,   L = -M^-1 * J,   J = dR/dW
        where R is the flow residual (the same residual as the primal and adjoint, including
        the turbulence equations), W is the flow state (rho, rhoU, rhoE, and the turbulence
        variables in all cells), J = dR/dW is the Jacobian of the residual with respect to the
        state at the steady solution W0, and M is the mass matrix of the time derivative
        (the cell volumes, which converts the residual into dW/dt). This comes from
        linearizing the unsteady equations M*dW/dt + R(W) = 0 about W0, i.e.,
        dW'/dt = L*W' for a small perturbation W' = W - W0. The Jacobian is applied
        matrix-free (finite differences of R), so it is never assembled.

        A small perturbation W' of the base flow then evolves as

            W'(x, t) = Re[ v(x) * exp(lambda * t) ],  lambda = sigma + i*omega

        where lambda is an eigenvalue and v is its eigenvector (mode shape):
            sigma = Re(lambda): growth rate in 1/s. sigma > 0 means the base flow is unstable
                    (the perturbation grows), sigma < 0 means it decays.
            omega = Im(lambda): angular frequency in rad/s. The frequency in Hz is omega/(2*pi),
                    and the Strouhal number is omega*D/(2*pi*U) for a length D and velocity U.
        The values are dimensional (1/s). Multiply by D/U to get convective time units.

        Only a few eigenvalues near a target (the shift) are computed, using the
        shift-invert Krylov-Schur method in SLEPc. Each shift-invert step is one GMRES solve
        with the NK Jacobian, so the linear solver uses the rhoJST-NewtonKrylov options (gmresMaxIters,
        gmresRestart, asmOverlap, pcFillLevel).

        Requirements:
            - solverName = DARhoJSTFoam with rhoJST-unsteady-active = False
            - call the primal solver (DASolver()) first; it must converge (primalFail = 0)
            - useAD-mode must not be "forward"
            - slepc4py must be installed
            - call this function on all MPI ranks

        Parameters
        ----------
        nModes : int or None
            Number of eigenvalues to compute, must be >= 1. If None, rank 0 asks for it
            from the keyboard (only for interactive runs; batch jobs must give nModes).
            For an oscillating mode, a complex-conjugate pair (omega and -omega) counts as
            two eigenvalues, so use nModes=2 to get one pair.

        shift : float
            A real number in 1/s that sets which eigenvalues are computed. How it is used
            depends on the oscillatory flag:
            - oscillatory=False: the eigenvalues closest to the shift are computed. Use
              shift=0 (default) to get the modes with the smallest |lambda|, i.e., the
              slowest decaying or growing non-oscillating modes.
            - oscillatory=True: set the shift to the expected angular frequency of the
              unsteady flow (rad/s), e.g., 2*pi*St*U/D for vortex shedding. Modes whose
              omega is close to this value and whose sigma is close to zero are favored.

        tol : float
            Accuracy of the eigenvalues, between 0 and 1. After the computation, the
            residual ||L*v - lambda*v|| / (|lambda|*||v||) of each mode is checked
            (L is the linearized flow operator); a warning is printed if it exceeds tol.

        linearTol : float
            Relative tolerance of each GMRES solve in the shift-invert step, between 0
            and 1. Keep it well below tol, because GMRES errors are amplified when the
            eigenvalue is shifted back. Reduce it if the eigenvalue residual check fails.

        oscillatory : bool
            False: target eigenvalues nearest to the shift (largest |1/(lambda-shift)|).
            True: target oscillating modes (largest |Im(1/(lambda-shift))|). Use this for
            periodic instabilities such as vortex shedding, where non-oscillating modes
            with larger |1/(lambda-shift)| would otherwise be found first.

        maxIters : int
            Maximum number of Krylov-Schur iterations (restarts). Each iteration costs up
            to one GMRES solve per subspace vector (64 for the first one, about half that
            afterward). If not all nModes converge within maxIters, a warning is printed
            and only the converged modes are returned and written.

        Returns
        -------
        eigenvalues : numpy.ndarray of complex, length nModes (or the number converged within maxIters)
            Eigenvalues lambda in 1/s, in the order SLEPc converged them.

        Outputs
        -------
        eigenvalues.csv
            Written by rank 0 in the current working directory. Columns: mode index,
            Re(lambda) in 1/s, Im(lambda) in 1/s, and the relative residual.

        Eigenvector fields
            Written in the time folder of the converged primal solution, for each mode
            i = 1..nModes, as OpenFOAM fields for visualization (e.g., in ParaView):
                UMode<i>Real, pMode<i>Real, TMode<i>Real, rhoMode<i>Real, plus one field
                per turbulence variable (e.g., nuTildaMode<i>Real), and the same fields
                with the Imag suffix.
            The mode shape is v = Real + i*Imag. The amplitude is arbitrary (the eigenvector
            is normalized to unit norm in the solver's scaled variables), so only the
            relative distribution and the phase between Real and Imag are meaningful.
            For a non-oscillating mode (omega = 0), the Imag fields are zero.

        Examples
        --------
        Vortex shedding behind a cylinder (DevTests/Cylinder_Stability/runScript.py)::

            DASolver()
            eigenvalues = DASolver.computeEigenvalues(nModes=2, shift=50.0, oscillatory=True)
        """
        if self.getOption("solverName") != "DARhoJSTFoam" or self.getOption("rhoJST")["unsteady"]["active"]:
            raise ValueError("computeEigenvalues requires a steady DARhoJSTFoam case")
        if self.nSolvePrimals <= 1 or self.primalFail or self.getOption("useAD")["mode"] == "forward":
            raise ValueError("computeEigenvalues requires a successful primal on the original solver")
        if nModes is None:
            # Broadcast the input before parsing so an invalid entry fails collectively.
            entry = None
            if self.comm.rank == 0:
                try:
                    entry = input("Number of eigenvalues to compute: ")
                except EOFError:
                    pass
            entry = self.comm.bcast(entry, root=0)
            if entry is None:
                raise ValueError("Supply nModes when standard input is unavailable")
            nModes = int(entry)
        if not isinstance(nModes, (int, np.integer)) or nModes < 1:
            raise ValueError("nModes must be a positive integer")
        if not np.isrealobj(shift) or not np.isfinite(shift) or not 0 < linearTol < 1 or not 0 < tol < 1:
            raise ValueError("Specify a finite real shift and tolerances between 0 and 1")
        if not isinstance(maxIters, (int, np.integer)) or maxIters < 1:
            raise ValueError("maxIters must be a positive integer")
        from slepc4py import SLEPc

        solver = self.solver
        # wall-clock timing: number of shift-invert GMRES solves and their total time
        timing = {"start": MPI.Wtime(), "nSolves": 0, "solveTime": 0.0}

        class InverseJacobian:
            """
            PETSc python-matrix context for the shift-invert operator (L - shift*I)^-1.
            SLEPc only needs the matrix-vector product, so the matrix is never formed.
            """

            def mult(context, matrix, x, y):
                """
                y = (L - shift*I)^-1 * x, computed by one preconditioned GMRES solve
                with the NK Jacobian. Raise an error if GMRES does not converge.
                """
                t0 = MPI.Wtime()
                reason = solver.applyEigenOperator(x, y, 1)
                timing["nSolves"] += 1
                timing["solveTime"] += MPI.Wtime() - t0
                if reason < 0:
                    raise RuntimeError(f"Eigenvalue shift-invert GMRES failed (KSP reason {reason})")

        def report(eps, iteration, converged, eigenvalues, errors):
            """
            SLEPc monitor called at each Krylov-Schur restart. Print, on rank 0, the
            number of converged modes and the current estimate of the first eigenvalue
            (converted back from 1/(lambda-shift) to lambda).
            """
            if self.comm.rank == 0:
                estimate = shift + 1.0 / eigenvalues[0] if len(eigenvalues) and eigenvalues[0] != 0 else np.nan
                print(
                    f"Krylov-Schur iteration {iteration}: {converged}/{nModes} converged, "
                    f"first Ritz estimate {estimate:.7g} 1/s, GMRES solves {timing['nSolves']}, "
                    f"ExecTime {MPI.Wtime() - timing['start']:.1f} s",
                    flush=True,
                )

        Info(" ")
        Info("********* Computing the eigenvalues of the flow Jacobian (global stability) *********")
        Info(" ")
        nLocal = solver.setupEigenOperator(shift, linearTol)
        objects = []
        try:
            layout = (nLocal, PETSc.DECIDE)
            mat = PETSc.Mat().createPython([layout, layout], InverseJacobian(), comm=self.comm)
            objects.append(mat)
            mat.setUp()
            if nModes >= mat.getSize()[0]:
                raise ValueError("nModes must be smaller than the global state dimension")
            eps = SLEPc.EPS().create(self.comm)
            objects.append(eps)
            eps.setOperators(mat)
            eps.setProblemType(SLEPc.EPS.ProblemType.NHEP)
            eps.setType(SLEPc.EPS.Type.KRYLOVSCHUR)
            which = SLEPc.EPS.Which.LARGEST_IMAGINARY if oscillatory else SLEPc.EPS.Which.LARGEST_MAGNITUDE
            eps.setWhichEigenpairs(which)
            # The nonnormal wake spectrum needs room for nearby convective modes.
            eps.setDimensions(nModes, min(mat.getSize()[0], max(64, 2 * nModes + 1)))
            # A small error in the inverse Ritz value is amplified when undoing the shift.
            eps.setTolerances(min(tol, linearTol), maxIters)
            nState = mat.getSize()[0]
            Info(f"Number of modes (nModes):          {nModes}")
            Info(f"Shift (1/s):                       {shift:g}")
            if oscillatory:
                Info("Mode selection:                    oscillatory, largest |Im(1/(lambda-shift))|")
            else:
                Info("Mode selection:                    nearest the shift, largest |1/(lambda-shift)|")
            Info(f"Eigenvalue tolerance (tol):        {tol:g}")
            Info(f"GMRES tolerance (linearTol):       {linearTol:g}")
            Info(f"Krylov-Schur subspace size:        {eps.getDimensions()[1]}")
            Info(f"Max Krylov-Schur iterations:       {maxIters}")
            Info(f"Global state size:                 {nState}")
            Info(" ")
            eps.setMonitor(report)
            eps.solve()
            Info(
                f"Krylov-Schur done: {eps.getIterationNumber()} iterations, {timing['nSolves']} GMRES solves "
                f"({timing['solveTime']:.1f} s, {timing['solveTime'] / max(timing['nSolves'], 1):.2f} s per solve), "
                f"ExecTime {MPI.Wtime() - timing['start']:.1f} s"
            )
            nConverged = min(eps.getConverged(), nModes)
            if nConverged == 0:
                raise RuntimeError(f"No eigenvalue converged in {maxIters} Krylov-Schur iterations")
            if nConverged < nModes:
                Info(f"WARNING: only {nConverged} of {nModes} modes converged in {maxIters} Krylov-Schur iterations")

            # Check each back-transformed eigenpair against the physical operator,
            # including both halves of a complex eigenvector in a real PETSc build.
            vr, vi, rr, ri = [mat.createVecRight() for _ in range(4)]
            objects.extend([vr, vi, rr, ri])
            values = []
            rows = []
            for i in range(nConverged):
                mu = eps.getEigenpair(i, vr, vi)
                lam = shift + 1.0 / mu
                # One inverse iteration suppresses stiff components of the Ritz vector
                # before testing the residual of the original physical eigenproblem.
                mat.mult(vr, rr)
                mat.mult(vi, ri)
                scale = 1.0 / np.hypot(rr.norm(), ri.norm())
                rr.copy(vr)
                ri.copy(vi)
                vr.scale(scale)
                vi.scale(scale)
                solver.applyEigenOperator(vr, rr, 0)
                solver.applyEigenOperator(vi, ri, 0)
                rr.axpy(-lam.real, vr)
                rr.axpy(lam.imag, vi)
                ri.axpy(-lam.real, vi)
                ri.axpy(-lam.imag, vr)
                norm = np.hypot(vr.norm(), vi.norm())
                error = np.hypot(rr.norm(), ri.norm()) / max(abs(lam) * norm, np.finfo(float).tiny)
                # Report a poorly converged mode instead of aborting, so the other modes and
                # eigenvalues.csv (which records each residual) are still written.
                if not np.isfinite(error) or error > tol:
                    Info(
                        f"WARNING: mode {i + 1} at {lam:.9g}: physical relative residual {error:.3e} exceeds {tol:.3e}"
                    )
                solver.writeEigenMode(vr, f"Mode{i + 1}Real")
                solver.writeEigenMode(vi, f"Mode{i + 1}Imag")
                rows.append((i + 1, lam.real, lam.imag, error))
                values.append(lam)
                Info(f"Mode {i + 1}: lambda = {lam:.9g} 1/s, relative residual = {error:.3e}")
            if self.comm.rank == 0:
                np.savetxt(
                    "eigenvalues.csv",
                    rows,
                    fmt=["%d", "%.16e", "%.16e", "%.8e"],
                    delimiter=",",
                    header="mode,real_per_s,imag_per_s,relative_residual",
                    comments="",
                )
            Info(f"Eigenvalue computation total ExecTime {MPI.Wtime() - timing['start']:.1f} s")
            return np.asarray(values)
        finally:
            for obj in reversed(objects):
                obj.destroy()
            solver.finishEigenOperator()

    def _getDefOptions(self):
        """
        Setup default options

        Returns
        -------

        defOpts : dict
            All the DAFoam options.
        """

        # initialize the DAOPTION object
        daOption = DAOPTION()

        defOpts = {}

        # assign all the attribute of daOptoin to defOpts
        for key in vars(daOption):
            value = getattr(daOption, key)
            defOpts[key] = [type(value), value]

        return defOpts

    def _checkOptions(self):
        """
        Check if the combination of options are valid.
        NOTE: we should add all possible checks here!
        """

        if self.getOption("solverName") == "DARhoJSTFoam":
            # Read the case dictionary once and report the same error on every rank.
            error = None
            if self.comm.rank == 0:
                command = ["foamDictionary", "constant/turbulenceProperties", "-value", "-entry"]
                try:
                    model = subprocess.check_output(command + ["simulationType"], text=True).strip()
                    if model == "RAS":
                        model = subprocess.check_output(command + ["RAS.RASModel"], text=True).strip()
                        supported = model in ("SpalartAllmaras", "SpalartAllmarasNEG", "kOmegaSST", "GEKO", "dummy")
                    else:
                        supported = False
                    if not supported:
                        error = f"DARhoJSTFoam requires RAS with SpalartAllmaras, SpalartAllmarasNEG, kOmegaSST, GEKO, or dummy (laminar). Selected: {model}."
                except (OSError, subprocess.CalledProcessError) as exc:
                    error = (
                        f"DARhoJSTFoam could not read the turbulence model from constant/turbulenceProperties: {exc}"
                    )
            error = self.comm.bcast(error, root=0)
            if error:
                raise Error(error)

        if not self.getOption("useAD")["mode"] in ["reverse", "forward", "none"]:
            raise Error("useAD->mode only supports reverse, forward, or none!")

        if self.getOption("adjEqnSolMethod") == "fixedPoint":
            # for the fixed-point adjoint, we should not normalize the states and residuals
            if self.comm.rank == 0:
                print("Fixed-point adjoint mode detected. Unset normalizeStates and normalizeResiduals...")

            # force the normalize states to be an empty dict
            if len(self.getOption("normalizeStates")) > 0:
                raise Error("Please do not set any normalizeStates for the fixed-point adjoint!")
            # force the normalize residuals to be None; don't normalize any residuals
            self.setOption("normalizeResiduals", ["None"])
            # update this option to the C++ layer
            self.updateDAOption()

        if self.getOption("discipline") not in ["aero", "thermal"]:
            raise Error("discipline: %s not supported. Options are: aero or thermal" % self.getOption("discipline"))

        # check the patchNames from primalBC dict
        primalBCDict = self.getOption("primalBC")
        for bcKey in primalBCDict:
            try:
                patches = primalBCDict[bcKey]["patches"]
            except Exception:
                continue
            for patchName in patches:
                if patchName not in self.boundaries.keys():
                    raise Error(
                        "primalBC-%s-patches-%s is not valid. Please use a patchName from the boundaries list: %s"
                        % (bcKey, patchName, self.boundaries.keys())
                    )

        # check the patch names from function dict
        functionDict = self.getOption("function")
        for objKey in functionDict:
            try:
                patches = functionDict[objKey]["patches"]
            except Exception:
                continue
            for patchName in patches:
                if patchName not in self.boundaries.keys():
                    raise Error(
                        "function-%s-patches-%s is not valid. Please use a patchName from the boundaries list: %s"
                        % (objKey, patchName, self.boundaries.keys())
                    )

        # check other combinations...

    def calcPrimalResidualStatistics(self, mode):
        if self.getOption("useAD")["mode"] in ["forward", "reverse"]:
            self.solverAD.calcPrimalResidualStatistics(mode)
        else:
            self.solver.calcPrimalResidualStatistics(mode)

    def writeAdjointFields(self, function, writeTime, psi):
        """
        Write the adjoint variables in OpenFOAM field format for post-processing
        """

        if self.getOption("writeAdjointFields"):
            if len(self.getOption("function").keys()) > 1:
                raise Error("writeAdjointFields supports only one function, while multiple are defined!")
            self.solver.writeAdjointFields(function, writeTime, psi)

    def evalFunctions(self, funcs):
        """
        Evaluate the desired functions given in iterable object,

        Examples
        --------
        >>> funcs = {}
        >>> CFDsolver()
        >>> CFDsolver.evalFunctions(funcs)
        >>> # Result will look like:
        >>> # {'CL':0.501, 'CD':0.02750}
        """

        for funcName in list(self.getOption("function").keys()):
            # call self.solver.getFunctionValue to get the functionValue from
            # the DASolver
            if self.getOption("useAD")["mode"] == "forward":
                functionValue = self.solverAD.getTimeOpFuncVal(funcName)
            else:
                functionValue = self.solver.getTimeOpFuncVal(funcName)
            funcs[funcName] = functionValue

        return

    def addFamilyGroup(self, groupName, families):
        """
        Add a custom grouping of families called groupName. The groupName
        must be distinct from the existing families. All families must
        in the 'families' list must be present in the mesh file.
        Parameters
        ----------
        groupName : str
            User-supplied custom name for the family groupings
        families : list
            List of string. Family names to combine into the family group
        """

        # Do some error checking
        if groupName in self.families:
            raise Error(
                "The specified groupName '%s' already exists in the mesh file or has already been added." % groupName
            )

        # We can actually allow for nested groups. That is, an entry
        # in families may already be a group added in a previous call.
        indices = []
        for fam in families:
            if fam not in self.families:
                raise Error(
                    "The specified family '%s' for group '%s', does "
                    "not exist in the mesh file or has "
                    "not already been added. The current list of "
                    "families (original and grouped) is: %s" % (fam, groupName, repr(self.families.keys()))
                )

            indices.extend(self.families[fam])

        # It is very important that the list of families is sorted
        # because in fortran we always use a binary search to check if
        # a famID is in the list.
        self.families[groupName] = sorted(np.unique(indices))

    def setMesh(self, mesh):
        """
        Set the mesh object to the aero_solver to do geometric deformations
        Parameters
        ----------
        mesh : MBMesh or USMesh object
            The mesh object for doing the warping
        """

        # Store a reference to the mesh
        self.mesh = mesh

        # Setup External Warping with volume indices
        meshInd = self.getSolverMeshIndices()
        self.mesh.setExternalMeshIndices(meshInd)

        # Set the surface the user has supplied:
        conn, faceSizes = self.getSurfaceConnectivity(self.allWallsGroup)
        pts = self.getSurfaceCoordinates(self.allWallsGroup)
        self.mesh.setSurfaceDefinition(pts, conn, faceSizes)

        # IDWarp's Python copy of the OpenFOAM mesh is only needed when no surface is supplied.
        # The warping data now lives in Fortran, so free it to save memory. Keep the file names for writeGrid.
        for key in ("x0", "faces", "boundaries", "owner", "neighbour"):
            self.mesh.OFData.pop(key, None)

    def getSurfaceConnectivity(self, groupName=None):
        """
        Return the connectivity of the coordinates at which the forces (or tractions) are
        defined. This is the complement of getForces() which returns
        the forces at the locations returned in this routine.

        Parameters
        ----------
        groupName : str
            Group identifier to get only forces cooresponding to the
            desired group. The group must be a family or a user-supplied
            group of families. The default is None which corresponds to
            all wall-type surfaces.
        """

        if groupName is None:
            groupName = self.allWallsGroup

        # loop over the families in this group and populate the connectivity
        famInd = self.families[groupName]
        conn = []
        faceSizes = []

        pointOffset = 0
        for Ind in famInd:
            # select the face from the basic families
            name = self.basicFamilies[Ind]

            # get the size of this
            bc = self.boundaries[name]
            nPts = len(bc["indicesRed"])

            # get the number of reduced faces associated with this boundary
            nFace = len(bc["facesRed"])

            # check that this isn't an empty boundary
            if nFace > 0:
                # loop over the faces and add them to the connectivity and faceSizes array
                for iFace in range(nFace):
                    face = copy.copy(bc["facesRed"][iFace])
                    for i in range(len(face)):
                        face[i] += pointOffset
                    conn.extend(face)
                    faceSizes.append(len(face))

                pointOffset += nPts

        return conn, faceSizes

    def getTriangulatedMeshSurface(self, groupName=None, **kwargs):
        """
        This function returns a trianguled verision of the surface
        mesh on all processors. The intent is to use this for doing
        constraints in DVConstraints.
        Returns
        -------
        surf : list
           List of points and vectors describing the surface. This may
           be passed directly to DVConstraint setSurface() function.
        """

        if groupName is None:
            groupName = self.allWallsGroup

        # Obtain the points and connectivity for the specified
        # groupName
        pts = self.comm.allgather(self.getSurfaceCoordinates(groupName, **kwargs))
        conn, faceSizes = self.getSurfaceConnectivity(groupName)
        conn = np.array(conn).flatten()
        conn = self.comm.allgather(conn)
        faceSizes = self.comm.allgather(faceSizes)

        # Triangle info...point and two vectors
        p0 = []
        v1 = []
        v2 = []

        # loop over the faces
        for iProc in range(len(faceSizes)):

            connCounter = 0
            for iFace in range(len(faceSizes[iProc])):
                # Get the number of nodes on this face
                faceSize = faceSizes[iProc][iFace]
                faceNodes = conn[iProc][connCounter : connCounter + faceSize]

                # Start by getting the centerpoint
                ptSum = [0, 0, 0]
                for i in range(faceSize):
                    # idx = ptCounter+i
                    idx = faceNodes[i]
                    ptSum += pts[iProc][idx]

                avgPt = ptSum / faceSize

                # Now go around the face and add a triangle for each adjacent pair
                # of points. This assumes an ordered connectivity from the
                # meshwarping
                for i in range(faceSize):
                    idx = faceNodes[i]
                    p0.append(avgPt)
                    v1.append(pts[iProc][idx] - avgPt)
                    if i < (faceSize - 1):
                        idxp1 = faceNodes[i + 1]
                        v2.append(pts[iProc][idxp1] - avgPt)
                    else:
                        # wrap back to the first point for the last element
                        idx0 = faceNodes[0]
                        v2.append(pts[iProc][idx0] - avgPt)

                # Now increment the connectivity
                connCounter += faceSize

        return [p0, v1, v2]

    def printFamilyList(self):
        """
        Print a nicely formatted dictionary of the family names
        """
        Info(self.families)

    def _initializeOptions(self, options):
        """
        Initialize the options passed into pyDAFoam

        Parameters
        ----------

        options : dictionary
            The list of options to use with pyDAFoam.
        """

        # If 'options' is None raise an error
        if options is None:
            raise Error("The 'options' keyword argument must be passed pyDAFoam.")

        # set immutable options that users should not change during the optimization
        self.imOptions = self._getImmutableOptions()

        # Load all the option information:
        self.defaultOptions = self._getDefOptions()

        # we need to adjust the default p primalValueBounds for incompressible solvers
        if options["solverName"] in self.solverRegistry["Incompressible"]:
            self.defaultOptions["primalVarBounds"][1]["pMin"] = -50000.0
            self.defaultOptions["primalVarBounds"][1]["pMax"] = 50000.0
            self.defaultOptions["primalVarBounds"][1]["p_rghMin"] = -50000.0
            self.defaultOptions["primalVarBounds"][1]["p_rghMax"] = 50000.0

        # Require the case to specify its reference Mach when enabling low-Mach treatment.
        if options["solverName"] == "DARhoJSTFoam" and options.get("rhoJST", {}).get("lowMach", False):
            if "MachRef" not in options["rhoJST"]:
                raise Error("Set rhoJST.MachRef explicitly when lowMach is enabled.")

        # Set options based on defaultOptions
        # we basically overwrite defaultOptions with the given options
        # first assign self.defaultOptions to self.options
        self.options = OrderedDict()
        for key in self.defaultOptions:
            if len(self.defaultOptions[key]) != 2:
                raise Error("key %s has wrong format! Example: {'iters' : [int, 1]}" % key)
            self.options[key] = self.defaultOptions[key]
        # now set options to self.options
        for key in options:
            # Accept the old input key unless the case explicitly sets the new option.
            if key == "forceMeshWaveFrozen":
                if "wallDistanceFrozen" not in options:
                    self._initOption("wallDistanceFrozen", options[key])
                continue
            self._initOption(key, options[key])

        return

    def _initializeComm(self, comm):
        """
        Initialize MPI COMM and setup parallel flags
        """

        # Set the MPI Communicators and associated info
        if comm is None:
            comm = MPI.COMM_WORLD
        self.comm = comm

        # Check whether we are running in parallel
        nProc = self.comm.size
        self.parallel = False
        if nProc > 1:
            self.parallel = True

        # Save the rank and number of processors
        self.rank = self.comm.rank
        self.nProcs = self.comm.size

        # Setup the parallel flag for OpenFOAM executives
        self.parallelFlag = ""
        if self.parallel:
            self.parallelFlag = "-parallel"

        return

    def deformDynamicMesh(self):
        """
        Deform the dynamic mesh and save to them to the disk
        """

        if not self.getOption("dynamicMesh")["active"]:
            return

        Info("Deforming dynamic mesh")

        # if we do not have the volCoord as the input, we need to run this only once
        # otherwise, we need to deform the dynamic mesh for each primal solve
        if self.solver.hasVolCoordInput() == 0:
            # if the mesh has been deformed, return
            if self.dynamicMeshDeformed == 1:
                return

        mode = self.getOption("dynamicMesh")["mode"]

        deltaT = self.solver.getDeltaT()

        endTime = self.solver.getEndTime()
        endTimeIndex = round(endTime / deltaT)
        nLocalPoints = self.solver.getNLocalPoints()

        if mode == "rotation":
            center = self.getOption("dynamicMesh")["center"]
            axis = self.getOption("dynamicMesh")["axis"]
            omega = self.getOption("dynamicMesh")["omega"]

            # always get the initial mesh from OF layer
            points0 = np.zeros(nLocalPoints * 3)
            self.solver.getOFMeshPoints(points0)
            # NOTE: we also write the mesh point for t = 0
            self.solver.writeMeshPoints(points0, 0.0)

            # do a for loop to incrementally deform the mesh by a deltaT
            points = np.reshape(points0, (-1, 3))
            for i in range(1, endTimeIndex + 1):
                t = i * deltaT
                dTheta = omega * deltaT
                dCosTheta = np.cos(dTheta)
                dSinTheta = np.sin(dTheta)

                for pointI in range(nLocalPoints):

                    if axis == "z":
                        xTemp = points[pointI][0] - center[0]
                        yTemp = points[pointI][1] - center[1]

                        points[pointI][0] = dCosTheta * xTemp - dSinTheta * yTemp + center[0]
                        points[pointI][1] = dSinTheta * xTemp + dCosTheta * yTemp + center[1]
                    else:
                        raise Error("axis not valid! Options are: z")

                pointsWrite = points.flatten()
                self.solver.writeMeshPoints(pointsWrite, t)
        elif mode == "rotation_ramp":
            center = self.getOption("dynamicMesh")["center"]
            axis = self.getOption("dynamicMesh")["axis"]
            omega = self.getOption("dynamicMesh")["omega"]
            s = self.getOption("dynamicMesh")["s"]
            t0 = self.getOption("dynamicMesh")["t0"]

            # always get the initial mesh from OF layer
            points0 = np.zeros(nLocalPoints * 3)
            self.solver.getOFMeshPoints(points0)
            # NOTE: we also write the mesh point for t = 0
            self.solver.writeMeshPoints(points0, 0.0)

            # do a for loop to incrementally deform the mesh by a deltaT
            points = np.reshape(points0, (-1, 3))
            for i in range(1, endTimeIndex + 1):
                t = i * deltaT
                dTheta = omega * (np.tanh(s * ((2 * t / t0) - 1)) + np.tanh(s)) / (1 + np.tanh(s)) * deltaT
                dCosTheta = np.cos(dTheta)
                dSinTheta = np.sin(dTheta)

                for pointI in range(nLocalPoints):

                    if axis == "z":
                        xTemp = points[pointI][0] - center[0]
                        yTemp = points[pointI][1] - center[1]

                        points[pointI][0] = dCosTheta * xTemp - dSinTheta * yTemp + center[0]
                        points[pointI][1] = dSinTheta * xTemp + dCosTheta * yTemp + center[1]
                    else:
                        raise Error("axis not valid! Options are: z")

                pointsWrite = points.flatten()
                self.solver.writeMeshPoints(pointsWrite, t)
        else:
            raise Error("mode not valid! Options are: rotation")

        # reset the time
        self.solver.setTime(0.0, 0)
        self.dynamicMeshDeformed = 1

    def readDynamicMeshPoints(self, timeVal, deltaT, timeIndex, ddtSchemeOrder):
        """
        Read the dynamic mesh points saved in the folders 0.001, 0.002
        NOTE: if the backward scheme is used we need to read the mesh
        for 3 time levels to get the correct V0, V00 etc
        NOTE: setting the proper time index is critical because the fvMesh
        will use timeIndex to calculate meshPhi, V0 etc
        """
        if timeVal < deltaT:
            raise Error("timeVal not valid")

        if ddtSchemeOrder == 1:
            # no special treatment
            pass
        elif ddtSchemeOrder == 2:
            # need to read timeVal - 2*deltaT
            time_2 = max(timeVal - 2 * deltaT, 0.0)
            # NOTE: the index can go to negative, just to force the fvMesh to update V0, V00 etc
            index_2 = timeIndex - 2
            self.solver.setTime(time_2, index_2)
            self.solver.readMeshPoints(time_2)
            self.solverAD.setTime(time_2, index_2)
            self.solverAD.readMeshPoints(time_2)
        else:
            raise Error("ddtSchemeOrder not supported")

        # read timeVal - deltaT points
        time_1 = max(timeVal - deltaT, 0.0)
        index_1 = timeIndex - 1
        self.solver.setTime(time_1, index_1)
        self.solver.readMeshPoints(time_1)
        self.solverAD.setTime(time_1, index_1)
        self.solverAD.readMeshPoints(time_1)
        # read timeVal points
        self.solver.setTime(timeVal, timeIndex)
        self.solver.readMeshPoints(timeVal)
        self.solverAD.setTime(timeVal, timeIndex)
        self.solverAD.readMeshPoints(timeVal)

    def readStateVars(self, timeVal, deltaT):
        """
        Read the state variables in to OpenFOAM's state fields
        """

        # read current time
        self.solver.readStateVars(timeVal, 0)
        self.solverAD.readStateVars(timeVal, 0)

        # read old time
        t0 = timeVal - deltaT
        self.solver.readStateVars(t0, 1)
        self.solverAD.readStateVars(t0, 1)

        # read old old time
        t00 = timeVal - 2 * deltaT
        self.solver.readStateVars(t00, 2)
        self.solverAD.readStateVars(t00, 2)

        # assign the state from OF field to wVec so that the wVec
        # is update to date for unsteady adjoint
        # self.solver.ofField2StateVec(self.wVec)

    def set_solver_input(self, inputs, DVGeo=None):
        """
        Set solver input. If it is forward mode, we also set the seeds
        """
        inputDict = self.getOption("inputInfo")

        for inputName in list(inputDict.keys()):
            # this input is attached to solver comp
            if "solver" in inputDict[inputName]["components"]:
                inputType = inputDict[inputName]["type"]
                input = inputs[inputName]
                inputSize = len(input)
                seeds = np.zeros(inputSize)
                if self.getOption("useAD")["mode"] == "forward":
                    if inputType == "volCoord":
                        if self.getOption("useAD")["dvName"] not in list(inputDict.keys()):
                            seeds = self.calcFFD2XvSeeds(DVGeo)
                    else:
                        if inputName == self.getOption("useAD")["dvName"]:
                            seedIndex = self.getOption("useAD")["seedIndex"]
                            seeds[seedIndex] = 1.0

            # here we need to update the solver input for both solver and solverAD
            self.solver.setSolverInput(inputName, inputType, inputSize, input, seeds)
            self.solverAD.setSolverInput(inputName, inputType, inputSize, input, seeds)

    def calcFFD2XvSeeds(self, DVGeo=None):
        # Calculate the FFD2XvSeed array:
        # Given a FFD seed xDvDot, run pyGeo and IDWarp and propagate the seed to Xv seed xVDot:
        #     xSDot = \\frac{dX_{S}}{dX_{DV}}\\xDvDot
        #     xVDot = \\frac{dX_{V}}{dX_{S}}\\xSDot

        # Then, we assign this vector to FFD2XvSeed in the mphys_dafoam
        # This will be used in forward mode AD runs

        discipline = self.getOption("discipline")

        if DVGeo is None:
            raise Error("calcFFD2XvSeeds is call but no DVGeo object found! Call add_dvgeo in the run script!")

        if self.mesh is None:
            raise Error("calcFFD2XvSeeds is call but no mesh object found!")

        dvName = self.getOption("useAD")["dvName"]
        seedIndex = self.getOption("useAD")["seedIndex"]
        # create xDVDot vec and initialize it with zeros
        xDV = DVGeo.getValues()

        # create a copy of xDV and set the seed to 1.0
        # the dv and index depends on dvName and seedIndex
        xDvDot = {}
        for key in list(xDV.keys()):
            xDvDot[key] = np.zeros_like(xDV[key])
        xDvDot[dvName][seedIndex] = 1.0

        # get the original surf coords
        xs0 = self.getSurfaceCoordinates(self.allSurfacesGroup)
        xSDot0 = np.zeros_like(xs0)
        xSDot0 = self.mapVector(xSDot0, self.allSurfacesGroup, self.designSurfacesGroup)

        # get xSDot
        if discipline != "aero":
            raise Error("Unsupported discipline %s for DVGeo point-set lookup" % discipline)
        ptSetName = "x_aero0_geometry_output"
        xSDot = DVGeo.totalSensitivityProd(xDvDot, ptSetName=ptSetName).reshape(xSDot0.shape)
        # get xVDot
        xVDot = self.mesh.warpDerivFwd(xSDot)

        return xVDot

    def _initSolver(self):
        """
        Initialize the solvers. This needs to be called before calling any runs
        """

        if self.solverInitialized == 1:
            raise Error("pyDAFoam: self._initSolver has been called! One shouldn't initialize solvers twice!")

        solverName = self.getOption("solverName")
        solverArg = solverName + " -python " + self.parallelFlag

        from .libs.pyDASolvers import pyDASolvers

        self.solver = pyDASolvers(solverArg.encode(), self.options)

        if self.getOption("useAD")["mode"] == "forward":

            from .libs.ADF.pyDASolvers import pyDASolvers as pyDASolversAD

            self.solverAD = pyDASolversAD(solverArg.encode(), self.options)

        elif self.getOption("useAD")["mode"] == "reverse":

            from .libs.ADR.pyDASolvers import pyDASolvers as pyDASolversAD

            self.solverAD = pyDASolversAD(solverArg.encode(), self.options)

        else:
            # primal only: dummy solverAD whose methods do nothing
            class _NoAD:
                def __getattr__(self, name):
                    return lambda *args, **kwargs: None

            self.solverAD = _NoAD()

        self.solver.initSolver()
        self.solverAD.initSolver()

        Info("Init solver done! ElapsedClockTime %f s" % self.solver.getElapsedClockTime())
        Info("Init solver done! ElapsedCpuTime %f s" % self.solver.getElapsedCpuTime())

        self.solverInitialized = 1

        return

    def runDecomposePar(self):
        """
        Run decomposePar to parallel run
        """

        # don't run it if it is a serial case
        if self.comm.size == 1:
            return

        # write the decomposeParDict file with the correct numberOfSubdomains number
        self._writeDecomposeParDict()

        command = ["decomposePar"]
        args = self.getOption("decomposeParDict")["args"]

        for arg in args:
            if arg != "None":
                command.append(arg)

        if self.comm.rank == 0:
            status = subprocess.call(command, stdout=sys.stdout, stderr=subprocess.STDOUT, shell=False)
            if status != 0:
                # raise Error('pyDAFoam: status %d: Unable to run decomposePar'%status)
                print("\nUnable to run decomposePar, the domain has been already decomposed?\n", flush=True)
        self.comm.Barrier()

        return

    def writeVTK(self, name="solution"):
        """
        Collectively write current mesh/fields to VTK/<name>, replacing that output only.
        The writeVTK option controls activation and optional fields/patches name lists.

        Parameters
        ----------
        name : str
            Output directory name, e.g., "scenario0". All ranks must use the same name.

        Returns
        -------
        str
            Absolute output directory containing the volume/boundary VTK files and VTM index,
            or None when writeVTK["active"] is False.
        """
        # An inactive writer must leave existing outputs untouched.
        if not self.getOption("writeVTK")["active"]:
            return None
        # Keep cleanup confined to one named output, never the case or another scenario.
        if not name or name in (".", "..") or os.path.basename(name) != name:
            raise ValueError("VTK name must be a single non-empty directory name")
        outputDir = os.path.abspath(os.path.join("VTK", name))
        # Slices are written by OpenFOAM to postProcessing/<name>/<time>; the time name can change
        # between calls, so remove the whole folder to keep only the latest slices.
        sliceDir = os.path.abspath(os.path.join("postProcessing", name))
        error = None
        if self.comm.rank == 0:
            try:
                if os.path.exists(outputDir):
                    shutil.rmtree(outputDir)
                if os.path.exists(sliceDir):
                    shutil.rmtree(sliceDir)
            except OSError as err:
                error = str(err)
        # Synchronize cleanup and propagate failures before entering the collective writer.
        error = self.comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(error)
        self.solver.writeVTK(outputDir)
        self.comm.Barrier()
        return outputDir

    def deletePrevPrimalSolTime(self):
        """
        Delete the previous primal solution time folder
        """

        solTime = self.solver.getPrevPrimalSolTime()

        rootDir = os.getcwd()
        if self.parallel:
            checkPath = os.path.join(rootDir, "processor%d/%g" % (self.comm.rank, solTime))
        else:
            checkPath = os.path.join(rootDir, "%g" % solTime)

        if os.path.isdir(checkPath):
            try:
                shutil.rmtree(checkPath)
            except Exception:
                raise Error("Can not delete %s" % checkPath)

            Info("Previous solution time %g found and deleted." % solTime)
        else:
            Info("Previous solution time %g not found and nothing deleted." % solTime)

        return

    def renameSolution(self, solIndex):
        """
        Rename the primal solution folder to specific format for post-processing. The renamed time has the
        format like 0.0001, 0.0002, etc. One can load these intermediate shapes and fields and
        plot them in paraview.
        The way it is implemented is that we sort the solution folder and consider the largest time folder
        as the solution folder and rename it

        Parameters
        ----------
        solIndex: int
            The major interation index
        """

        rootDir = os.getcwd()
        if self.parallel:
            checkPath = os.path.join(rootDir, "processor%d" % self.comm.rank)
        else:
            checkPath = rootDir

        latestTime = self.solver.getLatestTime()

        if latestTime < 1.0:
            Info("Latest solution time %g less than 1, not renamed." % latestTime)
            renamed = False
            return latestTime, renamed

        distTime = "%g" % (solIndex / 1e4)
        targetTime = "%g" % latestTime

        src = os.path.join(checkPath, targetTime)
        dst = os.path.join(checkPath, distTime)

        Info("Moving time %s to %s" % (targetTime, distTime))

        if os.path.isdir(dst):
            raise Error("%s already exists, moving failed!" % dst)
        else:
            try:
                shutil.move(src, dst)
            except Exception:
                raise Error("Can not move %s to %s" % (src, dst))

        renamed = True
        return distTime, renamed

    def _readMeshInfo(self):
        """
        Initialize mesh information and read mesh information
        """

        dirName = os.getcwd()

        self.fileNames, self.xv, faces, self.boundaries = self._readOFGrid(dirName)

        return faces

    def setSurfaceCoordinates(self, coordinates, groupName=None):
        """
        Set the updated surface coordinates for a particular group.
        Parameters
        ----------
        coordinates : numpy array
            Numpy array of size Nx3, where N is the number of coordinates on this processor.
            This array must have the same shape as the array obtained with getSurfaceCoordinates()
        groupName : str
            Name of family or group of families for which to return coordinates for.
        """
        if self.mesh is None:
            return

        if groupName is None:
            groupName = self.allWallsGroup

        self._updateGeomInfo = True
        if self.mesh is None:
            raise Error("Cannot set new surface coordinate locations without a mesh" "warping object present.")

        # First get the surface coordinates of the meshFamily in case
        # the groupName is a subset, those values will remain unchanged.

        meshSurfCoords = self.getSurfaceCoordinates(self.allWallsGroup)
        meshSurfCoords = self.mapVector(coordinates, groupName, self.allWallsGroup, meshSurfCoords)

        self.mesh.setSurfaceCoordinates(meshSurfCoords)

    def getSurfaceCoordinates(self, groupName=None):
        """
        Return the coordinates for the surfaces defined by groupName.

        Parameters
        ----------
        groupName : str
            Group identifier to get only coordinates cooresponding to
            the desired group. The group must be a family or a
            user-supplied group of families. The default is None which
            corresponds to all wall-type surfaces.

        Output
        ------
        xs: numpy array of size nPoints * 3 for surface points
        """

        if groupName is None:
            groupName = self.allWallsGroup

        # Get the required size
        npts, ncell = self._getSurfaceSize(groupName)
        xs = np.zeros((npts, 3), self.dtype)

        # loop over the families in this group and populate the surface
        famInd = self.families[groupName]
        counter = 0
        for Ind in famInd:
            name = self.basicFamilies[Ind]
            bc = self.boundaries[name]
            for ptInd in bc["indicesRed"]:
                xs[counter, :] = self.xv[ptInd]
                counter += 1

        return xs

    def _getSurfaceSize(self, groupName):
        """
        Internal routine to return the size of a particular surface. This
        does *NOT* set the actual family group
        """
        if groupName is None:
            groupName = self.allSurfacesGroup

        if groupName not in self.families:
            raise Error(
                "'%s' is not a family in the OpenFoam Case or has not been added"
                " as a combination of families" % groupName
            )

        # loop over the basic surfaces in the family group and sum up the number of
        # faces and nodes

        famInd = self.families[groupName]
        nPts = 0
        nCells = 0
        for Ind in famInd:
            name = self.basicFamilies[Ind]
            bc = self.boundaries[name]
            nCells += len(bc["facesRed"])
            nPts += len(bc["indicesRed"])

        return nPts, nCells

    def setPrimalBoundaryConditions(self, printInfo=1, printInfoAD=0):
        """
        Assign the boundary condition defined in primalBC to the OF fields
        """
        self.solver.setPrimalBoundaryConditions(printInfo)
        self.solverAD.setPrimalBoundaryConditions(printInfoAD)

    def setPrimalInitialConditions(self, printInfo=1, printInfoAD=0):
        """
        Assign the initial condition defined in primalInitCondition to the OF fields
        """
        self.solver.setPrimalInitialConditions(printInfo)
        self.solver.getInitStateVals(printInfo)
        self.solverAD.setPrimalInitialConditions(printInfoAD)
        self.solverAD.getInitStateVals(printInfoAD)

    def _computeBasicFamilyInfo(self, faces):
        """
        Loop over the boundary data and compute necessary family
        information for the basic patches

        Parameters
        ----------
        faces : list
            Point indices for all faces, read by _readOFGrid
        """
        # get the list of basic families
        self.basicFamilies = sorted(self.boundaries.keys())

        # save and return a list of the wall boundaries
        self.wallList = []
        counter = 0
        # for each boundary, figure out the unique list of volume node indices it uses
        for name in self.basicFamilies:
            # setup the basic families dictionary
            self.families[name] = [counter]
            counter += 1

            # Create a handle for this boundary
            bc = self.boundaries[name]

            # get the number of faces associated with this boundary
            nFace = len(bc["faces"])

            # create the point index list
            indices = []

            # check that this isn't an empty boundary
            if nFace > 0:
                for iFace in bc["faces"]:
                    # get the node information for the current face
                    face = faces[iFace]
                    indices.extend(face)

            # Get the unique point entries for this boundary
            indices = np.unique(indices)

            # now create the reverse dictionary to connect the reduced set with the original
            inverseInd = {}
            for i in range(len(indices)):
                inverseInd[indices[i]] = i

            # Now loop back over the faces and store the connectivity in terms of the reduces index set
            # Here facesRed store the boundary face reduced-point-index
            # For example,
            # 'indicesRed': [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80] <- unique point index for this boundary
            # 'facesRed': [0, 8, 9, 1], [1, 9, 10, 2] <- Here 0 means the 0th point index (0) in indicesRed, and 8 means the 8th
            # point index (64) in incidexRed. So [0 8 9 1] corresponds to the face [0 64 72 8] in the original point index system.
            # NOTE: using the reduce face indexing will faciliate the connectivity calls
            facesRed = []
            for iFace in bc["faces"]:
                # get the node information for the current face
                face = faces[iFace]
                nNodes = len(face)
                # Generate the reduced connectivity.
                faceReduced = []
                for j in range(nNodes):
                    indOrig = face[j]
                    indRed = inverseInd[indOrig]
                    faceReduced.append(indRed)
                facesRed.append(faceReduced)

            # Check that the length of faces and facesRed are equal
            if not (len(bc["faces"]) == len(facesRed)):
                raise Error("Connectivity for faces on reduced index set is not the same length as original.")

            # put the reduced faces and index list in the boundary dict
            bc["facesRed"] = facesRed
            bc["indicesRed"] = list(indices)
            # the global face indices are replaced by facesRed and no longer needed
            del bc["faces"]

            # now check for walls
            if bc["type"] == "wall" or bc["type"] == "slip" or bc["type"] == "cyclic":
                self.wallList.append(name)

        return

    def getSolverMeshIndices(self):
        """
        Get the list of indices to pass to the mesh object for the
        volume mesh mapping
        """

        # Setup External Warping
        nCoords = self.xv.size

        nCoords = self.comm.allgather(nCoords)
        offset = 0
        for i in range(self.comm.rank):
            offset += nCoords[i]

        meshInd = np.arange(nCoords[self.comm.rank]) + offset

        return meshInd

    def mapVector(self, vec1, groupName1, groupName2, vec2=None):
        """This is the main workhorse routine of everything that deals with
        families in pyDAFoam. The purpose of this routine is to convert a
        vector 'vec1' (of size Nx3) that was evaluated with
        'groupName1' and expand or contract it (and adjust the
        ordering) to produce 'vec2' evaluated on groupName2.

        A little ascii art might help. Consider the following "mesh"
        . Family 'fam1' has 9 points, 'fam2' has 10 pts and 'fam3' has
        5 points.  Consider that we have also also added two
        additional groups: 'f12' containing 'fam1' and 'fma2' and a
        group 'f23' that contains families 'fam2' and 'fam3'. The vector
        we want to map is 'vec1'. It is length 9+10. All the 'x's are
        significant values.

        The call: mapVector(vec1, 'f12', 'f23')

        will produce the "returned vec" array, containing the
        significant values from 'fam2', where the two groups overlap,
        and the new values from 'fam3' set to zero. The values from
        fam1 are lost. The returned vec has size 15.

            fam1     fam2      fam3
        |---------+----------+------|

        |xxxxxxxxx xxxxxxxxxx|        <- vec1
                  |xxxxxxxxxx 000000| <- returned vec (vec2)

        Parameters
        ----------
        vec1 : Numpy array
            Array of size Nx3 that will be mapped to a different family set.

        groupName1 : str
            The family group where the vector vec1 is currently defined

        groupName2 : str
            The family group where we want to the vector to mapped into

        vec2 : Numpy array or None
            Array containing existing values in the output vector we want to keep.
            If this vector is not given, the values will be filled with zeros.

        Returns
        -------
        vec2 : Numpy array
            The input vector mapped to the families defined in groupName2.
        """
        if groupName1 not in self.families or groupName2 not in self.families:
            raise Error(
                "'%s' or '%s' is not a family in the mesh file or has not been added"
                " as a combination of families" % (groupName1, groupName2)
            )

        # Shortcut:
        if groupName1 == groupName2:
            return vec1

        if vec2 is None:
            npts, ncell = self._getSurfaceSize(groupName2)
            vec2 = np.zeros((npts, 3), self.dtype)

        famList1 = self.families[groupName1]
        famList2 = self.families[groupName2]

        """
        This functionality is predicated on the surfaces being traversed in the
        same order every time. Loop over the allfamilies list, keeping track of sizes
        as we go and if the family is in both famLists, copy the values from vec1 to vec2.

        """

        vec1counter = 0
        vec2counter = 0

        for ind in self.families[self.allSurfacesGroup]:
            npts, ncell = self._getSurfaceSize(self.basicFamilies[ind])

            if ind in famList1 and ind in famList2:
                vec2[vec2counter : npts + vec2counter] = vec1[vec1counter : npts + vec1counter]

            if ind in famList1:
                vec1counter += npts

            if ind in famList2:
                vec2counter += npts

        return vec2

    # base case files
    def _readOFGrid(self, caseDir):
        """
        Read in the mesh information we need to run the case using pyofm

        Parameters
        ----------
        caseDir : str
            The directory containing the openFOAM Mesh files
        """

        Info("Reading OpenFOAM mesh information...")

        from pyofm import PYOFM

        # Initialize pyOFM
        ofm = PYOFM(comm=self.comm)

        # generate the file names
        fileNames = ofm.getFileNames(caseDir, comm=self.comm)

        # Read in the volume points
        x0 = ofm.readVolumeMeshPoints()

        # Read the face info for the mesh
        faces = ofm.readFaceInfo()

        # Read the boundary info
        boundaries = ofm.readBoundaryInfo(faces)

        return fileNames, x0, faces, boundaries

    def setOption(self, name, value):
        """
        Set a value to options.
        NOTE: calling this function will only change the values in self.options
        It will NOT change values for allOptions_ in DAOption. To make the options changes
        from pyDAFoam to DASolvers, call self.updateDAOption()

        Parameters
        ----------
        name : str
           Name of option to set. Not case sensitive
        value : varies
           Value to set. Type is checked for consistency.

        Examples
        --------
        If self.options reads:
        self.options =
        {
            'solverName': [str, 'DASimpleFoam'],
            'flowEndTime': [float, 1.0]
        }
        Then, calling self.options('solverName', 'DARhoSimpleFoam') will give:
        self.options =
        {
            'solverName': [str, 'DARhoSimpleFoam'],
            'flowEndTime': [float, 1.0]
        }


        NOTE: if 'value' is of dict type, we will set all the subKey values in
        'value' dict to self.options, instead of overiding it. This works for
        only THREE levels of subDicts

        For example, if self.options reads
        self.options =
        {
            'function': [dict, {
                'name': 'CD',
                'direction': [1.0, 0.0, 0.0],
                'scale': 1.0}]
        }

        Then, calling self.setOption('function', {'name': 'CL'}) will give:

        self.options =
        {
            'function': [dict, {
                'name': 'CL',
                'direction': [1.0, 0.0, 0.0],
                'scale': 1.0}]
        }

        INSTEAD OF

        self.options =
        {
            'function': [dict, {'name': 'CL'}]
        }
        """

        try:
            self.defaultOptions[name]
        except KeyError:
            Error("Option '%-30s' is not a valid %s option." % (name, self.name))

        # Make sure we are not trying to change an immutable option if
        # we are not allowed to.
        if name in self.imOptions:
            raise Error("Option '%-35s' cannot be modified after the solver " "is created." % name)

        # Now we know the option exists, lets check if the type is ok:
        if isinstance(value, self.defaultOptions[name][0]):
            # the type matches, now we need to check if the 'value' is of dict type, if yes, we only
            # replace the subKey values of 'value', instead of overiding all the subKey values
            # NOTE. we only check 3 levels of subKeys
            if isinstance(value, dict):
                for subKey1 in value:
                    # check if this subKey is still a dict.
                    if isinstance(value[subKey1], dict):
                        for subKey2 in value[subKey1]:
                            # check if this subKey is still a dict.
                            if isinstance(value[subKey1][subKey2], dict):
                                for subKey3 in value[subKey1][subKey2]:
                                    self.options[name][1][subKey1][subKey2][subKey3] = value[subKey1][subKey2][subKey3]
                            else:
                                self.options[name][1][subKey1][subKey2] = value[subKey1][subKey2]
                    else:
                        # no need to set self.options[name][0] since it has the right type
                        self.options[name][1][subKey1] = value[subKey1]
            else:
                # It is not dict, just set
                # no need to set self.options[name][0] since it has the right type
                self.options[name][1] = value
        else:
            raise Error(
                "Datatype for Option %-35s was not valid \n "
                "Expected data type is %-47s \n "
                "Received data type is %-47s" % (name, self.defaultOptions[name][0], type(value))
            )

    def _initOption(self, name, value):
        """
        Set a value to options. This function will be used only for initializing the options internally.
        Do NOT call this function from the run script!

        Parameters
        ----------
        name : str
           Name of option to set. Not case sensitive
        value : varies
           Value to set. Type is checked for consistency.
        """

        try:
            self.defaultOptions[name]
        except KeyError:
            Error("Option '%-30s' is not a valid %s option." % (name, self.name))

        # Make sure we are not trying to change an immutable option if
        # we are not allowed to.
        if name in self.imOptions:
            raise Error("Option '%-35s' cannot be modified after the solver " "is created." % name)

        # Now we know the option exists, lets check if the type is ok:
        if isinstance(value, self.defaultOptions[name][0]):
            # the type matches, now we need to check if the 'value' is of dict type, if yes, we only
            # replace the subKey values of 'value', instead of overiding all the subKey values
            if isinstance(value, dict):
                for subKey in value:
                    # no need to set self.options[name][0] since it has the right type
                    if name == "rhoJST" and subKey in ("unsteady", "jst_coeffs", "NewtonKrylov", "stateBounds"):
                        # Keep defaults when a case overrides individual coefficients or solver controls.
                        self.options[name][1][subKey].update(value[subKey])
                    else:
                        self.options[name][1][subKey] = value[subKey]
            else:
                # It is not dict, just set
                # no need to set self.options[name][0] since it has the right type
                self.options[name][1] = value
        else:
            raise Error(
                "Datatype for Option %-35s was not valid \n "
                "Expected data type is %-47s \n "
                "Received data type is %-47s" % (name, self.defaultOptions[name][0], type(value))
            )

    def getNRegressionParameters(self, modelName):
        """
        Get the number of regression model parameters
        """
        nParameters = self.solver.getNRegressionParameters(modelName.encode())
        return nParameters

    def getOption(self, name):
        """
        Get a value from options

        Parameters
        ----------
        name : str
           Name of option to get. Not case sensitive

        Returns
        -------
        value : varies
           Return the value of the option.
        """

        if name in self.defaultOptions:
            return self.options[name][1]
        else:
            raise Error("%s is not a valid option name." % name)

    def updateDAOption(self):
        """
        Update the allOptions_ in DAOption based on the latest self.options in
        pyDAFoam. This will pass the changes of self.options from pyDAFoam
        to DASolvers. NOTE: need to call this function after calling
        self.initSolver
        """

        if self.solverInitialized == 0:
            raise Error("self._initSolver not called!")

        self.solver.updateDAOption(self.options)

        if self.getOption("useAD")["mode"] in ["forward", "reverse"]:
            self.solverAD.updateDAOption(self.options)

    def getNLocalAdjointStates(self):
        """
        Get number of local adjoint states
        """
        return self.solver.getNLocalAdjointStates()

    def getNLocalPoints(self):
        """
        Get number of local points
        """
        return self.solver.getNLocalPoints()

    def getStates(self):
        """
        Return the adjoint state array owns by this processor
        """

        nLocalStateSize = self.solver.getNLocalAdjointStates()
        states = np.zeros(nLocalStateSize, self.dtype)
        self.solver.getOFFields(states)

        return states

    def setStates(self, states):
        """
        Set the state to the OpenFOAM field
        """

        self.solver.updateOFFields(states)
        self.solverAD.updateOFFields(states)

        return

    def setVolCoords(self, vol_coords):
        """
        Set the vol_coords to the OpenFOAM field
        """

        self.solver.updateOFMesh(vol_coords)
        self.solverAD.updateOFMesh(vol_coords)

        return

    def getResiduals(self):
        """
        Return the residual array owns by this processor
        """
        nLocalStateSize = self.solver.getNLocalAdjointStates()
        residuals = np.zeros(nLocalStateSize, self.dtype)

        self.solver.getResiduals(residuals)

        return residuals

    def arrayVal2Vec(self, array1, vec):
        """
        Assign the values from array1 to vec
        """

        size = len(array1)

        Istart, Iend = vec.getOwnershipRange()

        if (Iend - Istart) != size:
            raise Error("array and vec's sizes are not consistent")

        for i in range(Istart, Iend):
            iRel = i - Istart
            vec[i] = array1[iRel]

        vec.assemblyBegin()
        vec.assemblyEnd()

    def vecVal2Array(self, vec, array1):
        """
        Assign the values from vec to array1
        """

        size = len(array1)

        Istart, Iend = vec.getOwnershipRange()

        if (Iend - Istart) != size:
            raise Error("array and vec's sizes are not consistent")

        for i in range(Istart, Iend):
            iRel = i - Istart
            array1[iRel] = vec[i]

    def vec2Array(self, vec):
        """
        Convert a Petsc vector to numpy array
        """

        Istart, Iend = vec.getOwnershipRange()
        size = Iend - Istart
        array1 = np.zeros(size, self.dtype)
        for i in range(Istart, Iend):
            iRel = i - Istart
            array1[iRel] = vec[i]
        return array1

    def array2Vec(self, array1):
        """
        Convert a numpy array to Petsc vector
        """
        size = len(array1)

        vec = PETSc.Vec().create(PETSc.COMM_WORLD)
        vec.setSizes((size, PETSc.DECIDE), bsize=1)
        vec.setFromOptions()
        vec.zeroEntries()

        Istart, Iend = vec.getOwnershipRange()
        for i in range(Istart, Iend):
            iRel = i - Istart
            vec[i] = array1[iRel]

        vec.assemblyBegin()
        vec.assemblyEnd()

        return vec

    def _getImmutableOptions(self):
        """
        We define the list of options that *cannot* be changed after the
        object is created. pyDAFoam will raise an error if a user tries to
        change these. The strings for these options are placed in a set
        """

        return ()

    def _writeDecomposeParDict(self):
        """
        Write system/decomposeParDict
        """
        if self.comm.rank == 0:
            # Open the options file for writing

            workingDirectory = os.getcwd()
            sysDir = "system"
            varDir = os.path.join(workingDirectory, sysDir)
            fileName = "decomposeParDict"
            fileLoc = os.path.join(varDir, fileName)
            f = open(fileLoc, "w")
            # write header
            self._writeOpenFoamHeader(f, "dictionary", sysDir, fileName)
            # write content
            decomDict = self.getOption("decomposeParDict")
            n = decomDict["simpleCoeffs"]["n"]
            f.write("numberOfSubdomains     %d;\n" % self.nProcs)
            f.write("\n")
            f.write("method                 %s;\n" % decomDict["method"])
            f.write("\n")
            f.write("kahipCoeffs \n")
            f.write("{ \n")
            f.write("    config                  %s;\n" % decomDict["kahipCoeffs"]["config"])
            f.write("    imbalance              %g;\n" % decomDict["kahipCoeffs"]["imbalance"])
            f.write("} \n")
            f.write("simpleCoeffs \n")
            f.write("{ \n")
            f.write("    n                  (%d %d %d);\n" % (n[0], n[1], n[2]))
            f.write("    delta              %g;\n" % decomDict["simpleCoeffs"]["delta"])
            f.write("} \n")
            f.write("\n")
            f.write("distributed            false;\n")
            f.write("\n")
            f.write("roots();\n")
            if len(decomDict["preservePatches"]) == 1 and decomDict["preservePatches"][0] == "None":
                pass
            else:
                f.write("\n")
                f.write("constraints\n")
                f.write("{\n")
                f.write("    preservePatches\n")
                f.write("    {\n")
                f.write("        type        preservePatches;\n")
                f.write("        patches     (")
                for pPatch in decomDict["preservePatches"]:
                    f.write("%s " % pPatch)
                f.write(");\n")
                f.write("    }\n")
                f.write("}\n")
            if decomDict["singleProcessorFaceSets"][0] != "None":
                f.write("singleProcessorFaceSets  (")
                for pPatch in decomDict["singleProcessorFaceSets"]:
                    f.write(" (%s -1) " % pPatch)
                f.write(");\n")
            f.write("\n")
            f.write("// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n")

            f.close()
        self.comm.Barrier()

    def _writeOpenFoamHeader(self, f, className, location, objectName):
        """
        Write OpenFOAM header file
        """

        f.write("/*--------------------------------*- C++ -*---------------------------------*\ \n")
        f.write("| ========                 |                                                 | \n")
        f.write("| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           | \n")
        f.write("|  \\    /   O peration     | Version:  v1812                                 | \n")
        f.write("|   \\  /    A nd           | Web:      www.OpenFOAM.com                      | \n")
        f.write("|    \\/     M anipulation  |                                                 | \n")
        f.write("\*--------------------------------------------------------------------------*/ \n")
        f.write("FoamFile\n")
        f.write("{\n")
        f.write("    version     2.0;\n")
        f.write("    format      ascii;\n")
        f.write("    class       %s;\n" % className)
        f.write('    location    "%s";\n' % location)
        f.write("    object      %s;\n" % objectName)
        f.write("}\n")
        f.write("// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n")
        f.write("\n")


class Error(Exception):
    """
    Format the error message in a box to make it clear this
    was a expliclty raised exception.
    """

    def __init__(self, message):
        msg = "\n+" + "-" * 78 + "+" + "\n" + "| pyDAFoam Error: "
        i = 19
        for word in message.split():
            if len(word) + i + 1 > 78:  # Finish line and start new one
                msg += " " * (78 - i) + "|\n| " + word + " "
                i = 1 + len(word) + 1
            else:
                msg += word + " "
                i += len(word) + 1
        msg += " " * (78 - i) + "|\n" + "+" + "-" * 78 + "+" + "\n"
        print(msg, flush=True)
        Exception.__init__(self)

        return


class Info(object):
    """
    Print information and flush to screen for parallel cases
    """

    def __init__(self, message):
        if MPI.COMM_WORLD.rank == 0:
            print(message, flush=True)
        MPI.COMM_WORLD.Barrier()


class TensorFlowHelper:
    """
    TensorFlow helper class.
    NOTE: this is a static class because the callback function
    does not accept non-static class members (seg fault)
    """

    options = {}

    model = {}

    modelName = None

    predictBatchSize = {}

    nInputs = {}

    tf = None

    @staticmethod
    def _get_tf():
        """
        Import tensorflow only when the tensorflow option is active.
        """
        if TensorFlowHelper.tf is None:
            try:
                import tensorflow as tf
            except ImportError as err:
                raise ImportError("TensorFlow is required when the 'tensorflow' option is active.") from err
            TensorFlowHelper.tf = tf

        return TensorFlowHelper.tf

    @staticmethod
    def initialize():
        """
        Initialize parameters and load models
        """
        Info("Initializing the TensorFlowHelper")
        tf = TensorFlowHelper._get_tf()
        for key in list(TensorFlowHelper.options.keys()):
            if key != "active":
                modelName = key
                TensorFlowHelper.predictBatchSize[modelName] = TensorFlowHelper.options[modelName]["predictBatchSize"]
                TensorFlowHelper.nInputs[modelName] = TensorFlowHelper.options[modelName]["nInputs"]
                TensorFlowHelper.model[modelName] = tf.keras.models.load_model(modelName, safe_mode=False)

    @staticmethod
    def setModelName(modelName):
        """
        Set the model name from the C++ to Python layer
        """
        TensorFlowHelper.modelName = modelName.decode()

    @staticmethod
    def predict(inputs, n, outputs, m):
        """
        Calculate the outputs based on the inputs using the saved model
        """

        modelName = TensorFlowHelper.modelName
        nInputs = TensorFlowHelper.nInputs[modelName]

        inputs_tf = np.reshape(inputs, (-1, nInputs))
        batchSize = TensorFlowHelper.predictBatchSize[modelName]
        outputs_tf = TensorFlowHelper.model[modelName].predict(inputs_tf, verbose=False, batch_size=batchSize)

        for i in range(m):
            outputs[i] = outputs_tf[i, 0]

    @staticmethod
    def calcJacVecProd(inputs, inputs_b, n, outputs, outputs_b, m):
        """
        Calculate the gradients of the outputs wrt the inputs
        """

        tf = TensorFlowHelper._get_tf()
        modelName = TensorFlowHelper.modelName
        nInputs = TensorFlowHelper.nInputs[modelName]

        inputs_tf = np.reshape(inputs, (-1, nInputs))
        inputs_tf_var = tf.Variable(inputs_tf, dtype=tf.float32)

        with tf.GradientTape() as tape:
            outputs_tf = TensorFlowHelper.model[modelName](inputs_tf_var)

        gradients_tf = tape.gradient(outputs_tf, inputs_tf_var)

        for i in range(gradients_tf.shape[0]):
            for j in range(gradients_tf.shape[1]):
                idx = i * gradients_tf.shape[1] + j
                inputs_b[idx] = gradients_tf.numpy()[i, j] * outputs_b[i]


class surrogateOptimization(object):
    """
    INFO:
    -----
    This is a class to handle surrogate based optimization (SBO) in DAFoam. SBO is currently supported for constrained optimization and uses the
    Efficient Global Optimization algorithm. To run this optimization, import this class to a separate python file in a DAFoam case and pass in
    the surrogateOptions dictionary and openMDAO model to surrogateOptimization:

                    surrogateOptimization(surrogateOptions , om_prob)

    The surrogateOptions dictionary is a list of optimization parameters to use for fine tuning the surrogate modeling and optimization. For the
    full list of options:

                    surrogateOptions = {
                        "criterion"  : criterion for next evaluation point determination -> "EI", "SBO", "LCB"
                        "iters"      : num iterations to optimize objective function -----> int
                        "numDOE"     : num DOE points to use -----------------------------> int
                        "seed"       : seed value to replicate results -------------------> int
                        "dvNames"    : names of design variables -------------------------> ["dv1 name" , "dv2 name" , . . .]
                        "dvBounds"   : bounds on each design variable --------------------> [[L1 , U1] , [L2 , U2] , . . .]
                        "dvSizes"    : design variable sizes (ex. num of FFDs) -----------> [size1 , size2 , . . .]
                        "objFunc"    : name of objective function ------------------------> str
                        "maxObj"     : maximize objective function (if True) -------------> bool
                        "cons"       : array of constrained om_prob values ---------------> ['con1 value' , 'con2 value' , . . .]
                        "conWeights" : array of scalar values for constraint penalties ---> float
                        "consEqs"    : array of constraint equations ---------------------> ["eq1(x)" , "eq2(x)" , . . .]
                        "maxIter"    : maximum number of iterations ----------------------> int
                        "nStart"     : number of start points ----------------------------> int
                        "nParallel"  : parallel samples for q-EI criterion ---------------> int
                        "qEI"        : how to maximize q-EI ------------------------------> "KB" , "KBLB" , "KBUB" , "KBRand" , "CLmin"
                        "xdoe"       : array of initial DOE points -----------------------> [X1 , X2 , . . .]
                        "ydoe"       : array of initial DOE point outputs ----------------> [Y1 , Y2 , . . .]
                        "verbose"    : print extra information during run time -----------> bool
                        "tunneling"  : penalize points which have already been evaluated -> bool
                        "reInterp"   : reinterpolate variance for training points --------> bool
                        "evaluator"  : object to modify how the obj func is evaluated ----> object
                        "surrogate"  : which surrogate model to use ----------------------> "KRG" , "KPLS" , "KPLSK" , "GEKPLS" , "MGP" , "GPX"
                    }

    NOTES ON IMPLEMENTATION:
    ------------------------
    1.) "designVars", "dvNames", "dvBounds", and "dvSizes" must have the design variable information listed in the same order
    2.) "cons", "conWeight", and "consEqs" must have the constraint function information listed in the same order
    3.) all constraint equations in "consEqs" must be equations of variable x
    4.) provide either "xdoe" or "numDOE". "numDOE" uses a RNG to get the initial DOE points, xdoe is for specifying the initial xdoe points (xdoe may be coupled with ydoe)
    5.) The required fields are: "dvNames", "dvBounds", "dvSizes", "objFunc", and DOE points ("numDOE" or "xdoe" however "ydoe" is optional but can only be paired with "ydoe")
    6.) Supported constraint types are: equality (x = a), and inequality (a <= x, x <= a, a <= x <= b)
    """

    _smt_modules = None

    def __init__(self, options, om_prob, comm=None):

        # set defaults
        defaultOptions = {
            ## The criterion used to terminate the optimization problem. The default option is to use
            ## the 'expected improvement' (EI) scheme. When the the EI is less than a specified threshold
            ## the optimization terminates. Other options are 'surrogate based optimization' (SBO),
            ## and 'lower confidence bound' (LCB). SBO directly uses the prediction of the surrogate model
            ## and LCB uses the 99% confidence interval.
            "criterion": "EI",
            ## The number of iterations for the optimization problem. Increase this to converge better on the
            ## optimal point (will increase run time if increasing).
            "iters": 5,
            ## The number of 'design of experiment' (DOE) points to use. This is the number of sampling points
            ## to use for initially creating the surrogate model. More points will help find the optimal point
            ## but increase the run time.
            "numDOE": None,
            ## The DOE points (numDOE) are generated via an RNG. Results are only guaranteed to be reproducible
            ## if a seed value is set. Here the default option is 45.
            "seed": 45,
            ## Assign names to design variables.
            "dvNames": [],
            ## Assign design variable bounds.
            "dvBounds": [],
            ## Array of design variable sizes.
            "dvSizes": [],
            ## Assign an objective function from runScript.
            "objFunc": "",
            ## Whether to maximize the objective function (default is to minimize)
            "maxObj": False,
            ## Assign constrained values if doing a constrained optimization.
            "cons": None,
            ## A quadratic penalty method is implemented for constrained optimization
            ## with a scalar value ('conWeights'). The quadratic penalty method is then
            ## conWeight * constraint(x)**2. All constraints must be a function of
            ## variable x.
            "conWeights": None,
            ## The constraint equations to use in the problem. As an example, to constrain
            ## lift, Cl = 0.5, the constraint would be formatted as:
            ##
            ##                 Cl = 0.5 -> Cl - 0.5 = 0 -> x - 0.5 = 0
            ##                 then -> "consEqs": ["x - 0.5"]
            "consEqs": None,
            ## Maximum number of internal optimizations.
            "maxIter": 20,
            ## Number of optimization start points.
            "nStart": 20,
            ## Number of parallel samples for q-EI criterion.
            "nParallel": 1,
            ## q-EI maximization strategy.
            "qEI": "KBLB",
            ## Initial DOE points to use (if not wanting to use numDOE which generates the doe points using a RNG).
            "xdoe": None,
            ## Initial DOE outputs to use for intial DOE inputs.
            "ydoe": None,
            ## Wether to print additional computation information during the execution.
            "verbose": False,
            ## Whether to enable the penalization of points that have been already evaluated in the EI criterion.
            "tunneling": False,
            ## Whether to reinterpolate the variance for the training points.
            "reInterp": False,
            ## Object used to run objective function for multiple points.
            "evaluator": None,
            ## Kriging-based surrogate model to use.
            "surrogate": "KRG",
        }
        self.options = {**defaultOptions, **options}
        self.om_prob = om_prob
        self.comm = MPI.COMM_WORLD

        # set options
        self.dvNames = self.options["dvNames"]
        self.dvSizes = self.options["dvSizes"]
        self.numDVs = len(self.dvNames)

        # gather inputs if constrained optiimization
        if self.options["cons"] != None:
            self.constrainedOpt = True
            self.consEqs = self.options["consEqs"]
            self.cons = self.options["cons"]
            self.numCons = len(self.cons)
            self.conWeights = self.options["conWeights"]
        else:
            self.constrainedOpt = False

        # run optimization
        self.run_optimization()

    @staticmethod
    def _get_smt_modules():
        """
        Import SMT only when surrogate optimization is used.
        """
        if surrogateOptimization._smt_modules is None:
            try:
                from smt.applications import EGO
                from smt.design_space import DesignSpace
                from smt.surrogate_models import KRG, KPLS, KPLSK, GEKPLS, MGP, GPX
            except ImportError as err:
                raise ImportError("SMT is required when surrogateOptimization is used.") from err

            surrogateOptimization._smt_modules = {
                "EGO": EGO,
                "DesignSpace": DesignSpace,
                "KRG": KRG,
                "KPLS": KPLS,
                "KPLSK": KPLSK,
                "GEKPLS": GEKPLS,
                "MGP": MGP,
                "GPX": GPX,
            }

        return surrogateOptimization._smt_modules

    def run_optimization(self):
        """
        Coordinate the optimization between rank 0 (master) and all ranks (workers) for parallel runs
        """

        if self.comm.rank == 0:

            # set counter for DOE points
            self.DOEidx = 0

            # run opt for rank 0
            self.EGO()

            # broadcast None to other ranks
            self.comm.bcast(None, root=0)

        else:

            # worker ranks wait
            while True:
                x_i = self.comm.bcast(None, root=0)
                if x_i is None:

                    # recieve stop signal
                    break

                # worker ranks participate in CFD
                self.setDesignPoint(x_i)
                self.om_prob.run_model()

    def obj_val(self, x):
        """
        Calculate objective function and get constraint function values
        """

        # get number of points
        self.length = int(x.shape[0])
        self.objFunc = np.zeros(self.length)

        for i in range(self.length):

            # rank 0 broadcasts the design point to all ranks
            x_i = self.comm.bcast(x[i], root=0)

            # all ranks update design variables and run CFD
            self.setDesignPoint(x_i)

            if self.comm.rank == 0:

                # tick up counter
                self.DOEidx += 1

                # print header
                print("----------------------------------")
                print("Running analysis on DOE point:", self.DOEidx)
                print("----------------------------------")

            # run CFD
            self.om_prob.run_model()

            # only rank 0 processes results
            if self.comm.rank == 0:
                if self.options["maxObj"]:
                    self.objFunc[i] = -1 * self.om_prob.get_val(self.options["objFunc"])
                if not self.options["maxObj"]:
                    self.objFunc[i] = self.om_prob.get_val(self.options["objFunc"])

                if self.constrainedOpt:
                    self.conViolation = np.zeros(self.numCons)
                    for k in range(self.numCons):
                        self.conViolation[k] = self.evalConstraint(self.consEqs[k], self.om_prob.get_val(self.cons[k]))
                        self.objFunc[i] += self.conWeights[k] * self.conViolation[k] ** 2.0

                self.returnDesignPointInfo(x_i, self.DOEidx)

        return self.objFunc.reshape((-1, 1))

    def EGO(self):
        """
        Run the EGO optimization and return optimum point to user
        """
        smt_modules = surrogateOptimization._get_smt_modules()

        # initialize design space
        design_space = smt_modules["DesignSpace"](self.options["dvBounds"])

        # get which surrogate model to use
        surrogateModels = {
            "KRG": smt_modules["KRG"],
            "KPLS": smt_modules["KPLS"],
            "KPLSK": smt_modules["KPLSK"],
            "GEKPLS": smt_modules["GEKPLS"],
            "MGP": smt_modules["MGP"],
            "GPX": smt_modules["GPX"],
        }

        smChoice = surrogateModels.get(self.options["surrogate"])
        surrogateModel = smChoice(design_space=design_space, print_global=False)

        # some options cannot coexist, such as "numDOE" and "xdoe". To simplify the implementation,
        # we gather defaults and append with optional inputs to build the EGO parameters
        ego_kwargs = {
            "n_iter": self.options["iters"],
            "criterion": self.options["criterion"],
            "surrogate": surrogateModel,
            "seed": self.options["seed"],
            "n_max_optim": self.options["maxIter"],
            "n_start": self.options["nStart"],
            "n_parallel": self.options["nParallel"],
            "qEI": self.options["qEI"],
            "verbose": self.options["verbose"],
            "enable_tunneling": self.options["tunneling"],
            "is_ri": self.options["reInterp"],
        }

        # now add optional inputs to ego_kwargs
        # add evaluator
        if self.options["evaluator"] != None:
            ego_kwargs["evaluator"] = self.options["evaluator"]

        # if xdoe is provided:
        if self.options["xdoe"] != None:
            ego_kwargs["xdoe"] = self.options["xdoe"]
            if self.options["ydoe"] != None:
                ego_kwargs["ydoe"] = self.options["ydoe"]

        # if numDOE is provided
        elif self.options["numDOE"] != None:
            ego_kwargs["n_doe"] = self.options["numDOE"]
        else:
            raise ValueError(
                'Input parameter(s) for DOE points is incorrect! Either use "numDOE" (int) or "xdoe" (numpy.ndarray)'
            )

        # Create EGO instance
        ego = smt_modules["EGO"](**ego_kwargs)

        # run EGO algorithm
        x_opt, _, _, _, _ = ego.optimize(fun=self.obj_val)

        print("---------------------------------------------------------")
        print("Optimization finished, running analysis on optimal point ")
        print("---------------------------------------------------------")

        # run primmal on optimal point for post-processing
        x_opt_bcast = self.comm.bcast(x_opt, root=0)
        self.setDesignPoint(x_opt_bcast)
        self.om_prob.run_model()

        # return opt design point info
        if self.constrainedOpt:
            self.conViolation = np.zeros(self.numCons)
            for k in range(self.numCons):
                self.conViolation[k] = self.evalConstraint(self.consEqs[k], self.om_prob.get_val(self.cons[k]))

        self.returnDesignPointInfo(x_opt, "opt")

    def parseConstraint(self, conEq, conValue):
        """
        Parse constraint functions and return largest violation from array of constrained values
        """

        # determine the largest violation
        # only min and max points of the value array need to be tested to find the largest violation
        points = [min(conValue), max(conValue)]

        violations = np.zeros(2)  # array to store solutions

        for i in range(2):
            violations[i] = self.evalConstraint(conEq, [points[i]])

        # return point with largest violation
        return max(violations.min(), violations.max(), key=abs)

    def evalConstraint(self, conEq, conValue):
        """
        Compute constraint function value
        """

        # OpenMDAO by default returns a numpy array. It is easier
        # to work with a list in this function
        if isinstance(conValue, np.ndarray):
            conValue = conValue.tolist()

        # evaluate constraint
        # some constraints main contain an array of data points. Here,
        # the penalty is based on the largest violation
        if len(conValue) == 1:
            conEvaluated = eval(conEq, {"__builtins__": {}}, {"x": conValue[0]})
        else:
            conEvaluated = self.parseConstraint(conEq, conValue)

        if isinstance(conEvaluated, bool):
            if conEvaluated:  # if true, constraint is satisfied so return zero penalty
                return 0.0

            elif not conEvaluated:  # if false, constraint is violated so return non-zero penalty

                # parse constraint
                parsedConEq = conEq.split()

                # there are two types of inequality constraints handled:
                # constraint of the form x <= b (equivalently, b <= x)
                # or a <= x <= b. The former has length 3, the ladder
                # has length 5
                if len(parsedConEq) == 3:
                    return eval(parsedConEq[0] + "-" + parsedConEq[-1], {"__builtins__": {}}, {"x": conValue[0]})

                if len(parsedConEq) == 5:
                    # this constraint is in the form a <= x <= b. This needs to be split into two
                    # constraints: a <= x and x <= b.
                    # Let a <= x be the LHScon, and x <= b be the RHScon. Only one can be violated at a time,
                    # so the penalty is based on which (LHScon or RHScon) is violated.
                    LHScon = eval(
                        parsedConEq[0] + parsedConEq[1] + parsedConEq[2], {"__builtins__": {}}, {"x": conValue[0]}
                    )
                    RHScon = eval(
                        parsedConEq[2] + parsedConEq[3] + parsedConEq[4], {"__builtins__": {}}, {"x": conValue[0]}
                    )

                    # find which is violated and return penalty
                    if not LHScon:
                        # LHScon is violated
                        return eval(parsedConEq[0] + "-" + parsedConEq[2], {"__builtins__": {}}, {"x": conValue[0]})
                    elif not RHScon:
                        # RHScon is violated
                        return eval(parsedConEq[2] + "-" + parsedConEq[-1], {"__builtins__": {}}, {"x": conValue[0]})

        elif not isinstance(conEvaluated, bool):
            return conEvaluated

    def setDesignPoint(self, x):
        """
        Assign DV values to OpenMDAO model
        """
        start = 0
        for j in range(self.numDVs):
            self.om_prob.set_val(self.dvNames[j], x[start : start + self.dvSizes[j]])
            start += self.dvSizes[j]

    def returnDesignPointInfo(self, x, DOEidx):
        """
        Return information about current point to user
        """
        print("----------------------------------")
        print("Analysis results of DOE point:", DOEidx)
        print("----------------------------------")

        # return objective function value
        print("Objective function:")
        print("-------------------")
        print(self.options["objFunc"], "=", self.om_prob.get_val(self.options["objFunc"])[0])
        print("\n")

        # return design variables
        print("Design variables:")
        print("-----------------")
        start = 0
        for j in range(self.numDVs):
            print(self.dvNames[j], "=", x[start : start + self.dvSizes[j]])
            start += self.dvSizes[j]
        print("\n")

        # return constraint values/info
        if self.constrainedOpt:
            print("Constraint values:")
            print("------------------")
            for k in range(self.numCons):
                print(self.cons[k], "=", self.om_prob.get_val(self.cons[k]))

            print("\n")
            print("Maximum constraint violation:")
            print("-----------------------------")
            for k in range(self.numCons):
                print(self.cons[k], ":", self.conViolation[k])

        print("\n")
