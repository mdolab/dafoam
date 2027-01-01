#!/usr/bin/env python
"""

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

    Description:
        Time-spectral method for periodic flows on moving meshes with DARhoJSTFoam.

        DAFoamTimeSpectral is an OpenMDAO group. Each of its N time instances is a steady flow on a
        fixed mesh. The instances are coupled only through the time-spectral matrix D, and OpenMDAO
        converges them with accelerated block Gauss-Seidel sweeps, for the flow and the coupled adjoint:

            motion              x_n, v_n: mesh points and their velocities from the design mesh
            cycle               Anderson-accelerated block Gauss-Seidel, and GMRES for the adjoint
              source_n          S_n = sum_m D_nm*Q_m, from the latest conserved outputs
              instance_n
                flow            solves R(W_n, x_n, v_n) + S_n = 0
                outputs         Q_n = V_n*(1, W_n) and the functions of the instance
            average             cycle-averaged functions

        All the instances share one PYDAFOAM object. It holds the data of one instance at a time, so a
        component loads its instance before it uses the solver.
"""

import numpy as np
from petsc4py import PETSc
from openmdao.api import Group, ImplicitComponent, ExplicitComponent, IndepVarComp
from openmdao.api import NonlinearBlockGS, LinearBlockGS, PETScKrylov, AnalysisError
from idwarp import USMesh
from ..pyDAFoam import PYDAFOAM
from .mphys_dafoam import DAFoamWarper, cd, _get_mphys_dafoam_var_name

# instance data: OpenMDAO name -> DAInput type. The order is the order of loading
INPUTS = {"x": "volCoord", "v": "meshVelocity", "source": "timeSource"}


def timeSpectralMatrix(nInstances, period):
    """
    Return the matrix D of the spectral time derivative, df/dt at instance n = sum_m D[n, m]*f_m.
    The instances are at t_n = n*period/nInstances. nInstances must be odd.

    Example: D = timeSpectralMatrix(3, 0.1)
    """
    if nInstances % 2 == 0:
        raise ValueError("The time-spectral method needs an odd number of instances")
    k = np.subtract.outer(np.arange(nInstances), np.arange(nInstances))
    sine = np.sin(np.pi * k / nInstances)
    return np.divide(np.pi / period * (-1.0) ** k, sine, out=np.zeros(k.shape), where=k != 0)


def loadInstance(DASolver, data, states):
    """Load the instance data (a dict with some keys of INPUTS) and the states into the DAFoam solvers"""
    solvers = [DASolver.solver]
    if DASolver.getOption("useAD")["mode"] == "reverse":
        solvers.append(DASolver.solverAD)
    for solver in solvers:
        for name, inputType in INPUTS.items():
            if name in data:
                array = np.array(data[name])
                solver.setSolverInput(name, inputType, array.size, array, np.zeros(array.size))
        solver.updateOFFields(np.array(states))


class AndersonBlockGS(NonlinearBlockGS):
    """
    Block Gauss-Seidel with Anderson acceleration for the time instances.

    Plain sweeps diverge if the flow has weakly damped modes near the motion frequency, e.g., acoustic waves
    reflected by a far field with a fixed pressure. Anderson acceleration combines the last sweeps such that the
    change of the conserved outputs is minimized, similar to GMRES for a linear problem.

    The norm is the root mean square of the relative change of rho, rhoU, rhoE, and the turbulence variables
    over one sweep, weighted by the cell volume. It is compared with the atol option.
    """

    SOLVER = "NL: Anderson NLBGS"

    def _declare_options(self):
        super()._declare_options()
        self.options.declare("depth", 10, desc="max number of the previous sweeps to combine")
        self.options.declare("width", desc="number of the conserved outputs per cell, including the volume")

    def _iter_initialize(self):
        self._history = []
        return 1.0, 1.0

    def _run_apply(self):
        # the norm is computed in _single_iteration
        pass

    def _iter_get_norm(self):
        return self._norm

    def _weights(self, outputs):
        """Return the weights of the norm: nonzero only for the conserved outputs of the instances"""
        comm = self._system().comm
        weights = np.zeros(outputs.asarray().size)
        for name in outputs._abs_iter():
            if name.split(".")[-1].startswith("conserved_"):
                start, stop = outputs.get_range(name)
                Q = outputs.asarray()[start:stop].reshape((-1, self.options["width"]))
                V = Q[:, 0]
                # volume-averaged squares of the conservative variables. All the momentum components use |rhoU|
                ref = comm.allreduce(np.sum(Q[:, 1:] ** 2 / V[:, None], axis=0)) / comm.allreduce(np.sum(V))
                ref[1:4] = np.sum(ref[1:4])
                w = np.zeros(Q.shape)
                w[:, 1:] = 1.0 / np.sqrt(V[:, None] * comm.allreduce(np.sum(V)) * ref)
                weights[start:stop] = w.flatten()
        return weights

    def _single_iteration(self):
        system = self._system()
        outputs = system._outputs
        old = outputs.asarray(copy=True)
        self._solver_info.append_subsolver()
        self._gs_iter()
        self._solver_info.pop()
        new = outputs.asarray(copy=True)
        if not self._history:
            self._w = self._weights(outputs)
        change = self._w * (new - old)
        self._norm = np.sqrt(system.comm.allreduce(change @ change))
        if self._norm <= self.options["atol"]:
            return
        self._history = self._history[-self.options["depth"] :] + [(change, new)]
        if len(self._history) > 1:
            # new outputs = new - sum_i c_i*(new - new_i), where c minimizes |change - sum_i c_i*(change - change_i)|
            dChange = np.array([change - h[0] for h in self._history[:-1]])
            A, b = system.comm.allreduce(dChange @ dChange.T), system.comm.allreduce(dChange @ change)
            scale = 1.0 / np.sqrt(np.diag(A))
            c = scale * np.linalg.lstsq(A * np.outer(scale, scale), b * scale, rcond=1e-12)[0]
            outputs.set_val(new - sum(ci * (new - h[1]) for ci, h in zip(c, self._history[:-1])))


class DAFoamPitchMotion(ExplicitComponent):
    """
    Mesh points x_n and velocities v_n of all the instances for a sinusoidal pitching motion about the z axis.
    The mesh rotates rigidly by -amplitude*sin(2*pi*t/period) (nose up is positive) within radii[0] of
    the center. The rotation fades to zero at radii[1].
    """

    def initialize(self):
        self.options.declare("nInstances")
        self.options.declare("period")
        self.options.declare("center")
        self.options.declare("radii")
        self.options.declare("amplitude", desc="initial value of the amplitude input in radians")
        self.options.declare("points", desc="local points of the design mesh")
        self.options.declare("pointsName")

    def setup(self):
        N = self.options["nInstances"]
        self.D = timeSpectralMatrix(N, self.options["period"])
        self.sines = np.sin(2.0 * np.pi * np.arange(N) / N)
        size = self.options["points"].size
        self.add_input(self.options["pointsName"], self.options["points"], distributed=True)
        self.add_input("amplitude", self.options["amplitude"])
        for n in range(N):
            self.add_output("x_%d" % n, shape=size, distributed=True)
            self.add_output("v_%d" % n, shape=size, distributed=True)

    def _geometry(self, inputs):
        """Return the in-plane position relative to the center, the blending, and its gradient"""
        d = inputs[self.options["pointsName"]].reshape((-1, 3))[:, :2] - self.options["center"][:2]
        r = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-16)
        r0, r1 = self.options["radii"]
        s = np.clip((r - r0) / (r1 - r0), 0.0, 1.0)
        return d, 1.0 - s * s * (3.0 - 2.0 * s), (-6.0 * s * (1.0 - s) / (r1 - r0) / r)[:, None] * d

    def compute(self, inputs, outputs):
        N = self.options["nInstances"]
        d, blend, _ = self._geometry(inputs)
        x = []
        for n in range(N):
            angle = -inputs["amplitude"][0] * self.sines[n] * blend
            c, s = np.cos(angle), np.sin(angle)
            points = inputs[self.options["pointsName"]].reshape((-1, 3)).copy()
            points[:, 0] = self.options["center"][0] + c * d[:, 0] - s * d[:, 1]
            points[:, 1] = self.options["center"][1] + s * d[:, 0] + c * d[:, 1]
            x.append(points.flatten())
        for n in range(N):
            outputs["x_%d" % n] = x[n]
            outputs["v_%d" % n] = sum(self.D[n, m] * x[m] for m in range(N))

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
        if mode == "fwd":
            raise NotImplementedError("DAFoamPitchMotion supports only the reverse mode")
        N = self.options["nInstances"]
        pointsName = self.options["pointsName"]
        d, blend, dBlend = self._geometry(inputs)
        for n in range(N):
            # v is linear in x: first collect all the seeds of x_n
            seed = np.zeros(d.shape[0] * 3)
            if "x_%d" % n in d_outputs:
                seed += d_outputs["x_%d" % n]
            for m in range(N):
                if "v_%d" % m in d_outputs:
                    seed += self.D[m, n] * d_outputs["v_%d" % m]
            seed = seed.reshape((-1, 3))
            amp = -inputs["amplitude"][0] * self.sines[n]
            c, s = np.cos(amp * blend), np.sin(amp * blend)
            # product of the seed and dx_n/d(angle)
            angleSeed = seed[:, 0] * (-s * d[:, 0] - c * d[:, 1]) + seed[:, 1] * (c * d[:, 0] - s * d[:, 1])
            if pointsName in d_inputs:
                product = seed.copy()
                product[:, 0] = c * seed[:, 0] + s * seed[:, 1]
                product[:, 1] = -s * seed[:, 0] + c * seed[:, 1]
                product[:, :2] += amp * angleSeed[:, None] * dBlend
                d_inputs[pointsName] += product.flatten()
            if "amplitude" in d_inputs:
                # the amplitude is the same on all the processors, the points are distributed
                d_inputs["amplitude"] += self.comm.allreduce(-self.sines[n] * np.sum(angleSeed * blend))


class DAFoamTimeSource(ExplicitComponent):
    """Time source of one instance: the row of the time-spectral matrix times the conserved outputs"""

    def initialize(self):
        self.options.declare("row")
        self.options.declare("size")

    def setup(self):
        for m in range(len(self.options["row"])):
            self.add_input("conserved_%d" % m, shape=self.options["size"], distributed=True)
        self.add_output("source", shape=self.options["size"], distributed=True)

    def compute(self, inputs, outputs):
        outputs["source"] = sum(self.options["row"][m] * inputs["conserved_%d" % m] for m in range(len(self.options["row"])))

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
        if mode == "fwd":
            raise NotImplementedError("DAFoamTimeSource supports only the reverse mode")
        for m in range(len(self.options["row"])):
            if "conserved_%d" % m in d_inputs:
                d_inputs["conserved_%d" % m] += self.options["row"][m] * d_outputs["source"]


class DAFoamInstanceFlow(ImplicitComponent):
    """Steady flow and adjoint solutions of one time instance with a prescribed mesh velocity and time source"""

    def initialize(self):
        self.options.declare("solver", recordable=False)
        self.options.declare("run_directory")

    def setup(self):
        self.DASolver = self.options["solver"]
        for name, inputType in INPUTS.items():
            size = self.DASolver.solver.getInputSize(name, inputType)
            self.add_input(name, shape=size, distributed=True)
        self.add_output("states", self.DASolver.getStates(), distributed=True)
        self.PC = None
        self.ksp = None

    def solve_nonlinear(self, inputs, outputs):
        DASolver = self.DASolver
        with cd(self.options["run_directory"]):
            loadInstance(DASolver, inputs, outputs["states"])
            if DASolver.solver.checkMesh() != 1:
                raise AnalysisError("Mesh quality error in %s" % self.pathname)
            DASolver()
            if DASolver.primalFail != 0:
                raise AnalysisError("Primal solution failed in %s" % self.pathname)
            outputs["states"] = DASolver.getStates()

    def linearize(self, inputs, outputs, residuals):
        # solve_linear does not get the inputs and outputs, so save them here
        self.data = {name: np.array(inputs[name]) for name in INPUTS}
        self.states = np.array(outputs["states"])
        # the preconditioner of this instance is computed in the first linear solution
        if self.ksp is not None:
            self.ksp.destroy()
            self.PC.destroy()
            self.ksp = None

    def apply_linear(self, inputs, outputs, d_inputs, d_outputs, d_residuals, mode):
        if mode == "fwd":
            raise NotImplementedError("DAFoamInstanceFlow supports only the reverse mode")
        seed = np.array(d_residuals["states"])
        if "states" not in d_residuals or self.comm.allreduce(float(seed @ seed)) == 0.0:
            return
        loadInstance(self.DASolver, inputs, outputs["states"])
        for name, inputType in {"states": "stateVar", **INPUTS}.items():
            value, product = (outputs, d_outputs) if name == "states" else (inputs, d_inputs)
            if name in product:
                array = np.zeros(seed.size if name == "states" else inputs[name].size)
                self.DASolver.solverAD.calcJacTVecProduct(
                    name, inputType, np.array(value[name]), "residual", "residual", seed, array
                )
                product[name] += array

    def solve_linear(self, d_outputs, d_residuals, mode):
        if mode == "fwd":
            raise NotImplementedError("DAFoamInstanceFlow supports only the reverse mode")
        DASolver = self.DASolver
        loadInstance(DASolver, self.data, self.states)
        if self.ksp is None:
            self.PC = PETSc.Mat().create(self.comm)
            DASolver.solver.calcdRdWT(1, self.PC)
            self.ksp = PETSc.KSP().create(self.comm)
            DASolver.solverAD.createMLRKSPMatrixFree(self.PC, self.ksp)
        rhs = DASolver.array2Vec(np.array(d_outputs["states"]))
        # start from the solution of the previous sweep if adjEqnOption-useNonZeroInitGuess is True
        psi = DASolver.array2Vec(np.array(d_residuals["states"]))
        if not DASolver.getOption("adjEqnOption")["useNonZeroInitGuess"]:
            psi.set(0.0)
        fail = DASolver.solverAD.solveLinearEqn(self.ksp, rhs, psi)
        d_residuals["states"] = DASolver.vec2Array(psi)
        if fail:
            raise AnalysisError("Adjoint solution failed in %s" % self.pathname)


class DAFoamInstanceOutputs(ExplicitComponent):
    """Conserved output and functions of one time instance"""

    def initialize(self):
        self.options.declare("solver", recordable=False)
        self.options.declare("instance")

    def setup(self):
        DASolver = self.options["solver"]
        self.conserved = "conserved_%d" % self.options["instance"]
        # the functions depend on the mesh velocity through the velocity of the moving walls
        for name in ["x", "v"]:
            self.add_input(name, shape=DASolver.solver.getInputSize(name, INPUTS[name]), distributed=True)
        self.add_input("states", shape=DASolver.getNLocalAdjointStates(), distributed=True)
        # the steady flow, needed by the first sweep
        conserved = np.zeros(DASolver.solver.getOutputSize("conserved", "conserved"))
        DASolver.solver.calcOutput("conserved", "conserved", conserved)
        self.add_output(self.conserved, conserved, distributed=True)
        for name in DASolver.getOption("function"):
            self.add_output(name, 0.0)

    def compute(self, inputs, outputs):
        DASolver = self.options["solver"]
        loadInstance(DASolver, inputs, inputs["states"])
        conserved = np.zeros(outputs[self.conserved].size)
        DASolver.solver.calcOutput("conserved", "conserved", conserved)
        outputs[self.conserved] = conserved
        for name in DASolver.getOption("function"):
            value = np.zeros(1)
            DASolver.solver.calcOutput(name, "function", value)
            outputs[name] = value
            if self.comm.rank == 0:
                print("Time instance %d: %s = %.12e" % (self.options["instance"], name, value[0]), flush=True)

    def compute_jacvec_product(self, inputs, d_inputs, d_outputs, mode):
        if mode == "fwd":
            raise NotImplementedError("DAFoamInstanceOutputs supports only the reverse mode")
        solverAD = self.options["solver"].solverAD
        loaded = False
        for output in d_outputs:
            seed = np.array(d_outputs[output])
            if self.comm.allreduce(float(seed @ seed)) == 0.0:
                continue
            if not loaded:
                loadInstance(self.options["solver"], inputs, inputs["states"])
                loaded = True
            outputType = "conserved" if output == self.conserved else "function"
            for name, inputType in (("states", "stateVar"), ("x", "volCoord"), ("v", "meshVelocity")):
                if name in d_inputs:
                    product = np.zeros(inputs[name].size)
                    solverAD.calcJacTVecProduct(
                        name, inputType, np.array(inputs[name]), output, outputType, seed, product
                    )
                    d_inputs[name] += product


class DAFoamCycleAverage(ExplicitComponent):
    """Average of each function over the time instances"""

    def initialize(self):
        self.options.declare("nInstances")
        self.options.declare("functions")

    def setup(self):
        N = self.options["nInstances"]
        for name in self.options["functions"]:
            self.add_output(name)
            for n in range(N):
                self.add_input("%s_%d" % (name, n))
                self.declare_partials(name, "%s_%d" % (name, n), val=1.0 / N)

    def compute(self, inputs, outputs):
        N = self.options["nInstances"]
        for name in self.options["functions"]:
            outputs[name] = sum(inputs["%s_%d" % (name, n)] for n in range(N)) / N


class DAFoamTimeSpectral(Group):
    """
    Time-spectral solution of a periodic pitching motion, see the description at the top of this file.

    The case needs DARhoJSTFoam with rhoJST-unsteady inactive, no constant/dynamicMeshDict, and the
    movingWallVelocity condition of U on the moving walls.

    Inputs: amplitude (rad), and the surface coordinates if mesh_options is set (shape design variables)
    Outputs: the cycle-averaged functions. The functions of instance n are cycle.instance_n.<name>

    Example:
        prob.model.add_subsystem("cruise", DAFoamTimeSpectral(
            solver_options=daOptions, nInstances=3, period=T,
            motion={"center": [0.25, 0.0, 0.0], "radii": [1.0, 10.0], "amplitude": 0.042}), promotes=["*"])
    """

    def initialize(self):
        self.options.declare("solver_options")
        self.options.declare("mesh_options", default=None)
        self.options.declare("run_directory", default="")
        self.options.declare("nInstances")
        self.options.declare("period")
        self.options.declare("motion")

    def setup(self):
        N = self.options["nInstances"]
        with cd(self.options["run_directory"]):
            self.DASolver = PYDAFOAM(options=self.options["solver_options"], comm=self.comm)
            if self.options["mesh_options"] is not None:
                self.DASolver.setMesh(USMesh(options=self.options["mesh_options"], comm=self.comm))
        DASolver = self.DASolver
        # All the instances start from the steady flow on the design mesh. Its initial residual is also the reference
        # of the relative tolerances of all the later solutions, so these tolerances are the same for every sweep
        with cd(self.options["run_directory"]):
            DASolver()
        if DASolver.primalFail != 0:
            raise AnalysisError("The steady solution that starts the time instances failed")
        if DASolver.getOption("useAD")["mode"] == "reverse":
            DASolver.solverAD.initializedRdWTMatrixFree()
        self.x_a0 = DASolver.getSurfaceCoordinates(DASolver.designSurfacesGroup).flatten(order="C")
        points = np.zeros(DASolver.getNLocalPoints() * 3)
        DASolver.solver.getOFMeshPoints(points)

        pointsName = _get_mphys_dafoam_var_name(DASolver.getOption("discipline"), "volCoord")
        if self.options["mesh_options"] is not None:
            self.add_subsystem("warper", DAFoamWarper(solver=DASolver), promotes=["*"])
        else:
            # no shape design variables
            self.add_subsystem("mesh", IndepVarComp(pointsName, points, distributed=True), promotes=["*"])
        self.add_subsystem(
            "motion",
            DAFoamPitchMotion(
                nInstances=N,
                period=self.options["period"],
                points=points,
                pointsName=pointsName,
                **self.options["motion"],
            ),
            promotes=[pointsName, "amplitude"],
        )

        # The sweeps lag the coupling of an instance to itself: D[n, n] = -beta adds beta*(V*W_n - Q_n) to the flow
        # residual, where Q_n is from the previous sweep. It damps the sweeps and vanishes at convergence.
        # It is scaled with the highest frequency resolved by the N instances.
        beta = np.pi * (N - 1) / self.options["period"]
        D = timeSpectralMatrix(N, self.options["period"]) - beta * np.eye(N)
        size = DASolver.solver.getOutputSize("conserved", "conserved")
        functions = list(DASolver.getOption("function"))
        cycle = self.add_subsystem("cycle", Group())
        # the conserved outputs have one more variable per cell (the volume) than the states
        width = size // (size - DASolver.getNLocalAdjointStates())
        cycle.nonlinear_solver = AndersonBlockGS(
            width=width, maxiter=50, rtol=1e-30, atol=1e-6, iprint=2, reraise_child_analysiserror=True
        )
        # one block Gauss-Seidel sweep is the preconditioner of GMRES
        cycle.linear_solver = PETScKrylov(maxiter=100, restart=100, rtol=1e-6, atol=1e-30, iprint=2)
        cycle.linear_solver.precon = LinearBlockGS(maxiter=1, iprint=-1)
        self.add_subsystem("average", DAFoamCycleAverage(nInstances=N, functions=functions), promotes=functions)
        for n in range(N):
            cycle.add_subsystem("source_%d" % n, DAFoamTimeSource(row=D[n], size=size))
            instance = cycle.add_subsystem("instance_%d" % n, Group())
            instance.add_subsystem(
                "flow", DAFoamInstanceFlow(solver=DASolver, run_directory=self.options["run_directory"]), promotes=["*"]
            )
            instance.add_subsystem("outputs", DAFoamInstanceOutputs(solver=DASolver, instance=n), promotes=["*"])
            self.connect("motion.x_%d" % n, "cycle.instance_%d.x" % n)
            self.connect("motion.v_%d" % n, "cycle.instance_%d.v" % n)
            for name in functions:
                self.connect("cycle.instance_%d.%s" % (n, name), "average.%s_%d" % (name, n))
            cycle.connect("source_%d.source" % n, "instance_%d.source" % n)
            for m in range(N):
                name = "conserved_%d" % m
                cycle.connect("instance_%d.%s" % (m, name), "source_%d.%s" % (n, name))

    def get_surface_mesh(self):
        """Return the local surface coordinates of the design mesh"""
        return self.x_a0
