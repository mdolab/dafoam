#!/usr/bin/env python
"""Adiabatic recovery in constant-viscosity plane Couette flow."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from dafoam import PYDAFOAM
from mpi4py import MPI
import numpy as np


def write(name, body, kind="dictionary"):
    p = Path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"FoamFile\n{{ version 2.0; format ascii; class {kind}; object {p.name}; }}\n" + body + "\n")


def prepare():
    speed, n, steps, temperature, pressure = 230.0, 8, 1200, 220.0, 25000.0
    write(
        "system/controlDict",
        f"""application rhoSimpleFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime {steps}; deltaT 1;
writeControl timeStep; writeInterval {steps}; writeFormat ascii; writePrecision 16;
writeCompression off; timeFormat general; timePrecision 8; runTimeModifiable false;
DebugSwitches {{SolverPerformance 0;}}""",
    )
    write(
        "system/blockMeshDict",
        """scale 0.0001;
vertices ((0 0 0)(1 0 0)(1 1 0)(0 1 0)(0 0 0.2)(1 0 0.2)(1 1 0.2)(0 1 0.2));
blocks (hex (0 1 2 3 4 5 6 7) (4 %d 1) simpleGrading (1 1 1));
boundary (
    cold {type wall; faces ((3 7 6 2));}
    insulated {type wall; faces ((0 1 5 4));}
    left {type cyclic; neighbourPatch right; faces ((0 4 7 3));}
    right {type cyclic; neighbourPatch left; faces ((1 2 6 5));}
    sides {type symmetry; faces ((0 3 2 1)(4 5 6 7));}
);
"""
        % n,
    )
    write(
        "system/fvSchemes",
        """ddtSchemes {default steadyState;}
gradSchemes {default Gauss linear;}
divSchemes {default Gauss linear; div(phi,U) Gauss upwind; div(phi,nuTilda) Gauss upwind;
div(phi,e) Gauss upwind; div(phi,Ekp) Gauss upwind; div(phi,h) Gauss upwind; div(phi,K) Gauss upwind;
div(phid,p) Gauss upwind; div(pc) Gauss upwind;}
laplacianSchemes {default Gauss linear corrected;}
interpolationSchemes {default linear;}
snGradSchemes {default corrected;}
fluxRequired {default no; p;}
wallDist {method meshWave;}""",
    )
    write(
        "system/fvSolution",
        """SIMPLE { nNonOrthogonalCorrectors 0; pRefCell 0; pRefValue %g; }
solvers { "(p|U|nuTilda|e|h).*" {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-14; relTol 0.001; maxIter 80;} }
relaxationFactors {fields {p 0.7; rho 1;} equations {U 0.85; nuTilda 0.8; e 1; h 1; p 1;} }"""
        % pressure,
    )
    write(
        "constant/turbulenceProperties",
        "simulationType RAS; RAS {RASModel SpalartAllmaras; turbulence on; printCoeffs off; Prt 0.85;}",
    )
    write(
        "constant/thermophysicalProperties",
        """thermoType { type hePsiThermo; mixture pureMixture; transport const; thermo hConst;
energy sensibleInternalEnergy; equationOfState perfectGas; specie specie; }
mixture { specie {molWeight 28.97;} thermodynamics {Cp 1005; Hf 0;} transport {mu 1.5e-5; Pr 0.7;} }""",
    )
    zero = "type zeroGradient;"

    def fixed(v):
        return f"type fixedValue; value uniform {v};"

    def fld(name, dim, value, lower, upper):
        write(
            "0/" + name,
            f"""dimensions [{dim} 0 0 0];
internalField {value};
boundaryField {{
    insulated {{ {lower} }}
    cold {{ {upper} }}
    left {{ type cyclic; }}
    right {{ type cyclic; }}
    sides {{ type symmetry; }}
}}""",
            "volVectorField" if name == "U" else "volScalarField",
        )

    profile = " ".join(f"({210.*(i+.5)/n} 0 0)" for i in range(n) for _ in range(4))
    fld("U", "0 1 -1 0", f"nonuniform List<vector> {4*n} ({profile})", fixed("(0 0 0)"), fixed(f"({speed} 0 0)"))
    fld("p", "1 -1 -2 0", f"uniform {pressure}", zero, zero)
    fld("T", "0 0 0 1", f"uniform {temperature}", zero, fixed(temperature))
    fld("nuTilda", "0 2 -1 0", "uniform 0", fixed(0), fixed(0))
    for name, dim in [("nut", "0 2 -1 0"), ("alphat", "1 -1 -1 0")]:
        fld(name, dim, "uniform 0", fixed(0), fixed(0))
    subprocess.run(["blockMesh"], check=True)


class RhoStressWork(unittest.TestCase):
    def check_temperature(self, work):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        prepare()
        # Keep SA on its zero solution. Monitor wall T because the exact
        # transverse velocities are zero and their relative residuals are noisy.
        options = dict(
            solverName="DARhoSimpleCFoam",
            printDAOptions=False,
            adjStateOrdering="state",
            primalVarBounds=dict(nuTildaMin=0.0),
            primalMinIters=600,
            primalMinResTol=1.0e-9,
            primalFuncStdTol={"Tw": {"stdTol": 1e-10, "slopeTol": 1e-11, "nStepsFrac": 0.1, "normalize": False}},
            function={
                "Tw": dict(
                    type="patchMean",
                    source="patchToFace",
                    patches=["insulated"],
                    varName="T",
                    varType="scalar",
                    index=0,
                    scale=1.0,
                )
            },
        )
        if work:
            options["useStressWork"] = True
        da = PYDAFOAM(options=options, comm=MPI.COMM_WORLD)
        da()
        self.assertFalse(da.primalFail)
        w = da.getStates()
        n = da.solver.getNLocalCells()
        ti = slice(4 * n, 5 * n)
        rise = 0.7 * 230.0**2 / (2 * 1005.0) if work else 0.0
        self.assertAlmostEqual(da.solver.getTimeOpFuncVal("Tw"), 220.0 + rise, places=5)
        # The centered flux with a half-cell Dirichlet boundary distance
        # shifts the continuum parabola by rise/(4*N**2) at cell centers.
        y = (np.arange(8) + 0.5) / 8
        expected = 220.0 + rise * (1.0 - y**2 + 0.25 / 8**2)
        np.testing.assert_allclose(w[ti], np.repeat(expected, 4), rtol=0.0, atol=2.0e-5)

        # At fixed state the thermal residual changes by -mu*(dU/dy)**2
        # everywhere, including the two cells adjacent to the walls.
        for handle in (da.solver, da.solverAD):
            residuals = []
            for active in (False, True):
                da.setOption("useStressWork", active)
                da.updateDAOption()
                da.setStates(w)
                r = np.empty_like(w)
                handle.getResiduals(r)
                residuals.append(r[ti])
            scale = 1.5e-5 * (230.0 / 1.0e-4) ** 2
            self.assertLess(np.max(np.abs(residuals[int(work)])), 1.0e-5 * scale)
            np.testing.assert_allclose(residuals[1] - residuals[0], -scale, rtol=1.0e-5)

    def test_default(self):
        self.check_temperature(False)

    def test_work(self):
        self.check_temperature(True)


if __name__ == "__main__":
    unittest.main()
