#!/usr/bin/env python
"""Check the generated half-cylinder, rotational cyclic patches and graded prism layers on four ranks."""

from collections import defaultdict
import math
from pathlib import Path
import re
import os
import subprocess


def foam_rows(mesh, name, convert):
    """Read the inner lists from the fixture's uncompressed ASCII polyMesh."""
    body = (mesh / name).read_text().split("}", 1)[1]
    return [tuple(map(convert, row.split())) for row in re.findall(r"\(([^()]*)\)", body)]


def edges(face):
    return [tuple(sorted((face[i - 1], vertex))) for i, vertex in enumerate(face)]


def check_layers(cut, wall, points):
    """Walk opposite edges of successive cut-face quads inward from the wall."""
    adjacent = defaultdict(list)
    for i, face in enumerate(cut):
        for edge in edges(face):
            adjacent[edge].append(i)

    def radius(edge):
        return abs(sum(points[v][1] for v in edge) / 2)

    seam = {e for face in wall for e in edges(face) if e in adjacent}
    # Exclude the inlet/outlet corners where the wall layers can terminate.
    seam = [e for e in seam if abs(sum(points[v][0] for v in e) / 2) < 0.5]
    # Automatic sizing uses the median seed thickness across both walls.
    # The thicker outer seeds hit the upper 2% limit and grow faster than 1.2.
    median_seed = 0.03375
    expected_first = 1.02 * median_seed / sum(1.2**i for i in range(4))
    complete = 0
    for edge in seam:
        previous = None
        heights = []
        for _ in range(4):
            neighbours = [i for i in adjacent[edge] if i != previous]
            if len(neighbours) != 1:
                break
            previous = neighbours[0]
            loop = edges(cut[previous])
            if len(loop) != 4:
                break
            opposite = loop[(loop.index(edge) + 2) % 4]
            heights.append(radius(edge) - radius(opposite))
            edge = opposite
        if len(heights) == 4 and min(heights) > 0 and math.isclose(heights[0], expected_first, rel_tol=1e-3):
            # All three steps must follow the same outward geometric progression.
            ratios = [b / a for a, b in zip(heights, heights[1:])]
            complete += min(ratios) > 1.2 and max(ratios) - min(ratios) < 1e-3
    assert seam and complete >= 0.9 * len(seam), f"Four graded rows on {complete}/{len(seam)} seam edges"
    return complete / len(seam)


def check_sector(mesh):
    points = foam_rows(mesh, "points", float)
    faces = foam_rows(mesh, "faces", int)
    patches = {}
    for name, body in re.findall(r"(\w+)\s*\{([^{}]*)\}", (mesh / "boundary").read_text()):
        entries = dict(re.findall(r"(\w+)\s+([^;]+);", body))
        if "nFaces" in entries and int(entries["nFaces"]):
            start = int(entries["startFace"])
            patches[name] = faces[start : start + int(entries["nFaces"])]
            if name == "obstacle":
                assert entries["type"] == "wall"
            if name in ("cyc1", "cyc2"):
                assert entries["type"] == "cyclic" and entries["transform"] == "rotational"
                assert entries["neighbourPatch"] == {"cyc1": "cyc2", "cyc2": "cyc1"}[name]
    assert set(patches) == {"inlet", "outlet", "outer", "obstacle", "cyc1", "cyc2"}, patches.keys()
    left, right = patches["cyc1"], patches["cyc2"]
    assert len(left) == len(right)
    worst = 0
    for a, b in zip(left, right):
        assert len(a) == len(b)
        for k, v in enumerate(a):
            x, y, z = points[v]
            assert abs(z) < 1e-8
            worst = max(worst, math.dist((x, -y, -z), points[b[-k]]))
    assert worst < 1e-8, f"Maximum ordered cyclic vertex mismatch {worst} m"

    metrics = {"cyclicFacePairs": len(left), "maxVertexMismatch": worst, "obstacleWallFaces": len(patches["obstacle"])}
    for name in ("cyc1", "cyc2"):
        widths = []
        for face in patches[name]:
            xs, ys, _ = zip(*(points[v] for v in face))
            if abs(sum(xs) / len(xs)) < 0.12 and 0.4 < abs(sum(ys) / len(ys)) < 0.6:
                widths.append(max(xs) - min(xs))
        # Two refinement levels reduce the cube cell width from 0.15 to 0.0375.
        assert widths and max(widths) < 0.05, f"{name} refinement footprint widths {widths}"
        metrics[name + "LayerCoverage"] = check_layers(patches[name], patches["outer"], points)
    return metrics


# Allrun extracts a fresh case from the regression data archive.
os.chdir("./reg_test_files-main/SnappyHexMeshPlus")
constant = Path("constant")
constant.mkdir(exist_ok=True)
commands = [
    ["blockMesh"],
    ["snappyHexMeshPlus", "-prepareGeometry"],
    ["surfaceCheck", "constant/triSurface/farField.stl"],
    ["decomposePar", "-force", "-no-fields"],
    ["mpirun", "--oversubscribe", "-np", "4", "snappyHexMeshPlus", "-parallel", "-overwrite"],
    ["reconstructParMesh", "-constant"],
    ["checkMesh"],
]
for command in commands:
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(f"{' '.join(command)} failed\n{result.stdout}")
    if command[0] == "surfaceCheck":
        assert "Surface is closed" in result.stdout, result.stdout
    if command[0] == "checkMesh":
        assert "Mesh OK." in result.stdout, result.stdout
        volume = float(re.search(r"Total volume = ([\d.eE+-]+)", result.stdout)[1].rstrip("."))
        # The fluid occupies the sector minus the enclosed spherical wall.
        expected_volume = 0.5 * math.pi * 1.2 - 4 * math.pi * 0.22**3 / 3
        assert math.isclose(volume, expected_volume, rel_tol=0.01), volume
        quality = {
            "cellCount": int(re.search(r"(?m)^\s*cells:\s+(\d+)", result.stdout)[1]),
            "maxNonOrtho": float(re.search(r"Mesh non-orthogonality Max:\s+(\S+)", result.stdout)[1]),
            "maxSkewness": float(re.search(r"Max skewness = (\S+)", result.stdout)[1]),
            "volume": volume,
        }

# testFuncs initializes MPI. Import it after the external four-rank mesher exits.
from testFuncs import reg_write_dict

metrics = check_sector(constant / "polyMesh")
metrics.update(quality)
reg_write_dict(metrics, rel_tol=1e-8, abs_tol=1e-8)
