#pragma once
#include "meshRefinement.H"
#include "searchableSurfaces.H"

namespace Foam
{
// Optional top-level snappyHexMeshDict entry, evaluated after snapping.
// Applies to all matching triSurfaceMesh regions.
//
// curvatureAlignment
// {
//     minTurn 5;         // degrees of estimated normal turn per local edge
//     curvatureRatio 3;  // minimum ratio of absolute principal curvatures
//     iterations 8;      // simultaneous passes before STL projection
//     reconstruct true;  // trace adjacent rows and split selected quads (default false)
//     directionalPasses 1; // maximum midpoint bisections per row (default 0)
//     maxWarpToFirstLayerRatio 1; // maximum offset / first layer thickness
// }
//
// Trace one dominant path per connected patch of active faces (at least
// ten vertices and mean normal turn of 0.22 radians). With reconstruction,
// trace two more rounds on unused vertices, allowing aligned quad diagonals.
// Each additional path needs mean turn of 0.15 radians and at least a quarter
// of its vertices next to an accepted path. Protect a ring at patch junctions.
// Smooth across processors, project to the STL and check quality before
// splitting the quads whose diagonals were used. Invalid splits are undone.
//
// Directional refinement uses the first curvatureLevel entry N per region.
// Link polygons across shared edges using interpolated STL normals. Allow
// turns of at least 0.55/N radians to bridge gaps. After quality vetoes,
// require eight connected faces and at least half above 1/N radians.
// New wall faces share their original owner before extrusion. The pass
// budget and quality checks can leave unresolved faces. The background
// octree level limits still apply only to the original castellation.
//
// Before extrusion, triangulate wall polygons whose largest vertex offset
// from the least-squares plane exceeds the ratio times the estimated or
// prescribed first layer thickness. Zero disables splitting.
// Preserve the existing vertices and boundary edges.
// Skip splits that violate the triangle, owner face count or mesh checks.
void alignCurvature(meshRefinement&, const searchableSurfaces&, const dictionary&, const dictionary&, scalar thickness, label maxFaces);
}
