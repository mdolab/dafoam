/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

Function
    addWallLayers

Description
    Build prism layers that cover every wall face, following the buffer layer
    idea of HEXPRESS. The layer driver of snappyHexMesh drops the extrusion
    wherever a quality check fails. Here no wall face is ever skipped.

    1. Follow each sharp line of the surface by one chain of wall edges (see
       featureChains.H), put every other wall point on the surface, and split
       wall polygons that cannot be the base of a prism.
    2. Extrude all wall faces into one seed prism as thick as the final stack,
       and move the cells outside away to make room for it. In concave corners
       the prisms of both sides lean away from the corner.
    3. Untangle and smooth the cells near the wall. The energy of a cell
       corner grows without bound as its volume vanishes, so cells stay valid.
    4. Cut every seed prism into the same number of layers and count the faces
       that are inverted or above the repairMax limits. Optimise the seed
       around them again and lower the layers there, to half at most. Repeat
       up to repairPasses times and keep the version with the fewest bad faces.

    Case inputs (snappyHexMeshDict, top level). Set addLayers true, and
    mergePatchFaces false, since the wall needs one polygon per cell face.
    wallLayers
    {
        // Give two of these three, and the third is calculated so that the
        // last prism suits the largest wall cells. If all are given, they are
        // used as they are.
        firstLayerThickness  1e-4;  // height of the first prism [m]; lower on small cells
        growthRatio          1.3;   // largest growth; down to 1.1 on small cells
        layers               20;    // prisms on every wall face
        snapTolerance        1e-3;  // reported distance to surface / cell size
        maxFoldAngle         30;    // split wall polygons folded beyond this
        cellRings            6;     // rows of core cells that may move
        iterations           300;   // optimiser steps
        skewWeight           0;     // 0: off. Higher: more even layers between neighbouring
                                    // prisms, but more risk of inverted faces. Try 20 to 200
        repairPasses         3;     // most times to repair and cut again; 0: none
        repairMaxNonOrtho    70;    // repair faces above this angle [deg],
        repairMaxSkewness    4;     // this skewness
        repairMaxVolRatio    100;   // or this volume ratio of the two cells
        repairMinThickness   0.5;   // lowest layer thickness in repair / original
    }

    Optional: skewWeight lines up the layers of neighbouring prism stacks.
    Uneven layers can make the surface pressure oscillate, and checkMesh does
    not detect them.

SourceFiles
    wallLayers.C

\*---------------------------------------------------------------------------*/

#ifndef wallLayers_H
#define wallLayers_H

#include "meshRefinement.H"
#include "refinementFeatures.H"
#include "searchableSurfaces.H"

namespace Foam
{
void cleanWallTopology(meshRefinement&);

dictionary freeSnapQuality(const dictionary& quality);

void addWallLayers(meshRefinement&, const searchableSurfaces&, const refinementFeatures&, const pointField& octree, const dictionary&);
}
#endif
