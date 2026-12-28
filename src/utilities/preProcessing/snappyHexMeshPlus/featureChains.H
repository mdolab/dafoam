/*---------------------------------------------------------------------------*\

    DAFoam  : Discrete Adjoint with OpenFOAM
    Version : v5

Function
    findFeatureChains

Description
    Choose the wall points that represent each feature line, so that every line
    is followed by one continuous chain of wall edges.

    Snapping attracts points to the nearest line one by one. Several points
    may then share a place, and a wall polygon can end up with all its points
    on one line, without area. Here each line between two corners is a
    shortest path along wall edges or polygon diagonals. A shortest path takes
    the third edge of a triangle rather than the other two, and each point
    belongs to one line only. Lines shorter than the local cell cannot be
    resolved, so their corners are merged.

    The search runs on the master rank with the wall points close to a line.

SourceFiles
    featureChains.C

\*---------------------------------------------------------------------------*/

#ifndef featureChains_H
#define featureChains_H

#include "fvMesh.H"
#include "refinementFeatures.H"
#include "HashSet.H"
#include <functional>

namespace Foam
{

struct featureChains
{
    boolList onLine; // points that follow a line
    boolList pinned; // points at a corner of a line
    labelList line; // line that each point follows, or -1
    List<pointField> lines; // vertices of these lines
    edgeHashSet cuts; // polygon diagonals used by a line, in mesh points
};

List<labelList> facesBeyond(const fvMesh&, const labelList& patches);

bool separable(const labelList& beyond, label a, label b);

point nearestOnLine(const pointField& line, const point& p, vector& tangent);

scalar smallerPiece(const face&, label a, label b, const pointField& x);

featureChains findFeatureChains(const fvMesh&, const labelList& patches, const refinementFeatures&, const scalarField& size, const labelList& planes, const pointField& octree, const std::function<boolList(const pointField&, const vectorField&)>& folds, pointField& x);

}

#endif
