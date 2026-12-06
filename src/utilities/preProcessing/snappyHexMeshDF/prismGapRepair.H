#ifndef prismGapRepair_H
#define prismGapRepair_H

#include "fvMesh.H"
#include <functional>

namespace Foam
{
class cellCuts;
// Build cut addressing without leaving OpenFOAM diagnostic OBJ files in the case.
autoPtr<cellCuts> makePrismCuts(const std::function<autoPtr<cellCuts>()>& construct);

// Cut unresolved wall contacts along interfaces terminating on their side faces.
void repairPrismGaps(fvMesh&, const labelUList& walls, const labelList& origin, const label nColumns, const dictionary& quality, const scalar limit, const label maxIter);
void reportPrismVolumeJump(const fvMesh&, const char* stage);
}
#endif
