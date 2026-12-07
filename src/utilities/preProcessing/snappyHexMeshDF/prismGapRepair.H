#ifndef prismGapRepair_H
#define prismGapRepair_H

#include "fvMesh.H"
#include <functional>

namespace Foam
{
class cellCuts;
// Build cut addressing without leaving OpenFOAM diagnostic OBJ files in the case.
autoPtr<cellCuts> makePrismCuts(const std::function<autoPtr<cellCuts>()>& construct);

// Replace the working mesh only after a batch of wall-contact cuts passes validation.
void repairPrismGaps(autoPtr<fvMesh>&, const labelUList& walls, const labelList& origin, const label nColumns, const dictionary& quality, const scalar limit, const label maxIter);
void reportPrismVolumeJump(const fvMesh&, const char* stage);
}
#endif
