/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2015 OpenFOAM Foundation
    Copyright (C) 2015-2023 OpenCFD Ltd.
-------------------------------------------------------------------------------
License
    This file is part of OpenFOAM.

    OpenFOAM is free software: you can redistribute it and/or modify it
    under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    OpenFOAM is distributed in the hope that it will be useful, but WITHOUT
    ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
    FITNESS FOR A PARTICULAR PURPOSE.  See the GNU General Public License
    for more details.

    You should have received a copy of the GNU General Public License
    along with OpenFOAM.  If not, see <http://www.gnu.org/licenses/>.

Description
    Assign extruded wall side faces to the adjoining cyclic patch.
    Adapted from OpenCFD snappyLayerDriver.C.

\*---------------------------------------------------------------------------*/

#include "snappyLayerDriver.H"
#include "meshRefinement.H"
#include "sectorGeometry.H"
#include "addPatchCellLayer.H"
#include "processorCyclicPolyPatch.H"

namespace Foam
{
// Assign the sides of extruded wall columns to the boundary they extend.
void snappyLayerDriver::determineSidePatches(
    meshRefinement& refiner,
    const globalIndex& globalFaces,
    const labelListList& edgeGlobalFaces,
    const indirectPrimitivePatch& wall,
    labelList& side,
    labelList& zone,
    boolList& flip,
    labelList& inflate)
{
    fvMesh& mesh = refiner.mesh();
    const auto& boundary = mesh.boundaryMesh();
    label nPatches;
    Map<label> procToPatch, patchToProc;
    addPatchCellLayer::calcExtrudeInfo(true, mesh, globalFaces, edgeGlobalFaces, wall, side, nPatches, procToPatch, patchToProc, zone, flip, inflate);

    const auto* sectorMesh = dynamic_cast<const sectorFvMesh*>(&mesh);
    if (sectorMesh && sectorMesh->sector())
    {
        const wordList names(sectorMesh->sector()->get<wordList>("patches"));
        // A periodic seam has two global wall faces but only one physical
        // wall face on each cut. Its new side inherits the adjacent cut face.
        const labelList edges(wall.meshEdges(mesh.edges(), mesh.pointEdges()));
        DynamicList<label> adjacent;
        forAll(edges, i)
        {
            if (wall.edgeFaces()[i].size() != 1)
                continue;
            for (label facei : mesh.edgeFaces(edges[i], adjacent))
            {
                if (mesh.isInternalFace(facei))
                    continue;
                const label id = boundary.whichPatch(facei);
                const polyPatch& pp = boundary[id];
                const auto* proc = isA<processorCyclicPolyPatch>(pp);
                if (!names.found(proc ? proc->referPatchName() : pp.name()))
                    continue;
                side[i] = id;
                inflate[i] = facei;
                break;
            }
        }
    }

    // Create ordinary processor patches required by edges shared by ranks
    // that had no face connection before extrusion, as in the stock driver.
    const label originalSize = boundary.size();
    if (returnReduce(nPatches - originalSize, sumOp<label>()) > 0)
    {
        Map<label> remap;
        for (label i = originalSize; i < nPatches; ++i)
        {
            const label neighbour = patchToProc[i];
            dictionary dict;
            dict.add("type", processorPolyPatch::typeName);
            dict.add("myProcNo", Pstream::myProcNo());
            dict.add("neighbProcNo", neighbour);
            dict.add("nFaces", 0);
            dict.add("startFace", mesh.nFaces());
            remap.insert(i, refiner.appendPatch(mesh, boundary.size(), processorPolyPatch::newName(Pstream::myProcNo(), neighbour), dict));
        }
        for (label& id : side)
            id = remap.lookup(id, id);
        mesh.clearOut();
        const_cast<polyBoundaryMesh&>(boundary).updateMesh();
    }
}
}
