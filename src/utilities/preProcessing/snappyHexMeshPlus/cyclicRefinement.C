/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2017 OpenFOAM Foundation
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
    Keep periodic owner cells at equal levels before hexRef8 splits faces.
    Adapted from OpenCFD meshRefinementRefine.C.

\*---------------------------------------------------------------------------*/

#include "meshRefinement.H"
#include "sectorGeometry.H"
#include "polyTopoChange.H"
#include "processorCyclicPolyPatch.H"
#include "cyclicPolyPatch.H"
#include "syncTools.H"

namespace Foam
{
autoPtr<mapPolyMesh> meshRefinement::refine(const labelList& requested)
{
    labelList cells(requested);
    const auto& patches = mesh_.boundaryMesh();
    const auto* sectorMesh = dynamic_cast<const sectorFvMesh*>(&mesh_);
    if (sectorMesh && sectorMesh->sector())
    {
        while (true)
        {
            bitSet selected(mesh_.nCells(), cells);
            boolList marked(mesh_.nBoundaryFaces(), false);
            for (label i = 0; i < marked.size(); ++i)
                marked[i] = selected.test(mesh_.faceOwner()[mesh_.nInternalFaces() + i]);
            syncTools::swapBoundaryFaceList(mesh_, marked);
            label added = 0;
            for (const polyPatch& pp : patches)
            {
                if (!isA<cyclicPolyPatch>(pp) && !isA<processorCyclicPolyPatch>(pp))
                    continue;
                forAll(pp, i) if (marked[pp.start() + i - mesh_.nInternalFaces()])
                    added += selected.set(pp.faceCells()[i]);
            }
            if (!returnReduce(added, sumOp<label>()))
                break;
            cells = meshCutter_.consistentRefinement(selected.sortedToc(), true);
        }
    }

    // Apply the same topology and intersection updates as the OpenFOAM driver.
    polyTopoChange change(mesh_);
    meshCutter_.setRefinement(cells, change);
    mesh_.clearOut();
    mesh_.moving(false);
    auto map = change.changeMesh(mesh_, false);
    mesh_.updateMesh(map());
    if (map().hasMotionPoints())
        mesh_.movePoints(map().preMotionPoints());
    else
        mesh_.clearOut();
    mesh_.setInstance(timeName());
    updateMesh(map(), getChangedFaces(map(), cells));
    return map;
}
}
