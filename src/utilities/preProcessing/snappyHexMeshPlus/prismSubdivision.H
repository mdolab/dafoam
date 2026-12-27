/*---------------------------------------------------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     |
    \\  /    A nd           | www.openfoam.com
     \\/     M anipulation  |
-------------------------------------------------------------------------------
    Copyright (C) 2011-2016 OpenFOAM Foundation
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

Function
    cutLayers, writeLayers

Description
    Cut one thick prism per wall face into n thinner ones, from the first
    height outwards by a constant growth ratio in each stack.

\*---------------------------------------------------------------------------*/

#ifndef prismSubdivision_H
#define prismSubdivision_H

#include "fvMesh.H"

namespace Foam
{
autoPtr<fvMesh> cutLayers(const fvMesh& seed, const labelList& core, const labelList& patches, label n, scalar first, scalar maxGrowth, labelList& origin);

void writeLayers(fvMesh& mesh, const labelList& patches, const labelList& origin, label n, const word& instance);
}
#endif
