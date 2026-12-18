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
    subdividePrisms

Description
    Split one seed layer into 2 to 64 layers, including wall-edge and
    wall-point contacts where possible. Set targetLayers and growthRatio
    in prismSubdivision. Negative or omitted firstLayerThickness selects
    automatic sizing. A positive override is in metres.

\*---------------------------------------------------------------------------*/

#ifndef prismSubdivision_H
#define prismSubdivision_H

#include "prismQuality.H"
#include "layerParameters.H"

namespace Foam
{
// Estimate the first height before extrusion from local refinement and patch settings.
scalar estimateFirstLayer(const fvMesh&, const layerParameters&, const labelList& levels,
                          scalar baseSize, const prismLimits&);

// Replace the seed mesh with the validated wall-contact subdivision.
void subdividePrisms(autoPtr<fvMesh>&, const layerParameters&, const dictionary& quality,
                     prismLimits limits);
}
#endif
