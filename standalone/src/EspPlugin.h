#pragma once

#include "openmm/AmoebaEspForce.h"
#include "openmm/AmoebaMultipoleForce.h"
#include "openmm/HippoEspForce.h"
#include "openmm/HippoNonbondedForce.h"

namespace OpenMM {

void registerEspPlugin();
AmoebaEspForce* copyAmoebaToEsp(const AmoebaMultipoleForce& source);
HippoEspForce* copyHippoToEsp(const HippoNonbondedForce& source);

}
