"""Stock OpenMM inputs shared by the plugin and integrated ESP checks."""

import numpy as np
import openmm as mm
from openmm import app


# Water dimer from TestHippoNonbondedForce.h. Center it in the periodic cell.
POSITIONS = 1.0 + 0.1*np.array([
    (1.505434, 0.0, -0.065656),
    (0.553912, 0.0, 0.057710),
    (1.907155, 0.0, 0.801980),
    (-1.436029, 0.0, 0.060505),
    (-1.781197, 0.772272, -0.388976),
    (-1.781197, -0.772272, -0.388976),
])
BOX = tuple(2*mm.Vec3(*(float(i == j) for i in range(3))) for j in range(3))
CUTOFF = 0.7
TOLERANCE = 1e-5
GROUP = 3


def amoeba_dimer(polarization="mutual"):
    topology = app.Topology()
    chain = topology.addChain()
    for _ in range(2):
        water = topology.addResidue("HOH", chain)
        oxygen = topology.addAtom("O", app.element.oxygen, water)
        topology.addBond(oxygen, topology.addAtom("H1", app.element.hydrogen, water))
        topology.addBond(oxygen, topology.addAtom("H2", app.element.hydrogen, water))
    topology.setPeriodicBoxVectors(BOX)
    system = app.ForceField("amoeba2018.xml").createSystem(
        topology, nonbondedMethod=app.PME, nonbondedCutoff=CUTOFF,
        polarization=polarization, rigidWater=False, mutualInducedTargetEpsilon=1e-8,
        ewaldErrorTolerance=TOLERANCE,
    )
    force = next(f for f in system.getForces() if isinstance(f, mm.AmoebaMultipoleForce))
    force.setForceGroup(GROUP)
    force.setName("AMOEBA water multipoles")
    return system, force


def hippo_dimer(no_cutoff=False, molecules=2):
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*BOX)
    force = mm.HippoNonbondedForce()
    force.setNonbondedMethod(force.NoCutoff if no_cutoff else force.PME)
    force.setCutoffDistance(CUTOFF)
    force.setSwitchingDistance(0.6)
    # Match the integrated HIPPO water-dimer regression's ESP tolerance.
    force.setEwaldErrorTolerance(5e-7)
    force.setExtrapolationCoefficients([0.042, 0.635, 0.414])
    force.setForceGroup(GROUP)
    force.setName("HIPPO water multipoles")
    system.addForce(force)

    bohr = 0.52917720859
    ds = 0.1*bohr
    qs = 0.01*bohr**2/3
    c6s = 4.184**0.5*0.001
    ps = (4.184*0.1)**0.5
    for oxygen in range(0, 3*molecules, 3):
        system.addParticle(15.995)
        system.addParticle(1.008)
        system.addParticle(1.008)
        force.addParticle(
            -0.38280, [0, 0, ds*0.05477],
            [qs*0.69866, 0, 0, 0, qs*-0.60471, 0, 0, 0, qs*-0.09395],
            6, 47.075, 4.184*1326, 400, c6s*18.7737, ps*2.7104, -2.4233,
            43.097, 0.000795, force.Bisector, oxygen+1, oxygen+2, -1,
        )
        # ZThenX frames as in buildWaterSystem(): z axis toward the oxygen, x toward the other hydrogen.
        for atom_z, atom_x in ((oxygen, oxygen+2), (oxygen, oxygen+1)):
            force.addParticle(
                0.19140, [0, 0, ds*-0.20097],
                [qs*0.03881, 0, 0, 0, qs*0.02214, 0, 0, 0, qs*-0.06095],
                1, 47.909, 0, 35.582, c6s*4.5670, ps*2.0037, -0.8086,
                46.450, 0.000341, force.ZThenX, atom_z, atom_x, -1,
            )
        for i, j, scale in ((0, 1, 0.2), (0, 2, 0.2), (1, 2, 1.0)):
            force.addException(oxygen+i, oxygen+j, 0, 0, scale, 0, 0, 0)
    return system, force
