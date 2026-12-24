"""Independent AMOEBA and HIPPO ESP forces for OpenMM 8.5.0."""

from importlib.metadata import version
import math

import openmm

if version("openmm") != "8.5.0" or version("openmm-cuda-12") != "8.5.0":
    raise ImportError("openmm-esp requires the OpenMM 8.5.0 CUDA 12 wheels")

from . import esp_native as _native

AmoebaEspForce = _native.AmoebaEspForce
HippoEspForce = _native.HippoEspForce
_native.registerEspPlugin()

__all__ = ["AmoebaEspForce", "HippoEspForce", "convert_force", "replace_forces",
           "create_hippo_esp_context", "createHippoEspContext"]


def convert_force(force, *, tolerance=None):
    """Copy a stock OpenMM multipole force to an independent ESP force.

    ESP chooses its mesh from the cutoff and tolerance. Explicit PME or DPME
    parameters from the source are solver settings and are discarded.
    """
    if tolerance is not None and (not math.isfinite(tolerance) or tolerance <= 0):
        raise ValueError("tolerance must be finite and positive")
    if isinstance(force, openmm.AmoebaMultipoleForce):
        result = _native.copyAmoebaToEsp(force)
    elif isinstance(force, openmm.HippoNonbondedForce):
        result = _native.copyHippoToEsp(force)
    else:
        raise TypeError("expected an OpenMM AmoebaMultipoleForce or HippoNonbondedForce")
    if tolerance is not None:
        result.setEwaldErrorTolerance(tolerance)
    return result


def replace_forces(system, *, tolerance=None):
    """Replace the stock AMOEBA/HIPPO forces in a System before creating a Context.

    Returns the new forces. Force groups and names are copied. Replacements
    are appended, so the indices of forces in the System can change.
    """
    originals = list(system.getForces())
    if any(isinstance(force, openmm.AmoebaGeneralizedKirkwoodForce) for force in originals):
        raise ValueError("ESP replacement does not support AmoebaGeneralizedKirkwoodForce")
    replacements = [
        (index, convert_force(force, tolerance=tolerance))
        for index, force in enumerate(originals)
        if isinstance(force, (openmm.AmoebaMultipoleForce, openmm.HippoNonbondedForce))
    ]
    if not replacements:
        raise ValueError("the System has no stock AMOEBA or HIPPO force to replace")

    initial_count = len(originals)
    try:
        for _, force in replacements:
            system.addForce(force)
    except Exception:
        while system.getNumForces() > initial_count:
            system.removeForce(system.getNumForces()-1)
        raise
    for index, _ in reversed(replacements):
        system.removeForce(index)
    return tuple(force for _, force in replacements)


def _cast_hippo_esp_force(force):
    """Recover a typed plugin HIPPO force from stock OpenMM's base proxy."""
    return HippoEspForce.cast(force) if HippoEspForce.isinstance(force) else None


def create_hippo_esp_context(system, integrator, preset="auto", properties=None, *, accuracy=None):
    """Create a mixed-precision CUDA Context with a periodic HIPPO ESP preset.

    Only the System's HIPPO force is converted. AMOEBA and all other forces are
    preserved. With preset="auto", the meshes are selected from the box, the
    cutoff and the Ewald tolerance of the force. The default accuracy="pme" is
    close to the accuracy of PME. Use accuracy="high" for finer meshes. Explicitly
    named presets reproduce their benchmark settings. The properties can contain
    HippoDamping. It is Standard for accuracy="pme" and Accurate (default) or Auto
    for all other presets. See docs/esp/HIPPO_P5_PRESETS.md for the accuracy and
    the validation scope.
    """
    from .presets import _create_hippo_esp_context
    return _create_hippo_esp_context(system, integrator, preset, properties, accuracy=accuracy,
                                    automatic_mesh=(preset == "auto"), convert_force=convert_force, hippo_force_type=HippoEspForce,
                                    cast_force=_cast_hippo_esp_force)


createHippoEspContext = create_hippo_esp_context
