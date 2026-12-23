%module(package="openmmesp") esp_native

%include "std_string.i"
%include "std_vector.i"
%include "typemaps.i"
%include "exception.i"

namespace std {
    %template(EspDoubles) vector<double>;
    %template(EspInts) vector<int>;
    %template(EspIntLists) vector<vector<int>>;
}

%import(module="openmm.openmm") "swig/OpenMMSwigHeaders.i"
%include "swig/typemaps.i"
// The stock input typemap points to a temporary vector on the stack.
%typemap(freearg) const std::vector<double>& {}

%{
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <numpy/arrayobject.h>
#include "OpenMM.h"
#include "OpenMMAmoeba.h"
#include "OpenMMDrude.h"
#include "openmm/RPMDIntegrator.h"
#include "openmm/RPMDMonteCarloBarostat.h"
#include "EspPlugin.h"
using namespace OpenMM;

static bool isNumpyAvailable() {
    if (PyArray_API != nullptr || _import_array() >= 0)
        return true;
    PyErr_Clear();
    return false;
}
%}

%exception {
    try {
        $action
    } catch (const std::exception& error) {
        SWIG_exception(SWIG_RuntimeError, error.what());
    }
}

%apply int& OUTPUT { int& };
%apply double& OUTPUT { double& };

%define ESP_VECTOR_OUTPUT(TYPE)
%typemap(in, numinputs=0) std::vector<TYPE>& (std::vector<TYPE> value) {
    $1 = &value;
}
%typemap(argout) std::vector<TYPE>& {
    %append_output(swig::from(*$1));
}
%enddef

ESP_VECTOR_OUTPUT(double)
ESP_VECTOR_OUTPUT(int)
ESP_VECTOR_OUTPUT(std::vector<int>)

%define ESP_FORCE_CAST(TYPE)
%extend OpenMM::TYPE {
    static bool isinstance(OpenMM::Force& force) {
        return dynamic_cast<OpenMM::TYPE*>(&force) != nullptr;
    }
    static OpenMM::TYPE& cast(OpenMM::Force& force) {
        return dynamic_cast<OpenMM::TYPE&>(force);
    }
}
%enddef

ESP_FORCE_CAST(AmoebaEspForce)
ESP_FORCE_CAST(HippoEspForce)

%include "openmm/AmoebaEspForce.h"
%include "openmm/HippoEspForce.h"

%newobject OpenMM::copyAmoebaToEsp;
%newobject OpenMM::copyHippoToEsp;
%include "EspPlugin.h"
