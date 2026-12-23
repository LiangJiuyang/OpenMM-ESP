#include "EspPlugin.h"
#include "AmoebaCudaKernels.h"
#include "openmm/KernelFactory.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/serialization/AmoebaEspForceProxy.h"
#include "openmm/serialization/HippoEspForceProxy.h"
#include <memory>
#include <mutex>

using namespace OpenMM;
using std::vector;

namespace {

class EspCudaKernelFactory : public KernelFactory {
public:
    KernelImpl* createKernelImpl(std::string name, const Platform& platform, ContextImpl& context) const override {
        auto& data = *static_cast<CudaPlatform::PlatformData*>(context.getPlatformData());
        if (data.contexts.size() != 1)
            throw OpenMMException("The standalone ESP plugin requires one CUDA device per Context");
        CudaContext& cuda = *data.contexts[0];
        if (name == CalcAmoebaEspForceKernel::Name())
            return new CudaCalcAmoebaEspForceKernel(name, platform, cuda, context.getSystem());
        if (name == CalcHippoEspForceKernel::Name())
            return new CudaCalcHippoEspForceKernel(name, platform, cuda, context.getSystem());
        throw OpenMMException("Unknown ESP kernel: "+name);
    }
};

}

void OpenMM::registerEspPlugin() {
    static std::once_flag proxies;
    static std::once_flag factories;
    std::call_once(proxies, [] {
        SerializationProxy::registerProxy(typeid(AmoebaEspForce), new AmoebaEspForceProxy());
        SerializationProxy::registerProxy(typeid(HippoEspForce), new HippoEspForceProxy());
    });
    for (int i = 0; i < Platform::getNumPlatforms(); i++) {
        Platform& platform = Platform::getPlatform(i);
        if (platform.getName() == "CUDA") {
            std::call_once(factories, [&platform] {
                auto* factory = new EspCudaKernelFactory();
                platform.registerKernelFactory(CalcAmoebaEspForceKernel::Name(), factory);
                platform.registerKernelFactory(CalcHippoEspForceKernel::Name(), factory);
            });
            return;
        }
    }
}

AmoebaEspForce* OpenMM::copyAmoebaToEsp(const AmoebaMultipoleForce& source) {
    if (source.getNonbondedMethod() != AmoebaMultipoleForce::PME)
        throw OpenMMException("AMOEBA conversion requires a periodic PME AmoebaMultipoleForce");

    auto force = std::make_unique<AmoebaEspForce>();
    force->setForceGroup(source.getForceGroup());
    force->setName(source.getName());
    force->setCutoffDistance(source.getCutoffDistance());
    force->setEwaldErrorTolerance(source.getEwaldErrorTolerance());
    force->setPolarizationType(static_cast<AmoebaEspForce::PolarizationType>(source.getPolarizationType()));
    force->setExtrapolationCoefficients(source.getExtrapolationCoefficients());
    force->setMutualInducedMaxIterations(source.getMutualInducedMaxIterations());
    force->setMutualInducedTargetEpsilon(source.getMutualInducedTargetEpsilon());

    vector<double> dipole, quadrupole;
    vector<int> atoms;
    for (int i = 0; i < source.getNumMultipoles(); i++) {
        double charge, thole, damping, polarity;
        int axis, atomZ, atomX, atomY;
        source.getMultipoleParameters(i, charge, dipole, quadrupole, axis, atomZ, atomX, atomY, thole, damping, polarity);
        force->addMultipole(charge, dipole, quadrupole, axis, atomZ, atomX, atomY, thole, damping, polarity);
        for (int type = AmoebaMultipoleForce::Covalent12; type < AmoebaMultipoleForce::CovalentEnd; type++) {
            source.getCovalentMap(i, static_cast<AmoebaMultipoleForce::CovalentType>(type), atoms);
            force->setCovalentMap(i, static_cast<AmoebaEspForce::CovalentType>(type), atoms);
        }
    }
    return force.release();
}

HippoEspForce* OpenMM::copyHippoToEsp(const HippoNonbondedForce& source) {
    if (source.getNonbondedMethod() != HippoNonbondedForce::PME)
        throw OpenMMException("HIPPO conversion requires a PME HippoNonbondedForce");

    auto force = std::make_unique<HippoEspForce>();
    force->setForceGroup(source.getForceGroup());
    force->setName(source.getName());
    force->setNonbondedMethod(HippoEspForce::PME);
    force->setCutoffDistance(source.getCutoffDistance());
    force->setSwitchingDistance(source.getSwitchingDistance());
    force->setEwaldErrorTolerance(source.getEwaldErrorTolerance());
    force->setExtrapolationCoefficients(source.getExtrapolationCoefficients());

    vector<double> dipole, quadrupole;
    for (int i = 0; i < source.getNumParticles(); i++) {
        double charge, coreCharge, alpha, epsilon, damping, c6, pauliK, pauliQ, pauliAlpha, polarizability;
        int axis, atomZ, atomX, atomY;
        source.getParticleParameters(i, charge, dipole, quadrupole, coreCharge, alpha, epsilon, damping,
                                     c6, pauliK, pauliQ, pauliAlpha, polarizability, axis, atomZ, atomX, atomY);
        force->addParticle(charge, dipole, quadrupole, coreCharge, alpha, epsilon, damping,
                           c6, pauliK, pauliQ, pauliAlpha, polarizability, axis, atomZ, atomX, atomY);
    }
    for (int i = 0; i < source.getNumExceptions(); i++) {
        double mm, dm, dd, dispersion, repulsion, chargeTransfer;
        int particle1, particle2;
        source.getExceptionParameters(i, particle1, particle2, mm, dm, dd, dispersion, repulsion, chargeTransfer);
        force->addException(particle1, particle2, mm, dm, dd, dispersion, repulsion, chargeTransfer);
    }
    return force.release();
}
