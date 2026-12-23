#ifndef HIPPO_PAPER_GPU_ENGINE_HPP
#define HIPPO_PAPER_GPU_ENGINE_HPP
#include "components.hpp"
// Full-HIPPO harness; numeric inputs and original force groups are fixed.
#include "measured_objective.hpp"
#include "openmm/Context.h"
#include "openmm/System.h"
#include "openmm/State.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/Platform.h"
#include "openmm/HippoNonbondedForce.h"
#include "openmm/serialization/XmlSerializer.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>
namespace fs=std::filesystem;

using hippo_measured::require;
using hippo_measured::Dataset;
using hippo_measured::Frame;
using hippo_measured::Metric;
using Clock=std::chrono::steady_clock;
std::string quote(const std::string& v) {
    std::ostringstream s;
    s<<'"';
    for(unsigned char c:v) {
        if(c=='"'||c=='\\')s<<'\\'<<char(c);
        else if(c=='\n')s<<"\\n";
        else if(c<32)s<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<(int)c<<std::dec;
        else s<<char(c);
    }
    s<<'"';
    return s.str();
}

std::string number(double x) {
    if(!std::isfinite(x))return "null";
    std::ostringstream s;
    s.imbue(std::locale::classic());
    s<<std::setprecision(17)<<x;
    return s.str();
}

template<class V>std::string json_vector(const V& v) {
    std::string s="[";
    bool first=true;
    for(auto x:v) {
        if(!first)s+=',';
        first=false;
        s+=number(x);
    }
    return s+"]";
}

void write_json(const fs::path& path,const std::string& s) {
    fs::create_directories(path.parent_path());
    auto tmp=path;
    tmp+=".tmp";
    {
        std::ofstream out(tmp);
        out<<s<<'\n';
        require(bool(out),"cannot write result");
    }
    fs::rename(tmp,path);
}

std::map<std::string,std::string> read_config(const std::string& path) {
    std::ifstream in(path);
    require(bool(in),"cannot read configuration");
    std::map<std::string,std::string> c;
    std::string line,key,value,extra;
    while(std::getline(in,line)) {
        std::istringstream s(line);
        require(bool(s>>key>>std::quoted(value))&&!(s>>extra)&&!c.count(key),"invalid configuration line");
        c[key]=value;
    }
    return c;
}

std::string cfg(const std::map<std::string,std::string>& c,const std::string& k) {
    auto p=c.find(k);
    require(p!=c.end(),"missing configuration "+k);
    return p->second;
}

std::string env(const char* key) {
    const char* v=std::getenv(key);
    return v?v:"";
}

double epoch() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

void gpu_authority(bool heldout=false) {

    const auto job=env("SLURM_JOB_ID");
    require(!job.empty()&&job==env("HIPPO_PAPER_C3_JOB_ID"),"GPU execution requires its Slurm job");

    require(env("HIPPO_PAPER_C3_PREPARATION_SHA256").size()==64,"missing frozen preparation identity");

    require(env("HIPPO_PAPER_C3_RUN")=="validation","GPU execution was not requested");

    const auto deadline=env("HIPPO_PAPER_C3_END_EPOCH");
    require(!deadline.empty()&&epoch()<std::stod(deadline)-120,"actual allocation cleanup reserve reached");

    if(heldout)require(env("HIPPO_PAPER_C3_SELECTION_SHA256").size()==64,"heldout requires frozen choices for both cases");

}
void environment_for(const std::map<std::string,std::string>& c,const std::string& profile,int P,const std::string& method) {

    const char* keys[]= {
        "OPENMM_HIPPO_C3_COEFFICIENTS","OPENMM_HIPPO_C3_GRID","OPENMM_HIPPO_C3_NEAR_MODE","OPENMM_HIPPO_D6_C3_COEFFICIENTS","OPENMM_HIPPO_D6_C3_EVALUATOR","OPENMM_HIPPO_PLAIN_ORDER","OPENMM_HIPPO_PLAIN_GRID_SCALE","OPENMM_HIPPO_PLAIN_COULOMB_GRID_SCALE","OPENMM_HIPPO_PLAIN_DISPERSION_GRID_SCALE","OPENMM_HIPPO_MEASURED_AD_UPDATES"
    };
    for(auto k:keys)unsetenv(k);

    if(method=="PME")return;

    require(method=="ESP","unknown method");
    setenv("OPENMM_HIPPO_PLAIN_ORDER",std::to_string(P).c_str(),1);
    setenv("OPENMM_HIPPO_PLAIN_GRID_SCALE","1",1);
    setenv("OPENMM_HIPPO_PLAIN_COULOMB_GRID_SCALE","1",1);
    setenv("OPENMM_HIPPO_PLAIN_DISPERSION_GRID_SCALE","1",1);
    setenv("OPENMM_HIPPO_C3_COEFFICIENTS",profile.c_str(),1);
    setenv("OPENMM_HIPPO_C3_GRID",cfg(c,"mesh").c_str(),1);
    const char* analytic=std::getenv("HIPPO_C5_MULTIPOLE_DIAGNOSTIC");
    require(analytic && std::string(analytic)=="1" && ((cfg(c,"case")=="H-21k" &&
            (cfg(c,"mesh")=="90"||cfg(c,"mesh")=="96"||cfg(c,"mesh")=="108"||cfg(c,"mesh")=="120") && cfg(c,"dispersion_mesh")=="42")||((cfg(c,"case")=="H-21k"&&cfg(c,"mesh")=="90"&&cfg(c,"dispersion_mesh")=="42")||(cfg(c,"case")=="H-171k"&&cfg(c,"mesh")=="180"&&cfg(c,"dispersion_mesh")=="84")||(cfg(c,"case")=="H-1375k-periodic-clone"&&cfg(c,"mesh")=="360"&&cfg(c,"dispersion_mesh")=="168"))),
            "requires the C5 static analytic diagnostic configuration");
    const std::string evaluator=cfg(c,"near_evaluator");
    require(evaluator=="analytic"||evaluator=="c5-hermite","unexpected C5 near evaluator");
    setenv("OPENMM_HIPPO_C3_NEAR_MODE",evaluator.c_str(),1);
    setenv("OPENMM_HIPPO_D6_C3_COEFFICIENTS",cfg(c,"dispersion").c_str(),1);
    setenv("OPENMM_HIPPO_D6_C3_EVALUATOR","hermite",1);
    setenv("OPENMM_HIPPO_MEASURED_AD_UPDATES","0",1);

}

void load_plugins(const std::map<std::string,std::string>& c) {
    static bool loaded=false;
    if(loaded)return;
    OpenMM::Platform::loadPluginLibrary(cfg(c,"cuda_library"));
    OpenMM::Platform::loadPluginLibrary(cfg(c,"private_library"));
    loaded=true;
}

std::vector<double> flatten(const std::vector<OpenMM::Vec3>& a) {
    std::vector<double> b;
    b.reserve(a.size()*3);
    for(const auto& v:a)for(int k=0;k<3;k++)b.push_back(v[k]);
    return b;
}

struct Snapshot {
    std::array<std::vector<double>,3> vectors;
    std::array<double,2> energy {
    };
};

struct Engine {

    std::map<std::string,std::string> config;
    std::unique_ptr<OpenMM::System> system;
    std::unique_ptr<OpenMM::State> state;
    std::unique_ptr<OpenMM::VerletIntegrator> integrator;
    std::unique_ptr<OpenMM::Context> context;
    OpenMM::HippoNonbondedForce* hippo=nullptr;
    int affected_group=-1;
    bool static_group=true;

    Engine(const std::map<std::string,std::string>& c,const std::string& profile,int P,const std::string& method,bool for_static=true):config(c),static_group(for_static) {

        gpu_authority();
        environment_for(c,profile,P,method);
        load_plugins(c);
        std::ifstream sys(cfg(c,"system")),st(cfg(c,"state"));
        require(bool(sys)&&bool(st),"missing full System/State XML");
        system.reset(OpenMM::XmlSerializer::deserialize<OpenMM::System>(sys));
        state.reset(OpenMM::XmlSerializer::deserialize<OpenMM::State>(st));

        require(system->getNumParticles()==std::stoi(cfg(c,"atoms"))&&system->getNumConstraints()==system->getNumParticles(),"complete rigid HIPPO System identity differs");

        std::set<int> occupied;
        for(int i=0;i<system->getNumForces();i++) {
            auto& f=system->getForce(i);
            occupied.insert(f.getForceGroup());
            if(auto* h=dynamic_cast<OpenMM::HippoNonbondedForce*>(&f)) {
                require(hippo==nullptr,"multiple HIPPO forces");
                hippo=h;
            }
        }

        require(hippo&&hippo->getNonbondedMethod()==OpenMM::HippoNonbondedForce::PME,"one periodic HIPPO force required");
        require(hippo->getExtrapolationCoefficients()==std::vector<double>( {
            .042,.635,.414
        }),"HIPPO OPT response changed");
        require(std::abs(hippo->getCutoffDistance()-.7)<1e-12,"HIPPO cutoff changed");

        require(cfg(c,"precision")=="mixed"||cfg(c,"precision")=="double","component precision differs");
        std::cerr<<"HIPPO_COMPONENT_MASK "<<hippoComponents::mask(*hippo,cfg(c,"component"))<<std::endl;
        require(std::stod(cfg(c,"cutoff_nm"))==.7&&hippo->getCutoffDistance()==.7,"fixed component cutoff differs");
        hippo->setPMEParameters(0,0,0,0);
        hippo->setDPMEParameters(0,0,0,0);
        hippo->setEwaldErrorTolerance(std::stod(cfg(c,"ewald_tolerance")));
        if(method=="PME") {
            int n=std::stoi(cfg(c,"mesh"));hippo->setPMEParameters(std::stod(cfg(c,"pme_alpha")),n,n,n);
            n=std::stoi(cfg(c,"dispersion_mesh"));hippo->setDPMEParameters(std::stod(cfg(c,"dpme_alpha")),n,n,n);
        }
        hippo->setReciprocalSpaceKernelType(method=="PME"?OpenMM::HippoNonbondedForce::PMEKernel:OpenMM::HippoNonbondedForce::ESPKernel);

#ifdef HIPPO_PUBLIC_PRESET
        if(method=="ESP") {
            int n=std::stoi(cfg(c,"mesh"));hippo->setESPParameters(P,n,n,n);
            n=std::stoi(cfg(c,"dispersion_mesh"));hippo->setDispersionESPParameters(n,n,n);
        }
#endif
        if(for_static) {
            for(int i=31;i>=0;i--)if(!occupied.count(i)) {
                affected_group=i;
                break;
            }
            require(affected_group>=0,"no unused static group");
            hippo->setForceGroup(affected_group);
        }

        integrator.reset(new OpenMM::VerletIntegrator(.001));
        integrator->setConstraintTolerance(1e-8);
        auto& platform=OpenMM::Platform::getPlatformByName("CUDA");
        context.reset(new OpenMM::Context(*system,*integrator,platform, {
            {
                "Precision",cfg(c,"precision")
            }, {
                "UseCpuPme","false"
            }
        }));

        require(platform.getPropertyValue(*context,"Precision")==cfg(c,"precision")&&platform.getPropertyValue(*context,"UseCpuPme")=="false","actual CUDA precision/backend differs");
        context->setState(*state);
        context->setStepCount(0);

        double alpha;
        int nx,ny,nz;
        hippo->getPMEParametersInContext(*context,alpha,nx,ny,nz);
        const double actualCoulombAlpha=alpha;const std::array<int,3>actualCoulombGrid{{nx,ny,nz}};
        hippo->getDPMEParametersInContext(*context,alpha,nx,ny,nz);
        const double actualDispersionAlpha=alpha;const std::array<int,3>actualDispersionGrid{{nx,ny,nz}};
        nx=actualCoulombGrid[0];ny=actualCoulombGrid[1];nz=actualCoulombGrid[2];
        std::cerr<<"HIPPO_RUNTIME_PARAMETERS {\"method\":"<<quote(method)<<",\"precision\":"<<quote(cfg(c,"precision"))<<",\"dt_fs\":1,\"cutoff_nm\":"<<number(hippo->getCutoffDistance())<<",\"switching_distance_nm\":"<<number(hippo->getSwitchingDistance())<<",\"ewald_error_tolerance\":"<<number(hippo->getEwaldErrorTolerance())<<",\"context_PME_alpha_nm_inverse\":"<<number(actualCoulombAlpha)<<",\"context_DPME_alpha_nm_inverse\":"<<number(actualDispersionAlpha)<<",\"coulomb_mesh\":"<<json_vector(actualCoulombGrid)<<",\"dispersion_mesh\":"<<json_vector(actualDispersionGrid)<<"}"<<std::endl;
        require(hippo->getCutoffDistance()==.7,"actual component cutoff changed");
        if(method=="PME") {
            require(actualCoulombGrid==std::array<int,3>{{1000,1000,1000}}&&actualDispersionGrid==std::array<int,3>{{500,500,500}},"actual reference mesh differs");
            require(std::abs(actualCoulombAlpha-std::stod(cfg(c,"pme_alpha")))<1e-12&&std::abs(actualDispersionAlpha-std::stod(cfg(c,"dpme_alpha")))<1e-12,"actual reference alpha differs");
        }
        if(method=="ESP") {
            int n=std::stoi(cfg(c,"mesh"));
            require(nx==n&&ny==n&&nz==n,"actual Coulomb grid changed");
            hippo->getDPMEParametersInContext(*context,alpha,nx,ny,nz);
            n=std::stoi(cfg(c,"dispersion_mesh"));
            require(nx==n&&ny==n&&nz==n,"actual D6 grid changed");
        }

    }

    Snapshot evaluate(const Frame& f) {
        require(static_group,"static query on MD Engine");
        gpu_authority();
        std::vector<OpenMM::Vec3> p(f.positions.size()/3);
        for(size_t i=0;i<p.size();i++)p[i]=OpenMM::Vec3(f.positions[3*i],f.positions[3*i+1],f.positions[3*i+2]);
        context->setPeriodicBoxVectors(OpenMM::Vec3(f.box[0],f.box[1],f.box[2]),OpenMM::Vec3(f.box[3],f.box[4],f.box[5]),OpenMM::Vec3(f.box[6],f.box[7],f.box[8]));
        context->setPositions(p);
        context->setTime(f.time_ps);
        Snapshot a;

        auto total=context->getState(OpenMM::State::Forces|OpenMM::State::Energy,false,-1);
        a.vectors[0]=flatten(total.getForces());
        a.energy[0]=total.getPotentialEnergy();
        int mask=(int)(uint32_t(1)<<affected_group);
        auto affected=context->getState(OpenMM::State::Forces|OpenMM::State::Energy,false,mask);
        a.vectors[1]=flatten(affected.getForces());
        a.energy[1]=affected.getPotentialEnergy();
        std::vector<OpenMM::Vec3> mu;
        hippo->getInducedDipoles(*context,mu);
        a.vectors[2]=flatten(mu);

        require(std::isfinite(a.energy[0])&&std::isfinite(a.energy[1])&&context->getStepCount()==0,"static measurement integrated or returned nonfinite energy");
        return a;

    }
};
struct Measurement {
    std::vector<Metric> frames;
    std::vector<std::array<double,2>> energies;
    double loss=0;
    std::array<double,3> maximum {
    };
};

std::array<double,3> caps(const std::map<std::string,std::string>& c) {
    double f=std::stod(cfg(c,"force_cap"));
    return {
        f,f,std::stod(cfg(c,"dipole_cap"))
    };
}

std::string measurement_json(const Measurement& m) {
    std::string s="{\"loss\":"+number(m.loss)+",\"passed\":"+(m.loss<=1+1e-12?std::string("true"):std::string("false"))+",\"max_rrms\":"+json_vector(m.maximum)+",\"channels\":[\"total_force\",\"affected_force\",\"induced_dipoles\"],\"frames\":[";
    for(size_t i=0;i<m.frames.size();i++) {
        if(i)s+=',';
        s+="{\"rrms\":"+json_vector(m.frames[i].rrms)+",\"loss\":"+number(m.frames[i].loss)+",\"energy_kJ_mol\":"+json_vector(m.energies[i])+"}";
    }
    return s+"]}";
}

Measurement measure_all(Engine& e,const Dataset& data,const fs::path& raw= {
}) {
    Measurement out;
    Dataset saved;
    if(!raw.empty()) {
        saved=data;
    }
    for(size_t j=0;j<data.frames.size();j++) {
        auto actual=e.evaluate(data.frames[j]);
        auto metric=hippo_measured::measure(actual.vectors,data.frames[j],caps(e.config));
        out.frames.push_back(metric);
        out.energies.push_back(actual.energy);
        out.loss=std::max(out.loss,metric.loss);
        for(int k=0;k<3;k++)out.maximum[k]=std::max(out.maximum[k],metric.rrms[k]);
        if(!raw.empty())saved.frames[j].reference=std::move(actual.vectors);
    }
    if(!raw.empty())hippo_measured::write_dataset(raw.string(),saved);
    return out;
}
Dataset physical_data(const std::map<std::string,std::string>& c,bool heldout) {
    auto d=hippo_measured::read_dataset(cfg(c,heldout?"heldout":"training"),heldout?1:0);
    require(d.atoms==uint32_t(std::stoul(cfg(c,"atoms")))&&d.frames.size()==5,"physical dataset shape differs");
    for(size_t j=0;j<5;j++)require(d.frames[j].index==j+(heldout?15:0),"physical frame identities differ");
    return d;
}
std::string mapped_openmm();

int timing(const std::map<std::string,std::string>& c,const std::string& profile,const std::string& method,int order,const fs::path& output) {

    gpu_authority();
    Engine e(c,profile,order,method,false);
    std::cerr<<"HIPPO_COMPONENT_LIBRARIES "<<mapped_openmm()<<std::endl;
    e.context->setState(*e.state);
    e.context->applyConstraints(1e-8);
    e.context->applyVelocityConstraints(1e-8);
    e.context->setTime(0);
    e.context->setStepCount(0);
    auto sync=[&]() {
        auto s=e.context->getState(OpenMM::State::Energy);
        require(std::isfinite(s.getPotentialEnergy())&&std::isfinite(s.getKineticEnergy()),"nonfinite complete MD energy");
    };
    sync();
    e.integrator->step(1000);
    sync();
    auto start=Clock::now();
    e.integrator->step(5000);
    sync();
    double wall=std::chrono::duration<double>(Clock::now()-start).count();
    require(e.context->getStepCount()==6000&&wall>0,"complete MD count/timing invalid");
    write_json(output,"{\"case\":"+quote(cfg(c,"case"))+",\"method\":"+quote(method)+",\"profile\":"+quote(profile)+",\"warmup_steps\":1000,\"timed_steps\":5000,\"dt_fs\":1,\"constraint_tolerance\":1e-8,\"repeats\":1,\"force_grouping\":\"original_System\",\"wall_seconds\":"+number(wall)+",\"ms_per_step\":"+number(wall/5)+"}");
    return 0;

}

#endif
