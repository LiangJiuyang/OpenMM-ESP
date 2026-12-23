#ifndef HIPPO_D6_SPREAD_H
#define HIPPO_D6_SPREAD_H
#include <cstdint>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
namespace hippoD6Spread {
enum class Mode { Serial, ZLanes, Warp32 };
inline Mode parseMode(const char* s) {
    if (s==NULL || std::string(s)=="serial") return Mode::Serial;
    if (std::string(s)=="z-lanes") return Mode::ZLanes;
    if (std::string(s)=="warp32") return Mode::Warp32;
    throw std::invalid_argument("OPENMM_HIPPO_D6_SPREAD_MODE must be unset, serial, z-lanes, or warp32");
}
inline const char* name(Mode m) {
    switch(m) {case Mode::Serial:return "serial";case Mode::ZLanes:return "z-lanes";case Mode::Warp32:return "warp32";}
    throw std::invalid_argument("unknown S6 spreading mode");
}
inline std::uint64_t sourceHash(const std::string& text) {
    std::uint64_t h=14695981039346656037ULL;
    for(unsigned char c:text){h^=c;h*=1099511628211ULL;}
    return h;
}
inline std::string formatFingerprint(std::uint64_t h) {
    std::ostringstream s;s.imbue(std::locale::classic());s<<"fnv1a64:"<<std::hex<<std::setw(16)<<std::setfill('0')<<h;return s.str();
}
struct Plan {
    Mode mode;int P,atoms;bool fixedPoint,doublePrecision;std::uint64_t sourceFingerprint;
    int threadsPerAtom() const {return mode==Mode::Serial?1:mode==Mode::ZLanes?P:32;}
    int blockSize() const {return mode==Mode::Serial?-1:128;}
    int workItems() const {return atoms*threadsPerAtom();}
};
inline Plan makePlan(Mode mode,int P,int atoms,bool fixedPoint,bool doublePrecision,const std::string& source) {
    name(mode);
    if(P<1 || P>32 || atoms<1 || source.empty() || (mode==Mode::Warp32 && 3*P>32))
        throw std::invalid_argument("invalid S6 support, atom count, source, or warp shuffle span");
    const int factor=mode==Mode::Serial?1:mode==Mode::ZLanes?P:32;
    if(atoms>std::numeric_limits<int>::max()/factor)
        throw std::invalid_argument("S6 launch work item count overflows int");
    return {mode,P,atoms,fixedPoint,doublePrecision,sourceHash(source)};
}
inline std::map<const void*,Plan>& registry(){static std::map<const void*,Plan> r;return r;}
inline std::mutex& registryMutex(){static std::mutex m;return m;}
inline void install(const void* owner,const Plan& plan) {
    if(owner==NULL)throw std::invalid_argument("ownerless S6 launch plan");
    std::lock_guard<std::mutex> lock(registryMutex());registry().erase(owner);registry().emplace(owner,plan);
}
inline Plan get(const void* owner) {
    std::lock_guard<std::mutex> lock(registryMutex());auto p=registry().find(owner);
    if(p==registry().end())
        throw std::runtime_error("S6 launch used before initialization");
    return p->second;
}
inline void release(const void* owner) {std::lock_guard<std::mutex> lock(registryMutex());registry().erase(owner);}
inline std::string evidence(const Plan& p) {
    std::ostringstream s;s.imbue(std::locale::classic());
    s<<"{\"mode\":\""<<name(p.mode)<<"\",\"P\":"<<p.P<<",\"atoms\":"<<p.atoms
     <<",\"threads_per_atom\":"<<p.threadsPerAtom()<<",\"block_size\":"<<p.blockSize()
     <<",\"requested_work_items\":"<<p.workItems()<<",\"updates_per_atom\":"<<p.P*p.P*p.P
     <<",\"fixed_point\":"<<(p.fixedPoint?"true":"false")<<",\"value_precision\":\""<<(p.doublePrecision?"float64":"float32")
     <<"\",\"source_fnv1a64\":\""<<formatFingerprint(p.sourceFingerprint)<<"\",\"multiplication_order\":\"((c6*thetaX)*thetaY)*thetaZ\"}";
    return s.str();
}
inline const char* zLanesSource() {return R"S6(
KERNEL void gridSpreadScalarEsp(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT weight,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT grid,
#else
        GLOBAL real* RESTRICT grid,
#endif
        real4 recipX, real4 recipY, real4 recipZ, GLOBAL const real* RESTRICT spreadCoeffs) {
    // Adjacent z lanes write adjacent grid elements; retain every old contribution and its multiplication order.
    for (unsigned int term = GLOBAL_ID; term < (unsigned int)NUM_ATOMS*ESP_DISP_ORDER; term += GLOBAL_SIZE) {
        const int atom = term/ESP_DISP_ORDER, iz = term%ESP_DISP_ORDER;
        const real c6 = weight[atom];
        if (c6 == 0) continue;
        const real4 pos = posq[atom];
        real thetaX[ESP_DISP_ORDER], thetaY[ESP_DISP_ORDER];
        real w = pos.x*recipX.x+pos.y*recipY.x+pos.z*recipZ.x;
        const int gx = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_X);
        for (int i=0; i<ESP_DISP_ORDER; i++)
            thetaX[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        w = pos.y*recipY.y+pos.z*recipZ.y;
        const int gy = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_Y);
        for (int i=0; i<ESP_DISP_ORDER; i++)
            thetaY[i] = espDispHorner(spreadCoeffs, i*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        w = pos.z*recipZ.z;
        const int gz = espDispGridIndex(&w, ESP_DISP_GRID_SIZE_Z);
        const real thetaZ = espDispHorner(spreadCoeffs, iz*ESP_DISP_POLY_ORDER, ESP_DISP_POLY_ORDER, w);
        int z = gz+iz;z -= (z>=ESP_DISP_GRID_SIZE_Z ? ESP_DISP_GRID_SIZE_Z : 0);
        for (int ix=0; ix<ESP_DISP_ORDER; ix++) {
            int x=gx+ix;x -= (x>=ESP_DISP_GRID_SIZE_X ? ESP_DISP_GRID_SIZE_X : 0);
            const real tx=c6*thetaX[ix];
            for (int iy=0; iy<ESP_DISP_ORDER; iy++) {
                int y=gy+iy;y -= (y>=ESP_DISP_GRID_SIZE_Y ? ESP_DISP_GRID_SIZE_Y : 0);
                const real txy=tx*thetaY[iy];
                const real add=txy*thetaZ;
                const int index=(x*ESP_DISP_GRID_SIZE_Y+y)*ESP_DISP_GRID_SIZE_Z+z;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                ATOMIC_ADD(&grid[index], (mm_ulong)realToFixedPoint(add));
#else
                ATOMIC_ADD(&grid[index], add);
#endif
            }
        }
    }
}
)S6";}
inline const char* warpSource() {return R"S6(
KERNEL void gridSpreadScalarEsp(GLOBAL const real4* RESTRICT posq, GLOBAL const real* RESTRICT weight,
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
        GLOBAL mm_ulong* RESTRICT grid,
#else
        GLOBAL real* RESTRICT grid,
#endif
        real4 recipX, real4 recipY, real4 recipZ, GLOBAL const real* RESTRICT spreadCoeffs) {
    const int lane=GLOBAL_ID%32;
    // Work groups are multiples of32; every active atom has a complete warp.
    for (int atom=GLOBAL_ID/32; atom<NUM_ATOMS; atom+=GLOBAL_SIZE/32) {
        const real c6=weight[atom];
        if (c6==0) continue; // warp-uniform
        const real4 pos=posq[atom];
        real wx=pos.x*recipX.x+pos.y*recipY.x+pos.z*recipZ.x;
        real wy=pos.y*recipY.y+pos.z*recipZ.y;
        real wz=pos.z*recipZ.z;
        const int gx=espDispGridIndex(&wx,ESP_DISP_GRID_SIZE_X);
        const int gy=espDispGridIndex(&wy,ESP_DISP_GRID_SIZE_Y);
        const int gz=espDispGridIndex(&wz,ESP_DISP_GRID_SIZE_Z);
        real theta=0;
        if(lane<3*ESP_DISP_ORDER) {
            const int axis=lane/ESP_DISP_ORDER, i=lane%ESP_DISP_ORDER;
            const real w=axis==0 ? wx : axis==1 ? wy : wz;
            theta=espDispHorner(spreadCoeffs,i*ESP_DISP_POLY_ORDER,ESP_DISP_POLY_ORDER,w);
        }
        const int stencil=ESP_DISP_ORDER*ESP_DISP_ORDER*ESP_DISP_ORDER;
        for(int tile=0; tile<stencil; tile+=32) {
            const int linear=tile+lane;
            const int j=linear<stencil ? linear : 0;
            const int ix=j/(ESP_DISP_ORDER*ESP_DISP_ORDER);
            const int iy=(j/ESP_DISP_ORDER)%ESP_DISP_ORDER, iz=j%ESP_DISP_ORDER;
            // All32 lanes participate even in the last partial stencil tile.
            const real thetaX=__shfl_sync(0xffffffffU,theta,ix,32);
            const real thetaY=__shfl_sync(0xffffffffU,theta,ESP_DISP_ORDER+iy,32);
            const real thetaZ=__shfl_sync(0xffffffffU,theta,2*ESP_DISP_ORDER+iz,32);
            const real tx=c6*thetaX;
            const real txy=tx*thetaY;
            const real add=txy*thetaZ;
            if(linear<stencil) {
                int x=gx+ix;x -= (x>=ESP_DISP_GRID_SIZE_X ? ESP_DISP_GRID_SIZE_X : 0);
                int y=gy+iy;y -= (y>=ESP_DISP_GRID_SIZE_Y ? ESP_DISP_GRID_SIZE_Y : 0);
                int z=gz+iz;z -= (z>=ESP_DISP_GRID_SIZE_Z ? ESP_DISP_GRID_SIZE_Z : 0);
                const int index=(x*ESP_DISP_GRID_SIZE_Y+y)*ESP_DISP_GRID_SIZE_Z+z;
#ifdef USE_FIXED_POINT_CHARGE_SPREADING
                ATOMIC_ADD(&grid[index],(mm_ulong)realToFixedPoint(add));
#else
                ATOMIC_ADD(&grid[index],add);
#endif
            }
        }
    }
}
)S6";}
inline std::string render(const std::string& input,Mode mode) {
    name(mode);if(mode==Mode::Serial)return input;
    const std::string anchor="KERNEL void gridSpreadScalarEsp(";
    const size_t begin=input.find(anchor);
    if(begin==std::string::npos || input.find(anchor,begin+anchor.size())!=std::string::npos)
        throw std::runtime_error("S6 spreading source anchor missing/duplicated");
    const size_t end=input.find("\n}\n",begin);
    if(end==std::string::npos)throw std::runtime_error("S6 spreading function end missing");
    const std::string replacement=mode==Mode::ZLanes?zLanesSource():warpSource();
    return input.substr(0,begin)+replacement.substr(1)+input.substr(end+3);
}
} // namespace hippoD6Spread
#endif
