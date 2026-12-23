"""Apply to the staged A-21k source only. Retain the compiled P5 paths."""
from pathlib import Path
def one(s,x,y):
    assert s.count(x)==1,(x,s.count(x))
    return s.replace(x,y)
def host(s,h,header,fingerprint):
    ids='id=="A21-C5-Cs14.471-Cw12.432-P5-N60-q18-C5Window" && c->fingerprint=="fnv1a64:fe7f1fb2ad13991a"'
    header=one(header,ids,'(('+ids+') || (id=="A21ChargeFitC5" && c->fingerprint=="'+fingerprint+'"))')
    s=one(s,'#include "AmoebaC5Spline8.h"','#include "AmoebaC5Spline8.h"\n#include "ChargeTable.h"\n#include "P4Window.h"')
    s=one(s,'bool splineCoulomb = false;', '''bool splineCoulomb = false;
    bool chargeFit = false;
    mixed4 = (useESP && std::getenv("OPENMM_AMOEBA_ESP_MIX4") != nullptr);
    test4 = mixed4 && std::getenv("JOINT_TEST4") != nullptr;''')
    s=one(s,'amoebaC3P5::apply(*c3, espCoeffs);','''chargeFit = c3->source->fingerprint==chargeNearData::profileFingerprint;
            if (chargeFit && !splineCoulomb) throw OpenMMException("charge fit needs matching spline");
            amoebaC3P5::apply(*c3, espCoeffs);''')
    s=one(s,'const double* values = hippoC5NearData::values;','const double* values = chargeFit ? chargeNearData::values : hippoC5NearData::values;')
    s=one(s,'hippoC5NearData::tableFingerprint : "unused"','(chargeFit ? chargeNearData::tableFingerprint : hippoC5NearData::tableFingerprint) : "unused"')
    x=r'<< ",\"window_endpoint_order\":" << c3->source->windowSmoothness'
    s=one(s,x,x+r'''
                       << ",\"P_induced_pair\":" << (mixed4 ? 4 : 5)
                       << ",\"P_cross\":5,\"P4_readback\":" << (mixed4 ? "true" : "false")''')
    h=one(h,'    ComputeArray pmePhid;', '''    bool mixed4 = false, test4 = false;
    int jointProfileStep = 0;
    ComputeArray jG,jX,jY,jZ,jD,jP,jW0,jW1,jW2,jW3,jInv;
    ComputeKernel jCache,jConv,jField,jRecover,jSpread;
    ComputeArray pmePhid;''')
    # The two stencils use separate tables. Within a self convolution the same
    # integer shift in spread and gather cancels. Both use the original anchor.
    def copy(a,b):
        start=s.index(a)
        t=s[start:s.index(b,start+len(a))]
        for old,new in [('program->','jProg->'),('updateInducedReciprocalGeometryCacheKernel','jCache'),
            ('pmeSpreadInducedDipolesCachedGromacsKernel','jSpread'),('pmeInducedPotentialCachedKernel','jRecover'),('pmeInducedFieldCachedGromacsKernel','jField'),
            ('pmeConvolutionKernel','jConv'),('espInvModuliX','jInv'),('espInvModuliY','jInv'),('espInvModuliZ','jInv'),
            ('inducedGridIndexCache','jG'),('inducedThetaCache1','jX'),('inducedThetaCache2','jY'),('inducedThetaCache3','jZ'),
            ('espSpreadCoeffs','jW0'),('espSpreadDerCoeffs','jW1'),('espSpreadDer2Coeffs','jW2'),('espSpreadDer3Coeffs','jW3'),
            ('(pmePhid)','(jD)'),('(pmePhip)','(jP)')]:
            t=t.replace(old,new)
        return t
    init='''
        ComputeProgram jProg;
        if (mixed4) {
            if (!c3 || !splineCoulomb || !cc.getUseMixedPrecision() || cc.getNumContexts()!=1 ||
                  !useEspGromacsCachedSpread || !useEspGromacsCachedFieldRecover ||
                  !shouldUseAmoebaEspFusedIterativeField() || espOrder!=5 ||
                  gridSizeX!=gridSizeY || gridSizeX!=gridSizeZ || recipAtomStart || recipAtomCount!=numMultipoles)
                throw OpenMMException("mixed C5 needs mixed single-GPU cubic AMOEBA Mutual and cached kernels");
            jG.initialize<mm_int4>(cc,numMultipoles,"jG");
            jX.initialize(cc,4*numMultipoles,4*elementSize,"jX");
            jY.initialize(cc,4*numMultipoles,4*elementSize,"jY");
            jZ.initialize(cc,4*numMultipoles,4*elementSize,"jZ");
            jD.initialize(cc,10*numMultipoles,elementSize,"jD");
            jP.initialize(cc,10*numMultipoles,elementSize,"jP");
            auto check4 = [&](ComputeArray& a, const vector<float>& table, string name) {
                a.initialize(cc,table.size(),sizeof(float),name);
                a.upload(table);
                vector<float> v;
                a.download(v);
                if (v!=table) throw OpenMMException("P4 readback failed "+name);
            };
            check4(jInv,P4Window::inverse(gridSizeX),"jInv");
'''
    for i in range(4):
        init+=f'            check4(jW{i},vector<float>(P4Window::W{i},P4Window::W{i}+4*64*11),"jW{i}");\n'
    init+='''
            auto def4 = pmeDefines;
            def4["PME_ORDER"]="4";
            def4["AMOEBA_ESP_C3_SUBCELLS"]="64";
            def4["ESP_POLY_ORDER"]=def4["ESP_DER_POLY_ORDER"]=def4["ESP_DER2_POLY_ORDER"]=def4["ESP_DER3_POLY_ORDER"]="11";
            def4["ESP_ITER_SPREAD_BIN_BLOCK_SIZE"]=cc.intToString(getAmoebaEspBinnedIterSpreadBlockSize(4));
            jProg=cc.compileProgram(CommonAmoebaKernelSources::multipolePme,def4);
'''
    init+=copy('            updateInducedReciprocalGeometryCacheKernel = program','            pmeSpreadInducedDipolesCachedKernel = program')
    init+=copy('                pmeSpreadInducedDipolesCachedGromacsKernel = program','            }\n        }\n')
    init+=copy('        pmeConvolutionKernel = program','        pmeFixedPotentialKernel = program')
    init+=copy('            pmeInducedPotentialCachedKernel = program','            if (polarizationType')
    init+=copy('                    pmeInducedFieldCachedGromacsKernel = program','                }\n')
    init+='        }\n'
    x='program = cc.compileProgram(CommonAmoebaKernelSources::multipolePme, pmeDefines);'
    s=one(s,x,x+init)
    for a,b in [('pmeInducedForceKernel->addArg(pmePhid);','pmeInducedForceKernel->addArg(mixed4 ? jD : pmePhid);'),
                ('pmeInducedForceKernel->addArg(pmePhip);','pmeInducedForceKernel->addArg(mixed4 ? jP : pmePhip);')]:
        s=one(s,a,b)
    for old,new in [('pmeConvolutionKernel->setArg(4, mm_float4(a[0], b[1], c[2], 0));','if (mixed4) jConv->setArg(4, mm_float4(a[0], b[1], c[2], 0));'),
        ('pmeConvolutionKernel->setArg(5+i, recipBoxVectorsFloat[i]);','''if (mixed4) {
                    jConv->setArg(5+i,recipBoxVectorsFloat[i]);
                    jField->setArg(9+i,recipBoxVectorsFloat[i]);
                    jSpread->setArg(7+i,recipBoxVectorsFloat[i]);
                    jCache->setArg(5+i,boxVectors[i]);
                    jCache->setArg(8+i,recipBoxVectorsFloat[i]);
                }'''),
        ('updateInducedReciprocalGeometryCacheKernel->execute(cc.getNumAtoms());','if (mixed4) jCache->execute(cc.getNumAtoms());')]:
        s=one(s,old,old+'\n        '+new)
    x='auto runSpreadKernel = [&]() {'
    i=s.index(x,s.index('void CommonCalcAmoebaMultipoleForceKernel::computeInducedField()'))+len(x)
    s=s[:i]+'''
                if (mixed4) {
                    auto launch=getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount,4);
                    jSpread->execute(launch.totalThreads,launch.blockSize);
                    return;
                }'''+s[i:]
    s=one(s,'if (useEspBinnedIterSpread && espIterSpreadBinCount > (size_t) cc.getNumThreadBlocks())','if (mixed4 || (useEspBinnedIterSpread && espIterSpreadBinCount > (size_t) cc.getNumThreadBlocks()))')
    s=one(s,'pmeConvolutionKernel->execute(gridElements, 256);','(mixed4 ? jConv : pmeConvolutionKernel)->execute(gridElements, 256);')
    s=one(s,'getAmoebaEspGromacsCachedFieldLaunchInfo(recipAtomCount, espOrder)','getAmoebaEspGromacsCachedFieldLaunchInfo(recipAtomCount, mixed4 ? 4 : espOrder)')
    s=one(s,'pmeInducedFieldCachedGromacsKernel->execute(launch.totalThreads, launch.blockSize);','(mixed4 ? jField : pmeInducedFieldCachedGromacsKernel)->execute(launch.totalThreads, launch.blockSize);')
    # For single-device Mutual the initial induced potential is overwritten
    # before any use. Move this P5 transform to the end to obtain d+p for the
    # cross force. Keep the P4 Hessians in jD and jP for the mutual force.
    action='''            if (doPmeProfile)
                profileInitialInducedReciprocal += timeAndSync(cc, runInitialInducedReciprocal);
            else
                runInitialInducedReciprocal();'''
    s=one(s,action,'            if (!mixed4) {\n'+action+'\n            }')
    x='auto runFinalInducedPotentialRecover = [&]() {'
    s=one(s,x,x+'''
                if (mixed4) {
                    executeAmoebaEspInducedRecoverKernel(jRecover,cc.getNumAtoms());
                    return;
                }''')
    x='                runFinalInducedPotentialRecover();'
    s=one(s,x,x+'\n            if (mixed4) {\n'+action+'\n            }')
    x='        if (!multiGpuPrimaryOwnedDipoles || isPrimaryContext || distributedReciprocal) {'
    s=one(s,x,diagnostic+x)
    # Short, synchronized profiling windows in separate contexts only.
    s=one(s,'bool shouldProfileAmoebaPme() {\n    return false;', 'bool shouldProfileAmoebaPme() {\n    return std::getenv("JOINT_PROFILE")!=nullptr;')
    s=one(s,'const bool doPmeProfile = usePME && profilePmeEnabled && !pmeProfilePrinted;', 'const bool doPmeProfile = usePME && profilePmeEnabled && (++jointProfileStep>100) && (jointProfileStep<=132);')
    s=one(s,'std::cout << profile.str();','std::cout << profile.str() << std::flush;')
    x='    const bool doPmeProfile = usePME'
    s=one(s,x,'    double fixedFft=0, fixedSpread=0, cacheTime=0;\n'+x)
    a=s.index('            auto runFixedRecipSource = [&]()')
    b=s.index('            if (profilePmeActive)',a)
    t=s[a:b]
    fft='fft->execFFT(pmeGrid1, pmeGrid2, true);'
    assert t.count(fft)==2
    t=t.replace(fft,'if(profilePmeActive) fixedFft+=timeAndSync(cc,[&](){'+fft+'}); else '+fft)
    x='executeAmoebaEspFixedSpreadKernel(pmeSpreadFixedMultipolesKernel, cc.getNumAtoms());'
    t=t.replace(x,'if(profilePmeActive) fixedSpread+=timeAndSync(cc,[&](){'+x+'}); else '+x)
    s=s[:a]+t+s[b:]
    x='''        if (useEspInducedGeometryCache)
            updateInducedReciprocalGeometryCacheKernel->execute(cc.getNumAtoms());
        if (mixed4) jCache->execute(cc.getNumAtoms());'''
    s=one(s,x,'        auto updateCaches=[&](){\n'+x+'\n        };\n        if(profilePmeActive) cacheTime=timeAndSync(cc,updateCaches); else updateCaches();')
    x='<< "amoeba_pme_profile_fixed_direct_ms="'
    s=one(s,x,r'''<< "amoeba_pme_profile_fixed_fft_ms=" << 1000.0*fixedFft << "\n"
                << "amoeba_pme_profile_fixed_spread_ms=" << 1000.0*fixedSpread << "\n"
                << "amoeba_pme_profile_cache_ms=" << 1000.0*cacheTime << "\n"
                '''+x)
    return s,h,header

diagnostic=r'''        if (test4) {
            test4=false;
            vector<float> d,p;
            vector<long long> fd,fp,t1,t2;
            inducedDipole.download(d); inducedDipolePolar.download(p);
            inducedField.download(fd); inducedFieldPolar.download(fp);
            int n=cc.getNumAtoms(), stride=cc.getPaddedNumAtoms();
            vector<float> u(d.size(),0),v(p.size(),0);
            for (int i=0;i<3*n;i++) {
                u[i]=0.002*std::sin(0.37*i+0.13);
                v[i]=0.002*std::cos(0.17*i+0.71);
            }
            inducedDipole.upload(u); inducedDipolePolar.upload(v);
            cc.clearBuffer(inducedField); cc.clearBuffer(inducedFieldPolar);
            runReciprocalField();
            inducedField.download(t1); inducedFieldPolar.download(t2);
            double a=0,b=0,x=0,y=0,e=0,f=0;
            for (int i=0;i<3*n;i++) {
                int j=i/3+(i%3)*stride;
                double h=t1[j]/4294967296., k=t2[j]/4294967296.;
                a+=u[i]*k; b+=v[i]*h;
                x+=u[i]*u[i]; y+=v[i]*v[i]; e+=h*h; f+=k*k;
            }
            double defect=std::abs(a-b)/(sqrt(x*f)+sqrt(y*e));
            if (!(defect<2e-6 && x*f*y*e>0)) throw OpenMMException("P4 reciprocity failed");
            std::cerr<<"JOINT_RECIP "<<std::setprecision(16)<<a<<" "<<b<<" "<<defect<<std::endl;
            inducedDipole.upload(d); inducedDipolePolar.upload(p);
            inducedField.upload(fd); inducedFieldPolar.upload(fp);
        }
'''
