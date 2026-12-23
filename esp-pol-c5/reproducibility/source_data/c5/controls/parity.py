"""Implementation controls for the A-21k Mutual experiment only.
The input is the verified two-window source tree. Neither scalar is changed.
"""
from pathlib import Path
import hashlib

def one(s,x,y):
    assert s.count(x)==1,(x,s.count(x))
    return s.replace(x,y)

def blocks(k):
    assert hashlib.sha256(k.encode()).hexdigest()=='7d25f7a08ca69e3c71baa1b70f732b27fb93ba425bfe9a59cda1f3818203ba86'
    lines=k.splitlines()
    def block(i,j):return '\n'.join(lines[i-1:j])+'\n'
    # Fill the geometry cache with the native PME index, origin, and spline convention.
    g=block(1112,1116).rstrip().rstrip(',')+') {\n    real array[PME_ORDER*PME_ORDER];\n'
    g+=block(1119,1127)
    for start in [1525,1543,1561]:
        g+=block(start,start)+block(start+5,start+8)+block(start+16,start+16)
    g+=block(1143,1452)
    assert g.count('computeBSplinePoint(')==3 and 'computeEsp' not in g
    f=block(2759,3218)
    assert f.count('(real) ESP_SELF_DIPOLE_FIELD_SCALE;')==2
    f=f.replace('(real) ESP_SELF_DIPOLE_FIELD_SCALE;', '(4/(real) 3)*(EWALD_ALPHA*EWALD_ALPHA*EWALD_ALPHA)/SQRT_PI;')
    # 16 active transverse lanes instead of 25. The PME_ORDER loop still has four iterations.
    w=block(1278,1452)
    assert w.count('#if PME_ORDER == 5')>=5
    w=one(w,'gridSpreadInducedDipolesCachedGromacs(','ctrlSpread32(').replace('#if PME_ORDER == 5','#if 1')
    return g+f,w

def apply(s,h,k):
    pme,warp=blocks(k)
    field='    bool mixed4 = false, test4 = false;'
    h=one(h,field,field+'''
    bool ctrlSpline=false, ctrlOmit=false, ctrl32=false, ctrlRecord=false;
    char ctrlSetting='Z';''')
    x='    useEspInducedGeometryCache = (useESP && shouldUseAmoebaEspInducedGeometryCache());'
    s=one(s,x,'''    if (const char* variant=std::getenv("C5_CTRL")) {
        if (string(variant).size()!=1 || variant[0]<'A' || variant[0]>'G')
            throw OpenMMException("unknown C5 control");
        ctrlSetting=variant[0];
        ctrlSpline=ctrlSetting=='B' || ctrlSetting=='G';
        ctrl32=ctrlSetting=='E';
        ctrlOmit=ctrlSetting=='F' || ctrlSetting=='G';
        ctrlRecord=std::getenv("C5_RECORD")!=nullptr;
        if (!usePME || useESP!=(ctrlSetting!='A' && !ctrlSpline) ||
            (useESP && !chargeFit) || mixed4!=(ctrlSetting=='D' || ctrl32) ||
            cc.getNumContexts()!=1 || !cc.getUseMixedPrecision() || numMultipoles!=21480 ||
            polarizationType!=AmoebaMultipoleForce::Mutual || maxInducedIterations<1)
            throw OpenMMException("unexpected C5 control path");
        if(ctrlSpline) espOrder=PmeOrder;
    }
    useEspInducedGeometryCache = ctrlSpline || (useESP && shouldUseAmoebaEspInducedGeometryCache());''')
    assert s.count('useESP && useEspInducedGeometryCache')==5
    s=s.replace('useESP && useEspInducedGeometryCache','(useESP || ctrlSpline) && useEspInducedGeometryCache')
    s=one(s,'(useESP && espOrder == 5 ? 32 :','((useESP || ctrlSpline) && espOrder == 5 ? 32 :')
    # Same array sizes on both cached five-point paths.
    a=s.index('            if (useEspInducedGeometryCache) {\n                inducedGridIndexCache.initialize')
    b=s.index('        }\n        pmePhi.initialize',a)
    s=s[:a]+'        }\n'+s[a:b]+s[b+10:]
    a=s.index('            updateInducedReciprocalGeometryCacheKernel->addArg(espSpreadCoeffs);')
    b=s.index('            pmeSpreadInducedDipolesCachedKernel =',a)
    s=s[:a]+'            if (useESP) {\n'+s[a:b]+'            }\n'+s[b:]
    x='        program = cc.compileProgram(CommonAmoebaKernelSources::multipolePme, pmeDefines);'
    # Append exactly the transfer kernels to the Gaussian program and retain its
    # original direct, permanent, convolution, force, and reciprocal self terms.
    s=one(s,x,'''        if(ctrlSetting!='Z'){
            const int p=mixed4 ? 4 : 5;
            const bool c=useEspInducedGeometryCache;
            if(useEspBinnedIterSpread || (c && (!useEspGromacsCachedSpread ||
                !useEspGromacsCachedFieldRecover || !shouldUseAmoebaEspFusedIterativeField())) ||
                ctrlOmit && (!c || mixed4) || gridSizeX!=gridSizeY || gridSizeX!=gridSizeZ ||
                gridSizeX!=(useESP ? 90:84) || recipAtomStart || recipAtomCount!=numMultipoles)
                throw OpenMMException("C5 control requires single-device Mutual with expected thread layout");
            int lanes=c ? getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount,ctrl32?5:p).threadsPerAtom:1;
            int recover=c ? getAmoebaEspGromacsCachedFieldLaunchInfo(recipAtomCount,p).threadsPerAtom:1;
            cerr << "C5_LAYOUT " << ctrlSetting << " " << p << " " << (int)c << " " << lanes << " " << recover << " " << (int)ctrlOmit << " " << (int)useEspBinnedIterSpread << endl;
        }
        if (ctrlSpline) {
            string code=CommonAmoebaKernelSources::multipolePme;
            code+=R"cached(
'''+pme+''')cached";
            program=cc.compileProgram(code,pmeDefines);
        } else {
'''+x+'''
        }''')
    x='            jProg=cc.compileProgram(CommonAmoebaKernelSources::multipolePme,def4);'
    s=one(s,x,'''            if (ctrl32) {
                string code=CommonAmoebaKernelSources::multipolePme;
                code+=R"layout(
'''+warp+''')layout";
                jProg=cc.compileProgram(code,def4);
            } else {
'''+x+'''
            }''')
    s=one(s,'jSpread = jProg->createKernel("gridSpreadInducedDipolesCachedGromacs");',
        'jSpread = jProg->createKernel(ctrl32 ? "ctrlSpread32":"gridSpreadInducedDipolesCachedGromacs");')
    s=one(s,'auto launch=getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount,4);',
        'auto launch=getAmoebaEspGromacsCachedLaunchInfo(recipAtomCount,ctrl32 ? 5 : 4);')
    # With a single device in Mutual mode the first call clears the induced
    # grid and overwrites the reciprocal result before any consumer. The fused
    # path always recovers the final full potential after the iterations.
    s=one(s,'            if (!mixed4) {','            if (!mixed4 && !ctrlOmit) {')
    x='            if (converged)\n                break;\n        }\n        if ((useESP || ctrlSpline) && useEspInducedGeometryCache'
    s=one(s,x,'''            if (ctrlRecord && (converged || i+1==maxInducedIterations))
                cerr << "C5_ITER " << i+1 << " " << (int)converged << endl;
'''+x)
    return s,h
