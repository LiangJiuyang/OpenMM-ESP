"""Separate the change in the dipole coupling from the existing five-point error.
Double-precision A-21k on 15 stored input frames. No simulation or timing.
"""
from pathlib import Path
import os,tempfile,subprocess,sys,csv
import numpy as np
from assignment_validation import frames
from assignment_check import sp,Water,Operator,experiment,stencil,make_hybrid,check_basis,norm,rr
from static_particles import dotcos
from joint_tuning import DATA,bykey,matrices,validate_screen
OUT=DATA/'width_response.csv'
def vector(five,four,ref):
    a=(five-ref)/norm(ref)
    d=(four-five)/norm(ref)
    p=norm(a)
    q=norm(d)
    t=rr(four,ref)
    c=dotcos(a,d)
    assert abs(p*p+q*q+2*p*q*c-t*t)<1e-20
    return d,dict(P5=p,change=q,cosine=c,P4=t,cross=2*p*q*c)
def measure():
    designs=experiment('controls')
    records=sp.parse()
    check_basis('weighted')
    gpu=bykey('screen','initial')
    for i,(x,B,meta) in enumerate(frames()):
        np.testing.assert_allclose(B,np.eye(3)*B[0,0])
        s=Water(records,x,B[0,0],.9)
        warm=Operator(s,designs['rank5'])
        u,_,_=warm.solve()
        del warm
        ref=Operator(s,5.75/.9,144,16)
        y,_,_=ref.solve(u,tol=1e-11)
        F=ref.force(y)
        del ref,s
        water=Water(records,x,B[0,0],.6)
        first={}
        for j,design in enumerate(('rank5','charge5')):
            op=Operator(water,designs[design],90)
            alt=stencil(op,'weighted')
            hybrid=make_hybrid(op,alt)
            mu5,r5,_=op.solve(y,tol=1e-11)
            mu4,r4,_=hybrid.solve(y,tol=1e-11)
            assert hybrid.rhs is op.rhs
            D=water.sqrt
            Hv=(mu4-mu5)/D-D*op.coupled(mu4-mu5)
            C=D*(alt.mesh(mu4)-op.mesh(mu4))
            # Residual contribution, scaled by the common permanent field.
            mismatch=norm(Hv-C)/norm(D*op.rhs)
            assert mismatch<2.1e-11 and abs(mismatch)<=r5+r4+1.e-13
            F5=op.force(mu5)
            F4=hybrid.force(mu4)
            Ffix=hybrid.force(mu5)
            for k,(out,values) in enumerate([('multipole',(F5,F4,F)),('dipoles',(mu5,mu4,y))]):
                d,v=vector(*values)
                du,dg=[float(matrices(gpu[('ESP',60,90,2*j+l)])[1,i,k]) for l in (0,1)]
                if j==0:first[k]=d
                yield dict(**meta,fit=design,output=out,**v,r5=r5,r4=r4,
                        equation_mismatch=mismatch,change_vs_rank=rr(d,first[k]) if j else None,
                        direction_vs_rank=dotcos(d,first[k]) if j else None,
                        force_at_fixed_mu5=rr(Ffix,F) if k==0 else None,
                        gpu5=du,gpu4=dg)
            del op,alt,hybrid
        del water
def verify(rows):
    assert len(rows)==60
    measured=validate_screen('initial')
    for j in range(0,60,4):
        run=rows[j:j+4]
        assert [(a['fit'],a['output']) for a in run]==[(d,k) for d in ('rank5','charge5') for k in ('multipole','dipoles')]
        for i,v in enumerate(run):
            fit,axis=divmod(i,2)
            for p0,tag in enumerate(['gpu5','gpu4']):
                np.testing.assert_allclose(float(v[tag]),matrices(measured[('ESP',60,90,2*fit+p0)])[1,j//4,axis],rtol=0,atol=1.e-15)
            p,q,c,t=[float(v[x]) for x in ('P5','change','cosine','P4')]
            assert abs(p*p+q*q+2*p*q*c-t*t)<1e-20
            assert abs(2*p*q*c-float(v['cross']))<1.e-20
            assert 0<p<=1.e-4 and -1<=c<=1 and q>0
            assert abs(p-float(v['gpu5']))<1.e-6 and abs(t-float(v['gpu4']))<1.e-6
            assert float(v['equation_mismatch'])<2.1e-11
    return rows
def archived():
    with OUT.open(newline='') as f:
        return verify(list(csv.DictReader(f)))
if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        print('Verified',len(archived()),'vector decompositions')
        raise SystemExit
    with tempfile.TemporaryDirectory() as temp:
        lib=Path(temp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        sp.initialize(lib)
        writer=None
        for row in measure():
            if writer is None:
                writer=csv.DictWriter(sys.stdout,list(row))
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
