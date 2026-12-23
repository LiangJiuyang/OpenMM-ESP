"""Relative origin of the two meshes and the two contributions to the dipole error.
The four-point induced coupling is used first with the reference permanent field
and then with the five-point permanent field. Use the same four-point coupling
for both solves. Apply the same origin change to deposition and interpolation.
"""
from relative_origin import sp,Water,Operator,make_hybrid,rr,base,prepare,inputs,shifted,DATA
from origin_checks import shifted as five_shift
from assignment_check import norm
from static_particles import dotcos
import relative_origin as offsets
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import copy,csv,os,sys,argparse,subprocess,tempfile
import numpy as np
phases=[0.,.25,.5,.75]

def process(item):
    idx,x,B,stage=item
    L=B[0,0]
    np.testing.assert_allclose(B,np.eye(3)*L)
    w=Water(base.records,x,L,.6)
    op=Operator(w,base.designs['charge5'],90)
    ref=Operator(Water(base.records,x,L,.9),5.75/.9,144,16)
    y,_,_=op.solve()
    u,r,_=ref.solve(y,tol=1.e-11)
    F=ref.force(u)
    ref_field=ref.rhs.copy()
    del ref
    rows=[]
    for v4 in phases:
        temp=shifted(op,[v4]*3)
        aux=copy.copy(temp)
        aux.rhs=ref_field
        uT,er,_=aux.solve(u,tol=1.e-11)
        t=(uT-u)/norm(u)
        for relative in [0.,.5]:
            v5=(v4+relative)%1
            five=op if v5==0 else five_shift(op,[2*v5]*3)
            h=make_hybrid(five,temp.uu)
            assert h.rhs is five.rhs and h.uu is aux.uu
            v,e,_=h.solve(u,tol=1.e-11)
            p=(v-uT)/norm(u)
            assert abs(norm(t+p)-rr(v,u))<1.e-14
            f=h.force(v)
            rows.append(dict(stage=stage,frame=idx,delta5=v5,delta4=v4,
                 geometry='staggered' if relative==0 else 'aligned',
                 force=rr(f,F),dipole=rr(v,u),permanent=norm(p),coupling=norm(t),
                 cosine=dotcos(p,t),cross_term=2*np.sum(p*t),
                 ref_residual=r,aux_residual=er,residual=e))
    return rows

def check(rows):
    ref=offsets.archived()
    assert len(rows)==len(ref)==280
    for i in range(35):
        for j in range(8):
            a=rows[8*i+j]
            assert a['stage']==ref[8*i]['stage'] and int(a['frame'])==int(ref[8*i]['frame'])
            assert float(a['delta4'])==phases[j//2]
            assert float(a['delta5'])==(phases[j//2]+.5*(j%2))%1.
            assert a['geometry']==('staggered' if j%2==0 else 'aligned')
            assert max(float(a[k]) for k in ['residual','aux_residual','ref_residual'])<1.02e-11
            t,p,c,e,cross=[float(a[k]) for k in ['coupling','permanent','cosine','dipole','cross_term']]
            assert abs(2*t*p*c-cross)<1.e-19 and abs(t*t+p*p+cross-e*e)<1.e-18
            if j%2:assert t==float(rows[i*8+j-1]['coupling'])
            if j in (0,5):
                for name in ['force','dipole']:
                    np.testing.assert_allclose(float(a[name]),float(ref[8*i+(7 if j else 0)][name]),atol=2.e-10)
    return rows
def archived():
    with (DATA/'origin_response.csv').open() as f:return check(list(csv.DictReader(f)))
def summary(rows):
    for stage in ['screen','later']:
        for v4 in phases:
            for geom in ['staggered','aligned']:
                subset=[a for a in rows if a['stage']==stage and float(a['delta4'])==v4 and a['geometry']==geom]
                assert len(subset)==(15 if stage=='screen' else 20)
                z=dict(stage=stage,delta5=float(subset[0]['delta5']),delta4=v4,geometry=geom)
                for k in ['force','dipole','permanent','coupling','cosine']:
                    vec=[float(a[k]) for a in subset]
                    z[k+'_min']=min(vec)
                    z[k+'_max']=max(vec)
                    if k in ('force','dipole'):z[k+'_fail']=sum(x>1.e-4 for x in vec)
                yield z
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
               str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=prepare,initargs=[lib]) as p:
            rows=[]
            for batch in p.map(process,inputs()):
                rows.extend(batch)
                if len(rows)%40==0:print('Frames',len(rows)//8,file=sys.stderr,flush=True)
    check(rows)
    if args.check:
        for a,b in zip(rows,archived()):
            for k in ['force','dipole','permanent','coupling','cosine']:np.testing.assert_allclose(a[k],float(b[k]),atol=3.e-10,rtol=1.e-5)
        print('Verified 35 frames, each with 4 grid translations and 2 relative origins')
    else:
        w=csv.DictWriter(sys.stdout,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':main()
