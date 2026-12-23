"""Compare the same transfer rules for each scalar profile on the selected A-21k meshes.
No timings, GPU, dynamics or additional selection. From the archive root, run
python3 reproducibility/cross_width.py --workers 2 --check
"""
from cross_operators import prepare,swap_window,frames,joint,sp,Water,Operator,rr
import cross_operators as cross
from assignment_check import make_hybrid,stencil
from seven_cutoffs import only
import os,subprocess,csv,argparse,tempfile,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
choices=((60,90),(70,84))
from origin_checks import single
order=('gauss0','gauss1','gauss2','rank','charge','single')
betas=(only('plan')['beta'][0],*joint.beta)

def process(item):
    idx,(x,B,meta)=item
    L=B[0,0]
    assert np.allclose(B,np.eye(3)*L)
    s=Water(cross.records,x,L,.9)
    y,_,_=Operator(s,cross.designs['rank5']).solve()
    ref=Operator(s,5.75/.9,144,16)
    u,_,_=ref.solve(y,tol=1.e-11)
    F=ref.force(u)
    del y,s,ref
    result=[]
    for r,n in choices:
        w=Water(cross.records,x,L,r/100)
        profiles=[b*100/r for b in betas]+[cross.designs[k+'5'] for k in ('rank','charge')]+[single()]
        for i,(key,p) in enumerate(zip(order,profiles)):
            op=Operator(w,p,n)
            if np.isscalar(p):op=swap_window(op,p,'fitted')
            four=stencil(op,'weighted')
            h=make_hybrid(op,four)
            assert h.rhs is op.rhs
            for width,test in [(5,op),(4,h)]:
                mu,res,it=test.solve(u,tol=1.e-11)
                f=test.force(mu)
                result.append(dict(snapshot=idx,**meta,rc_nm=r/100,N=n,scalar=key,
                       beta=betas[i] if i<3 else None,uu=width,
                       force=rr(f,F),dipole=rr(mu,u),residual=res))
            del op,four,h,test
        del w
    return result

def validate(rows):
    assert len(rows)==360
    s=joint.validate_screen('initial')
    for r,n in choices:
        for key in order:
            for width in [5,4]:
                arr=[v for v in rows if (round(float(v['rc_nm'])*100),int(v['N']),v['scalar'],int(v['uu']))==(r,n,key,width)]
                assert [int(v['snapshot']) for v in arr]==list(range(15))
                assert all(0<float(v['residual'])<1.e-11 and min(float(v['force']),float(v['dipole']))>0 for v in arr)
                if r==60 and key in ('rank','charge'):
                    k=('ESP',r,n,(key=='charge')*2+(width==4))
                    gpu=joint.matrices(s[k])[1,:,:2]
                    assert np.max(abs(gpu-np.array([[float(v['force']),float(v['dipole'])] for v in arr])))<2.e-7
    return rows

def archived():
    with (joint.DATA/'cross_width.csv').open() as f:return validate(list(csv.DictReader(f)))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--workers',type=int,default=1)
    opt=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                       str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=opt.workers,initializer=prepare,initargs=[lib]) as pool:
            rows=validate([v for result in pool.map(process,enumerate(frames())) for v in result])
        if opt.check:
            for a,b in zip(rows,archived()):
                for k in ('snapshot','scalar','N','uu'):assert str(a[k])==b[k]
                for k in ('force','dipole'):np.testing.assert_allclose(a[k],float(b[k]),rtol=1.e-5,atol=1.e-10)
            print('Verified',len(rows),'calculations')
        else:
            out=csv.DictWriter(sys.stdout,list(rows[0]))
            out.writeheader()
            out.writerows(rows)
if __name__=='__main__':main()
