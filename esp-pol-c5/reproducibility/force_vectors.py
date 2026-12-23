"""Test the entire output vector of the mixed-width calculation.
Re-read all 20 saved configurations, without dynamics, fitting or selection.
"""
from assignment_check import sp,Operator,Water,stencil,make_hybrid,norm,rr
from static_particles import dotcos
from joint_tuning import DATA,winners,beta
from concurrent.futures import ProcessPoolExecutor
import csv,os,sys,argparse,subprocess,tempfile
from pathlib import Path
import numpy as np

def init(lib):
    global profile,records,out
    sp.initialize(lib)
    assert winners()=={'ESP':('ESP',60,90,3),'PME':('PME',70,84,0)}
    profile=sp.experiment('controls')['charge5']
    records=sp.parse()
    out={}
    for k in ('ESP','PME','ref-120'):
        with np.load(DATA/'vectors'/(k+'.npz'),allow_pickle=False) as f:
            out[k]=f['vectors'][:,:2].copy()
            assert out[k].shape==(20,2,21480,3)

def compute(item):
    ix,x,B,z,t,s=item
    meta=dict(frame_index=ix,generator=str(z),time_ps=round(t),velocity_seed=int(s))
    L=B[0,0]
    assert np.allclose(B,np.eye(3)*L)
    water=Water(records,x,L,.60)
    orig=Operator(water,profile,90)
    method=make_hybrid(orig,stencil(orig,'weighted'))
    # Solve independently. Hold those four-point dipoles fixed in the negative control.
    u,e,_=method.solve(tol=1.e-11)
    F=method.force(u)
    omit=orig.force(u)
    change=omit-F
    projection=abs(np.sum(change*F))/norm(F)**2
    control=dict(**meta,correct_vs_gpu=rr(F,out['ESP'][ix,0]),omitted_vs_gpu=rr(omit,out['ESP'][ix,0]),
                 omitted_vs_cpu=rr(omit,F),relative_projection=projection,projection_cosine=dotcos(change,F))
    del method,orig,water
    pme=Operator(Water(records,x,L,.70),beta[0]/.70,84)
    v,p,_=pme.solve(tol=1.e-11)
    P=pme.force(v)
    del pme
    ref=Operator(Water(records,x,L,.9),5.75/.9,144,16)
    ur,r,_=ref.solve(u,tol=1.e-11)
    Fr=ref.force(ur)
    del ref
    result=[]
    for m,vector,res in [('ESP',(F,u),e),('PME',(P,v),p)]:
        for j,base in enumerate((Fr,ur)):
            X=vector[j]
            gpu=out[m][ix,j]
            gref=out['ref-120'][ix,j]
            result.append(dict(**meta,method=m,channel=('multipole','dipoles')[j],difference_over_gpu=rr(X,gpu),
                cpu_error=rr(X,base),gpu_error=rr(gpu,gref),cosine_errors=dotcos(X-base,gpu-gref),
                difference_between_references=rr(base,gref),scaled_residual=res,reference_residual=r))
    return result,control

def check(rows,ctrl):
    assert len(rows)==80 and len(ctrl)==20
    for i in range(20):
        block=rows[4*i:4*i+4]
        for j,v in enumerate(block):
            assert int(v['frame_index'])==i and v['method']==('ESP','PME')[j//2]
            assert v['channel']==('multipole','dipoles')[j%2]
            assert max(float(v[k]) for k in ['reference_residual','scaled_residual'])<1.02e-11
            assert 0<float(v['cosine_errors'])<=1.
            assert np.isclose(float(v['time_ps']),20*(i%5+1))
        c=ctrl[i]
        assert int(c['frame_index'])==i
        assert np.isclose(float(c['correct_vs_gpu']),float(block[0]['difference_over_gpu']))
        assert abs(abs(float(c['projection_cosine']))*float(c['omitted_vs_cpu'])-float(c['relative_projection']))<1.e-12
    return rows,ctrl

files=['output_vectors.csv','omitted_term.csv']
def archived():
    result=[]
    for path in files:
        with (DATA/path).open() as f:result.append(list(csv.DictReader(f)))
    return check(*result)
def frames():
    with np.load(DATA/'holdout.npz') as f:
        yield from zip(range(20),*(f[k] for k in ('positions_nm','box_vectors_nm','methods','times_ps','seeds')))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--save',type=Path,help='Write two CSV files into a fresh directory instead of checking the archive.')
    opt=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                       str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=opt.workers,initializer=init,initargs=[lib]) as pool:
            vals=list(pool.map(compute,frames()))
    V=check([x for block,c in vals for x in block],[c for block,c in vals])
    if opt.save:
        opt.save.mkdir(exist_ok=False,parents=True)
        for name,arr in zip(files,V):
            with (opt.save/name).open('x') as f:
                writer=csv.DictWriter(f,list(arr[0]))
                writer.writeheader()
                writer.writerows(arr)
    else:
        for arr,ref in zip(V,archived()):
            for v,r in zip(arr,ref):
                for k,x in v.items():
                    if isinstance(x,str):assert x==r[k]
                    elif 'residual' not in k:np.testing.assert_allclose(x,float(r[k]),rtol=2.e-5,atol=1.e-10)
        print('Verified 80 output vectors and 20 negative controls.')
if __name__=='__main__':main()
