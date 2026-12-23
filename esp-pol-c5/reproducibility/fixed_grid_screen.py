"""Compare the post hoc CPU operators to the original five screening frames.
Runs the same choices as fixed_grid_replay.py on archived coordinates 15 to 19.
"""
import argparse,csv,os,sys,subprocess,tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import fixed_grid_replay as replay
from fixed_grid_replay import Water, Operator, sp, rr, SETTINGS, DATA, read

def first():
    with np.load(sp.A/'frames.npz') as f:
        yield from zip(f['indices'],f['positions_nm'],f['box_vectors_nm'])

def compute(item):
    frame,x,B=item
    L=B[0,0]
    np.testing.assert_allclose(B,np.eye(3)*L)
    water=Water(replay.records,x,L,.9)
    warm=Operator(water,replay.split,60,5)
    y,_,_=warm.solve()
    del warm
    ref=Operator(water,5.75/.9,144,16)
    u,r,_=ref.solve(y,tol=1.e-11)
    F=ref.force(u)
    del ref
    rows=[]
    for name,n in SETTINGS:
        op=Operator(water,replay.alpha if name=='PME' else replay.split,n,5)
        v,e,_=op.solve(u,tol=1.e-11)
        f=op.force(v)
        rows.append(dict(frame=int(frame),method=name,N=n,force_cpu=rr(f,F),
                         dipole_cpu=rr(v,u),residual=e,ref_residual=r))
        del op
    return rows

def screening(records):
    assert len(records)==20
    scan={(int(v['frame']),v['method'],int(v['grid'])):v for v in read('scan_frames') if v['study']=='mesh'}
    for j,x in enumerate(records):
        m,n=SETTINGS[j%4]
        i=15+j//4
        assert (int(x['frame']),x['method'],int(x['N']))==(i,m,n)
        assert max(float(x['residual']),float(x['ref_residual']))<1.02e-11
        v=scan[i,m,n]
        a,b=float(x['force_cpu']),float(x['dipole_cpu'])
        c,d=float(v['affected_force']),float(v['induced_dipoles'])
        yield dict(**x,force_gpu=c,dipole_gpu=d,absolute_force_gap=abs(a-c),absolute_dipole_gap=abs(b-d))

def archived():
    with (DATA/'fixed_grid_screen.csv').open() as f:
        return list(screening(list(csv.DictReader(f))))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--check',action='store_true')
    opt=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
               str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=opt.workers,initializer=replay.init,initargs=[lib]) as pool:
            rows=[v for group in pool.map(compute,first()) for v in group]
    trials=list(screening(rows))
    if opt.check:
        for t,v in zip(trials,archived()):
            for q in ['force_cpu','dipole_cpu']:
                np.testing.assert_allclose(t[q],float(v[q]),atol=3.e-10,rtol=1.e-5)
        print('Verified 20 screening calculations')
    else:
        writer=csv.DictWriter(sys.stdout,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':main()
