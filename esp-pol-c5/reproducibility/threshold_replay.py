"""Re-evaluate the four settings that passed one output in the second GPU screen.
All inputs and saved references are fixed. These calculations do not alter selection.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import subprocess,os,sys,tempfile,argparse,csv
import numpy as np
from assignment_validation import frames
from assignment_check import sp,Water,Operator,make_hybrid,stencil,rr
import joint_tuning as jt
import implementation_controls as ctr

path=jt.DATA/'threshold_replay.csv'

def cases():
    selected={k:v for k,v in jt.validate_screen('initial').items() if sum(jt.maxima(v)[:2]<=jt.target)==1}
    assert set(selected)=={('PME',60,108,0),('PME',70,84,1),('ESP',60,90,1),('ESP',70,72,1)}
    return selected

def init(lib):
    global saved,records,profile,gpu
    sp.initialize(lib)
    records=sp.parse()
    profile=sp.experiment('controls')['rank5']
    gpu=cases()
    saved={}
    for r in [60,70,120]:
        raw=ctr.load(ctr.DATA/'vectors'/f'initial-{r}.npz')
        event,=[v for v in jt.rows('reference','initial') if v['k']==r]
        assert jt.hash_array(raw)==event['sha256']==ctr.indexed('reference')[r]['sha256']
        assert raw.shape==(15,3,21480,3)
        saved[r]=raw[:,:2].copy()

def run(item):
    j,(x,B,meta)=item
    L=B[0,0]
    np.testing.assert_allclose(B,np.eye(3)*L)
    ref=Operator(Water(records,x,L,.9),5.75/.9,144,16)
    u,er,_=ref.solve(saved[120][j,1],tol=1.e-12)
    F=ref.force(u)
    del ref
    rows=[]
    for k,v in sorted(gpu.items()):
        name,r,n,idx=k
        rc=r/100
        system=Water(records,x,L,rc)
        if name=='PME':
            method=Operator(system,jt.beta[idx]/rc,n,5)
        else:
            p=Operator(system,profile,n)
            method=make_hybrid(p,stencil(p,'weighted'))
            del p
        mu,e,_=method.solve(u,tol=1.e-12)
        force=method.force(mu)
        for ref_nm,refdata,field in [(rc,saved[r][j],'within'),(1.20,saved[120][j],'common'),(.90,(F,u),None)]:
            rows.append(dict(index=j,**meta,**jt.fields(k),ref_nm=ref_nm,ref_residual=er if not field else None,
                        residual=e,gpu_force=v[field][j][0] if field else None,gpu_dipole=v[field][j][1] if field else None,
                        cpu_force=rr(force,refdata[0]),cpu_dipole=rr(mu,refdata[1])))
        del method,system
    return rows

def check(rows):
    selected=cases()
    index={k[:3]:v for k,v in selected.items()}
    assert len(rows)==len(set((v['index'],v['method'],v['N'],v['ref_nm']) for v in rows))==180
    for v in rows:
        j=int(v['index'])
        rc=round(float(v['rc_nm'])*100)
        r=round(float(v['ref_nm'])*100)
        t=index[v['method'],rc,int(v['N'])]
        assert r in (rc,90,120) and 0<=j<15
        assert max(float(v['residual']),float(v['ref_residual'] or 0))<1.02e-12
        if r!=90:
            np.testing.assert_allclose([float(v[k]) for k in ('gpu_force','gpu_dipole')],
                                       t['common' if r==120 else 'within'][j][:2],rtol=1.e-12,atol=0.)
        assert max(float(v[k]) for k in ('cpu_force','cpu_dipole'))>jt.target
    return rows

def archived():
    with path.open() as f:return check(list(csv.DictReader(f)))

def summary(rows):
    for m,r,n,b in sorted(cases()):
        for r0 in [r,120,90]:
            z=[a for a in rows if a['method']==m and int(a['N'])==n and round(float(a['ref_nm'])*100)==r0]
            assert len(z)==15
            for path in ['cpu','gpu']:
                if path=='gpu' and r0==90:continue
                out=dict(method=m,cutoff_nm=r/100,N=n,reference_nm=r0/100,platform=path,n=len(z))
                for q in ['force','dipole']:
                    arr=[float(a[path+'_'+q]) for a in z]
                    out[q+'_max']=max(arr)
                    out[q+'_failures']=sum(w>jt.target for w in arr)
                yield out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        lib=Path(folder)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                       str(Path(__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        rows=[]
        with ProcessPoolExecutor(max_workers=args.workers,initializer=init,initargs=[lib]) as pool:
            for block in pool.map(run,enumerate(frames())):
                rows.extend(block)
                print('Frame',block[0]['index'],file=sys.stderr,flush=True)
    check(rows)
    if args.check:
        for u,v in zip(rows,archived()):
            for k in ['method','N','index','ref_nm']:assert str(u[k])==v[k]
            for k in ['cpu_force','cpu_dipole']:np.testing.assert_allclose(u[k],float(v[k]),rtol=1.e-6,atol=1.e-12)
    else:
        w=csv.DictWriter(sys.stdout,list(rows[0]));w.writeheader();w.writerows(rows)
    for v in summary(rows):print(v,file=sys.stderr)
