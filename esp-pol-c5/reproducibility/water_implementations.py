"""Whole-box force and torque checks for all seven implementations in Fig. 6.
The same 20 saved positions and overall site forces as the regression
test. No molecular subset is selected. No dynamics are generated.
"""
from water_outputs import DATA,water_groups,load_total
from implementation_controls import load_impl,times,indexed
import numpy as np

def evaluate():
    mass=water_groups().reshape(7160,3)
    norm=lambda a:np.linalg.norm(a.reshape(20,-1),axis=1)
    with np.load(DATA/'holdout.npz') as f:
        x=f['positions_nm'].reshape(20,7160,3,3)
        box=f['box_vectors_nm']
        info=list(zip(f['methods'],f['seeds'],f['times_ps']))
    side=box[:,0,0,None,None,None]
    np.testing.assert_allclose(box,side[:,0,:,:]*np.eye(3),atol=1.e-12)
    rel=x-x[:,:,0:1,:]
    rel-=side*np.rint(rel/side)
    assert norm(rel).size==20 and np.max(np.linalg.norm(rel,axis=-1))<.15
    centre=np.einsum('fmij,mi->fmj',rel,mass)/mass.sum(axis=1)[None,:,None]
    arm=rel-centre[:,:,None,:]
    np.testing.assert_allclose(np.einsum('fmij,mi->fmj',arm,mass),0,atol=2.e-14)
    def project(v):
        net=v.sum(axis=2)
        tau=np.cross(arm,v).sum(axis=2)
        np.testing.assert_allclose(tau,np.cross(rel,v).sum(axis=2)-np.cross(centre,net),atol=1.e-11)
        return v,net,tau
    for ident in 'CFEDABG':
        forces=load_impl(ident)[15:,2].copy().reshape(20,7160,3,3)
        output=project(forces)
        for tag,rc in [('common',120),('within',60)]:
            if tag=='within' and ident in 'ABG':continue  # Compare paths only at the common reference.
            ref=load_total('ref-'+str(rc))
            den=project(ref)
            dif=project(forces-ref)
            measures={}
            for name,y,xref,delta in zip(['site','net','torque'],output,den,dif):
                np.testing.assert_allclose(norm(y-xref),norm(delta),atol=1.e-10)
                measures[name]=norm(delta)/norm(xref)
            np.testing.assert_allclose(measures['site'],np.asarray(indexed('regression')[ident][tag])[15:,2],
                                       atol=1.e-14,rtol=1.e-12)
            for j,(method,seed,ps) in enumerate(info):
                yield dict(arm=ident,frame=j,reference_nm=rc/100,reference=tag,
                           generator=str(method),seed=int(seed),ps=round(float(ps)),
                           **{k:float(v[j]) for k,v in measures.items()})

def summary(rows):
    t=times()
    for arm in 'CFEDABG':
        for which in ('common','within'):
            if which=='within' and arm in 'ABG':continue
            def vals(ident,metric):
                selected=[v for v in rows if v['arm']==ident and v['reference']==which]
                assert [v['frame'] for v in selected]==list(range(20))
                return np.array([v[metric] for v in selected])
            q=dict(arm=arm,reference=which,n_frames=20,mean_ms=float(t[arm].mean()))
            for k in ('site','net','torque'):
                v=vals(arm,k)
                q['max_'+k]=float(max(v))
                change=100*(v/vals('C',k)-1)
                q['min_percent_change_'+k]=float(min(change))
                q['max_percent_change_'+k]=float(max(change))
            yield q

def net_projection():
    """Sum total and multipole forces separately over each of 7,160 water molecules."""
    water_groups()
    with np.load(DATA/'holdout.npz') as f:
        lab=list(zip(f['methods'],f['seeds'],f['times_ps']))
    def vectors(label):
        with np.load(DATA/'vectors'/(label+'.npz'),allow_pickle=False) as f:
            x=f['vectors'][:,[0,2]].reshape(20,2,7160,3,3)
        return x
    def norm(v):return np.linalg.norm(v.reshape(20,-1),axis=1)
    ref=vectors('ref-120')
    den=norm(ref[:,1].sum(axis=2))
    for path in ('PME','ESP'):
        x=vectors(path)
        err=x-ref
        terms=err.sum(axis=3)
        all_terms=terms[:,1]
        multipole=terms[:,0]
        remainder=all_terms-multipole
        np.testing.assert_allclose(remainder,((x[:,1]-x[:,0])-(ref[:,1]-ref[:,0])).sum(axis=2),atol=1.e-11)
        ratios=dict(atomic_multipole=norm(err[:,0])/norm(ref[:,0]),
                    molecular_total=norm(all_terms)/den,
                    multipole_component=norm(multipole)/den,
                    remainder=norm(remainder)/den,remainder_fraction=norm(remainder)/norm(all_terms))
        for j,(source,seed,t) in enumerate(lab):
            yield dict(method=path,frame=j,generator=str(source),seed=int(seed),time_ps=round(float(t)),
                       **{k:float(v[j]) for k,v in ratios.items()})

if __name__=='__main__':
    rows=list(evaluate())
    assert len(rows)==220
    common=[v for v in rows if v['reference']=='common']
    assert len(common)==140 and all(v['site']<1.e-4<min(v['net'],v['torque']) for v in common)
    for v in summary(rows):
        print(v['arm'],v['reference'],round(v['mean_ms'],4),
              *(round(v['max_'+k]*1e4,6) for k in ('site','net','torque')),
              *(round(v[t+'_percent_change_'+k],6) for k in ('net','torque') for t in ('min','max')))
