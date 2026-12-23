"""Whole-system forces on atomic sites and on the centres of mass of flexible waters."""
from xml.etree import ElementTree as ET
from functools import lru_cache
import numpy as np
from joint_tuning import DATA,methods,winners,metrics,seeds,rows,matrices,bykey
from static_particles import A

@lru_cache(None)
def water_groups():
    t=ET.parse(A/'system.xml')
    mass=np.array([float(x.get('mass')) for x in t.find('Particles')])
    assert mass.shape==(21480,) and np.all(mass.reshape(7160,3)==[15.999,1.008,1.008])
    assert len(t.find('Constraints'))==0
    bonds=t.find("./Forces/Force[@type='CustomBondForce']/Bonds")
    assert len(bonds)==14320
    objects={tuple(sorted((int(x.get('p1')),int(x.get('p2'))))) for x in bonds}
    assert objects=={(i,i+j) for i in range(0,21480,3) for j in (1,2)}
    assert t.find("./Forces/Force[@type='CMMotionRemover']").get("frequency")=="1"
    return mass
def load_total(k):
    with np.load(DATA/'vectors'/(k+'.npz'),allow_pickle=False) as f:
        return f['vectors'][:,2].copy().reshape(20,7160,3,3)
def differences():
    water_groups()
    norm=lambda x:np.linalg.norm(x.reshape(20,-1),axis=1)
    with np.load(DATA/'holdout.npz') as f:
        z=list(zip(f['seeds'],f['methods'],np.round(f['times_ps']).astype(int)))
    tests=bykey('screen','holdout')
    for name,k in winners().items():
        v=load_total(name)
        for index,(label,r) in enumerate([('within',k[1]),('common',120)]):
            ref=load_total('ref-'+str(r))
            err=v-ref
            rn,en=norm(ref),norm(err)
            rm,em=norm(ref.sum(axis=2)),norm(err.sum(axis=2))
            np.testing.assert_allclose(em,norm(v.sum(axis=2)-ref.sum(axis=2)),atol=1.e-10,rtol=1.e-12)
            np.testing.assert_allclose(en/rn,matrices(tests[k])[index,:,2],rtol=1.e-12,atol=1.e-15)
            np.testing.assert_allclose(em/rm,(en/rn)*(em/en)/(rm/rn),rtol=1.e-12)
            for j,(seed,generator,ps) in enumerate(z):
                yield dict(method=name,reference=label,reference_nm=r/100,seed=seed,generator=str(generator),ps=ps,
                     site_ref=rn[j],site_difference=en[j],site_error=en[j]/rn[j],
                     molecular_ref=rm[j],molecular_difference=em[j],molecular_error=em[j]/rm[j],
                     fraction_ref=rm[j]/rn[j],fraction_difference=em[j]/en[j])
def torques():
    """Torque of the total site forces about each flexible water's mass centre."""
    masses=water_groups().reshape(7160,3)
    with np.load(DATA/'holdout.npz') as f:
        xyz=f['positions_nm'].reshape(20,7160,3,3)
        boxes=f['box_vectors_nm']
        lab=list(zip(f['seeds'],f['methods'],np.round(f['times_ps']).astype(int)))
    side=boxes[:,0,0,None,None,None]
    np.testing.assert_allclose(boxes,side[:,0,:,:]*np.eye(3),atol=1.e-12)
    d=xyz-xyz[:,:,0:1,:]
    d-=side*np.rint(d/side)
    assert np.max(np.linalg.norm(d,axis=-1))<.15
    centre=(d*masses[None,:,:,None]).sum(axis=2,keepdims=True)/masses[0].sum()
    arm=d-centre
    def torque(v):
        tau=np.cross(arm,v).sum(axis=2)
        np.testing.assert_allclose(tau,np.cross(d,v).sum(axis=2)-np.cross(centre[:,:,0],v.sum(axis=2)),atol=1.e-11)
        return tau
    norm=lambda a:np.linalg.norm(a.reshape(20,-1),axis=1)
    for name,k in winners().items():
        x=load_total(name)
        for label,r in [('within',k[1]),('common',120)]:
            y=load_total('ref-'+str(r))
            q=torque(y)
            err=norm(torque(x)-q)
            den=norm(q)
            np.testing.assert_allclose(err,norm(torque(x-y)),atol=1.e-10)
            for j,(seed,generator,ps) in enumerate(lab):
                yield dict(method=name,reference=label,reference_nm=r/100,seed=seed,generator=str(generator),ps=ps,
                     torque_ref=den[j],torque_difference=err[j],torque_error=err[j]/den[j])
def preparation():
    mass=water_groups()
    for u in seeds:
        with np.load(DATA/('start-'+str(u)+'.npz')) as f:
            v=f['v']
        centre=mass@v/mass.sum()
        cm=.5*mass.sum()*(centre@centre)
        for r in rows('nve'):
            if r['seed']!=u:continue
            t=np.arange(101,dtype=float)
            energy=np.asarray(r['energies'])
            slopes=[np.polyfit(t[j:],energy[j:],1)[0]*1.e6/len(mass) for j in (0,1)]
            yield dict(seed=u,method=r['k'][0],com_speed_nm_ps=np.linalg.norm(centre),com_kinetic_kJ_mol=cm,
                 com_kinetic_J_mol_atom=1.e3*cm/len(mass),slope_all=slopes[0],slope_after_zero=slopes[1])
if __name__=='__main__':
    out=list(differences())
    assert len(out)==80
    for m in methods:
        for group in ('within','common'):
            a=[q for q in out if (q['method'],q['reference'])==(m,group)]
            print(m,group)
            for v in ('site_error','molecular_error','fraction_ref','fraction_difference'):
                y=np.asarray([s[v] for s in a])
                print(v,f'{min(y):.7g}--{max(y):.7g}')
    tau=list(torques())
    assert len(tau)==80
    for m in methods:
        z=[a['torque_error'] for a in tau if a['method']==m]
        print(m,'torque',min(z),max(z))
    for p in preparation():
        print(p['seed'],p['method'],*[round(float(p[k]),5) for k in ('com_kinetic_J_mol_atom','slope_all','slope_after_zero')])
