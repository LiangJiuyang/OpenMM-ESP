"""Post hoc contrasts of existing A-21k queries at fixed settings.

No timing or simulation. Compare every stored path to the same 1.20 nm
reference on 35 configurations. Check representation of the archived
coordinates as a diagnostic of static replay, outside the accuracy screen.
"""
import numpy as np
import implementation_controls as ctrl

def path_comparisons():
    ref=np.concatenate((ctrl.load(ctrl.DATA/'vectors'/'initial-120.npz'),
                        ctrl.load(ctrl.t.DATA/'vectors'/'ref-120.npz')))
    assert ref.shape==(35,3,21480,3)
    errors={}
    for arm in ctrl.ARMS:
        v=ctrl.relative(ctrl.load_impl(arm),ref)
        np.testing.assert_allclose(v,ctrl.indexed('regression')[arm]['common'],rtol=1.e-11,atol=1.e-14)
        errors[arm]=np.c_[v,v[:,:2].max(axis=1)]
    for arm,values in errors.items():
        for j,t in enumerate(values):
            out=dict(arm=arm,sequence=j+1,batch='initial' if j<15 else 'later',reference_nm=1.2)
            for k,key in enumerate(('force','dipoles','total','joint')):
                out[key]=t[k]
                for baseline in ('A','D'):
                    out[key+'_over_'+baseline]=t[k]/errors[baseline][j,k]
            yield out

def replay_positions():
    with np.load(ctrl.t.DATA/'holdout.npz') as f:
        pos=f['positions_nm']
        box=f['box_vectors_nm']
    assert pos.shape==(20,21480,3) and box.shape==(20,3,3)
    lengths=np.diagonal(box,axis1=1,axis2=2)
    assert np.all(lengths>0) and np.all(box==np.eye(3)*lengths[:,None,:])
    # Use the recorded coordinates, without wrapping or editing the inputs.
    outside=np.any((pos<0)|(pos>=lengths[:,None,:]),axis=2)
    two=ctrl.load_impl('C')
    xor=ctrl.load(ctrl.DATA/'vectors'/'C-one-context.npz')
    one=np.bitwise_xor(two.view(np.uint64),xor).view(np.float64)
    expected,=[r for r in ctrl.records('failed.jsonl') if r.get('k')=='C' and r['kind']=='array']
    assert ctrl.t.hash_array(one)==expected['array']
    diff2=np.square(one[15:]-two[15:]).sum(3)
    for j,mask in enumerate(outside):
        out=dict(sequence=j+16,atoms=len(mask),inside=int(sum(~mask)),outside=int(sum(mask)),
                 outside_fraction=mask.mean())
        for k,key in enumerate(('force','dipoles','total')):
            total=diff2[j,k].sum()
            out[key+'_change2']=total
            out[key+'_outside_fraction']=diff2[j,k,mask].sum()/total
        yield out

if __name__=='__main__':
    data=list(path_comparisons())
    assert len(data)==245
    for arm in ctrl.ARMS:
        rows=[r for r in data if r['arm']==arm]
        print(arm,'smaller than A in',*[sum(r[k+'_over_A']<1 for r in rows)
               for k in ('force','dipoles','total','joint')])
        vals=[r['joint_over_D'] for r in rows]
        print('Joint error relative to D',min(vals),max(vals))
    samples=list(replay_positions())
    assert len(samples)==20
    for r in samples:
        print(r['sequence'],r['outside'],r['force_outside_fraction'],r['total_outside_fraction'])
