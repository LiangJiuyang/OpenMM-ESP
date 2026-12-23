"""Whole-box projection and context sensitivity of the existing A-21k outputs."""
import numpy as np
import implementation_controls as i

def sums():
    for label,file in [('PME','PME'),('ESP','ESP'),('common','ref-120')]:
        total=i.load(i.t.DATA/'vectors'/(file+'.npz'))[:,2]
        net=np.sum(total,axis=1)
        for j,z in enumerate(net):
            yield dict(arm=label,frame=j+1,net_x=z[0],net_y=z[1],net_z=z[2],
                net_norm=np.linalg.norm(z),norm_all=np.linalg.norm(total[j]))

def replay():
    for fname in ('failed.jsonl','failed2.jsonl','measurements.jsonl'):
        for r in i.records(fname):
            if r['kind']!='regression' or r['k'] not in 'AD':continue
            prev=np.array(r['previous'])
            assert prev.shape==(20,3)
            if fname=='failed.jsonl':
                assert np.array_equal((prev>1.e-6).sum(0),[1,1,10])
                assert np.array_equal(prev[:,2]>1.e-6,np.arange(20)>=10)
            else:assert prev.max()<1.55e-7
            for j,v in enumerate(prev):
                yield dict(record=fname,arm=r['k'],frame=j+1,force=v[0],dipole=v[1],total=v[2])

def continuous():
    saved=[r for r in i.records('failed.jsonl') if r.get('k')=='C']
    ref=i.load_impl('C')
    encoded=i.load(i.DATA/'vectors'/'C-one-context.npz')
    assert encoded.dtype==np.uint64
    x=np.bitwise_xor(ref.view(np.uint64),encoded).view(np.float64)
    assert i.t.hash_array(x)==next(r['array'] for r in saved if r['kind']=='array')==next(r['digest'] for r in saved if r['kind']=='regression')
    rel=i.relative(x,ref)
    delta=x-ref
    norms=lambda a: np.sqrt(np.sum(a*a,axis=(1,2)))
    total=norms(delta[:,2])
    multipole=norms(delta[:,0])
    remainder=norms(delta[:,2]-delta[:,0])
    np.testing.assert_allclose(remainder,norms((x[:,2]-x[:,0])-(ref[:,2]-ref[:,0])),atol=1.e-10)
    for j,(f,d,h) in enumerate(rel):
        yield dict(sequence=j+1,stage='initial' if j<15 else 'later',frame=j+1 if j<15 else j-14,force=f,dipole=d,total=h,
            norm_multipole=multipole[j],norm_total=total[j],norm_remainder=remainder[j],
            remainder_over_total=remainder[j]/total[j])
if __name__=='__main__':
    s=list(sums())
    for k in ['ESP','PME','common']:
        v=[x['net_norm'] for x in s if x['arm']==k]
        print(k,min(v),max(v))
    assert len(list(replay()))==120
    v=list(continuous())
    assert len(v)==35 and max(x['total'] for x in v[:25])<1.e-6
    for k in ['norm_total','norm_multipole','norm_remainder','remainder_over_total']:
        print(k,v[25][k],min(x[k] for x in v[26:]),max(x[k] for x in v[26:]))
