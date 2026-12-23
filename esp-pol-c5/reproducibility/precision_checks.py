"""Replay the stored four-point table and path C output differences.
Uses only archived arrays. Polynomial limits are evaluated in binary64.
"""
import numpy as np
import implementation_controls as ctrl
import joint_tuning as jt

def p4_joins():
    header=(jt.DATA/'P4Window.h').read_text()
    powers=np.arange(10,-1,-1)
    for order in range(3):
        s=header.split(f'float W{order}[]={{')[1].split('}')[0]
        coeff=np.fromstring(s.replace('F',''),sep=',',dtype='f').reshape(4,64,11)
        if order:
            assert np.all(coeff[:,:,0]==0)
            np.testing.assert_array_equal(coeff[:,:,1:],previous[:,:,:-1]*powers[:-1].astype('f')*64)
        previous=coeff
        # Align the two stencils by physical site, adding a zero to each
        # side at the wrap where the support moves by one grid point.
        left=coeff.astype('d')@(0.5**powers)
        right=coeff.astype('d')@((-0.5)**powers)
        d=np.zeros((5,64))
        d[:4,:-1]=left[:,:-1]-right[:,1:]
        d[:,-1]=np.r_[left[:,-1],0]-np.r_[0,right[:,0]]
        for j in range(64):
            yield dict(order=order,join=j+1,phase=(j+1)/64,shifted=j==63,
                       lane_max=np.max(abs(d[:,j])),norm=np.linalg.norm(d[:,j]),
                       **{f'lane{i}':w for i,w in enumerate(d[:,j])})

def vector_changes():
    two=ctrl.load_impl('C')
    bits=ctrl.load(ctrl.DATA/'vectors'/'C-one-context.npz')
    one=np.bitwise_xor(two.view(np.uint64),bits).view(np.float64)
    del bits
    expected,=[r for r in ctrl.records('failed.jsonl') if r.get('k')=='C' and r['kind']=='array']
    assert jt.hash_array(one)==expected['array']
    assert one.shape==two.shape==(35,3,21480,3)
    with np.load(jt.DATA/'holdout.npz') as f:
        seeds,times,methods=f['seeds'],f['times_ps'],f['methods']
    assert seeds.tolist()==[837291]*10+[164703]*10
    assert methods.tolist()==(['ESP']*5+['PME']*5)*2
    np.testing.assert_allclose(times,[20.,40.,60.,80.,100.]*4,rtol=0,atol=1e-9)
    def norm(p):
        return np.linalg.norm(p.reshape(20,3,-1),axis=2)
    delta=norm(one[15:]-two[15:])
    for rc in (60,120):
        ref=ctrl.load(jt.DATA/'vectors'/f'ref-{rc}.npz')
        den=norm(ref)
        e2=norm(two[15:]-ref)
        e1=norm(one[15:]-ref)
        for j in range(20):
            for k,label in enumerate(jt.metrics):
                yield dict(sequence=j+16,later_index=j,seed=int(seeds[j]),method=str(methods[j]),
                           time_ps=float(times[j]),reference_nm=rc/100,output=label,
                           one_error=e1[j,k]/den[j,k],two_error=e2[j,k]/den[j,k],
                           difference_norm=delta[j,k],ref_norm=den[j,k],error_norm=e2[j,k],
                           over_reference=delta[j,k]/den[j,k],over_error=delta[j,k]/e2[j,k])

if __name__=='__main__':
    joins=list(p4_joins())
    data=list(vector_changes())
    assert len(joins)==192 and len(data)==120
    for i in range(3):
        print('W',i,'max absolute mismatch',max(r['lane_max'] for r in joins if r['order']==i))
    for rc in (.6,1.2):
        for name in jt.metrics:
            rows=[r for r in data if r['reference_nm']==rc and r['output']==name]
            assert len(rows)==20
            r=max(rows,key=lambda r:r['over_error'])
            print(rc,name,'sequence',r['sequence'],'relative to reference',r['over_reference'],
                  'relative to error',r['over_error'],'other max',max(x['over_error'] for x in rows if x is not r))
