"""Effect of reading archived coordinates through one or two contexts.
All-atom and all-water errors for C. These are static queries, not MD steps.
"""
import numpy as np
import implementation_controls as ctrl
from water_outputs import water_groups
from replay_diagnostics import continuous

def evaluate():
    water_groups()
    two=ctrl.load_impl('C')
    bits=ctrl.load(ctrl.DATA/'vectors'/'C-one-context.npz')
    one=np.bitwise_xor(two.view(np.uint64),bits).view(np.float64)
    del bits
    assert one.shape==two.shape==(35,3,21480,3)
    expected=[r for r in ctrl.records('failed.jsonl') if r.get('k')=='C' and r['kind']=='array']
    assert len(expected)==1 and ctrl.t.hash_array(one)==expected[0]['array']
    np.testing.assert_allclose(ctrl.relative(one,two)[:,2],[v['total'] for v in continuous()])
    def net(x):
        return x[15:,2].reshape(20,7160,3,3).sum(axis=2)
    def norm(x):
        return np.linalg.norm(x.reshape(20,-1),axis=1)
    for rc in (60,120):
        f=ctrl.t.DATA/'vectors'/('ref-%d.npz'%rc)
        ref=ctrl.load(f)
        assert ref.shape==(20,3,21480,3)
        den=ref[:,2].reshape(20,7160,3,3).sum(axis=2)
        vals={}
        for name,x in (('one',one),('two',two)):
            stats=ctrl.relative(x[15:],ref)
            for j,field in enumerate(('multipole','dipoles','total')):
                vals[name+'_'+field]=stats[:,j]
            vals[name+'_net']=norm(net(x)-den)/norm(den)
        vals['net_difference']=norm(net(one)-net(two))/norm(den)
        for j in range(20):
            yield dict(sequence=j+16,later_index=j,reference_nm=rc/100,**{k:float(v[j]) for k,v in vals.items()})

if __name__=='__main__':
    data=list(evaluate())
    for rc in (.6,1.2):
        z=[r for r in data if r['reference_nm']==rc]
        assert len(z)==20
        for k in ('multipole','dipoles','total','net'):
            p,q=[np.array([r[m+'_'+k] for r in z])*1e4 for m in ['one','two']]
            print(rc,k,'#26',p[10],q[10],'max',p.max(),q.max(),'max absolute change',np.max(abs(p-q)),'changed decisions',sum((p<=1)!=(q<=1)))
        print('net vector change/target',z[10]['net_difference']*1e4,max(r['net_difference'] for r in z)*1e4)