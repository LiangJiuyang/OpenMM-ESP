"""H-21k. Project site forces onto each rigid molecule and take global norms."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
F=Path(__file__).resolve().parent/'source_data/c5/h21_static'
def rigid(forces=None):
    """Compute whole-box norms over the five archived configurations.

    By default compare the original ESP and R0 records. For a replay supply
    the total atomic forces in the same frame and atom order, keyed by method.
    """
    xml=ET.parse(F/'system.xml')
    mass=np.array([float(a.attrib['mass']) for a in xml.find('Particles')]).reshape(-1,3)
    assert mass.shape==(7160,3) and np.allclose(mass,[15.995,1.008,1.008])
    bonds=np.array([[int(a.attrib[k]) for k in ['p1','p2']] for a in xml.find('Constraints')])
    assert len(bonds)==21480 and np.all(bonds[:,0]//3==bonds[:,1]//3)
    assert len(set(map(tuple,np.sort(bonds,axis=1))))==21480
    dtype=np.dtype([('index','<u4'),('time','<f8'),('box','<f8',(3,3)),('xyz','<f8',(7160,3,3)),
                    *((k,'<f8',(7160,3,3)) for k in ['total_force','affected_force','induced_dipoles'])])
    x=np.fromfile(F/'esp.bin',dtype=dtype,count=5,offset=24)
    dr=x['xyz']-x['xyz'][:,:,:1,:]
    for i,cell in enumerate(x['box']):
        uv=dr[i]@np.linalg.inv(cell)
        dr[i]=(uv-np.rint(uv))@cell
    rel=dr-(dr*mass[None,:,:,None]).sum(axis=2,keepdims=True)/mass.sum(axis=1)[None,:,None,None]
    pairs=dr.reshape(5,-1,3)
    dist=np.linalg.norm(pairs[:,bonds[:,1]]-pairs[:,bonds[:,0]],axis=2)
    targets=np.array([float(a.attrib['d']) for a in xml.find('Constraints')])
    np.testing.assert_allclose(dist/targets,1.,rtol=1e-6)
    ref={}
    for tag in ['R2','R0']:
        with np.load(F/(tag+'.npz'),allow_pickle=False) as f:
            assert np.array_equal(f['source_indices'],x['index'])
            ref[tag]=f['total_force'].reshape(5,7160,3,3)
    def quantities(v): return v,v.sum(axis=2),np.cross(rel,v).sum(axis=2)
    base=quantities(ref['R2'])
    norm=lambda y:np.linalg.norm(y.reshape(5,-1),axis=1)
    if forces is None:
        forces = {'ESP': x['total_force'], 'R0': ref['R0']}
    for label, source in forces.items():
        source = np.asarray(source)
        if source.shape not in ((5,21480,3), (5,7160,3,3)) or not np.isfinite(source).all():
            raise ValueError('Expected five complete sets of H-21k total forces')
        source = source.reshape(5,7160,3,3)
        values=quantities(source)
        errors=[norm(a-b)/norm(b) for a,b in zip(values,base)]
        keep_ref=norm(base[1])/norm(base[0])
        site_change=norm(values[0]-base[0])
        keep_err=np.divide(norm(values[1]-base[1]),site_change,
                           out=np.zeros_like(site_change),where=site_change>0)
        np.testing.assert_allclose(errors[1],errors[0]*keep_err/keep_ref,rtol=1e-9,atol=0)
        delta=(source-ref['R2']).sum(axis=2)
        for j,i in enumerate(x['index']):
            L=x['box'][j,0,0]
            np.testing.assert_allclose(x['box'][j],np.eye(3)*L)
            phase={f'phase_{g}':np.corrcoef(delta[j].ravel(),
                   np.sin(2*np.pi*g*x['xyz'][j,:,0,:]/L).ravel())[0,1] for g in [42,90]}
            yield dict(reference_norm_ratio=keep_ref[j],error_norm_ratio=keep_err[j],**phase,frame=int(i),method=label,site=errors[0][j],molecular_force=errors[1][j],
                       torque=errors[2][j],net_force_kJ_mol_nm=np.linalg.norm(source[j].reshape(-1,3).sum(axis=0)),
                       R2_net_force_kJ_mol_nm=np.linalg.norm(ref['R2'][j].reshape(-1,3).sum(axis=0)))
if __name__=='__main__':
    for row in rigid():print(row)
