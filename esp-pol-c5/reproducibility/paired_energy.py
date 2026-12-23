"""Post hoc energy analysis of the ten independently prepared NVE pairs in Table S11."""
from io import BytesIO
import hashlib
import json
from zipfile import ZipFile
import numpy as np
from audit_c5 import DIR


def slope(y):
    """Total kJ/mol for one 21,480-atom box, every ps, to J/mol/ns/atom."""
    t = np.arange(len(y), dtype=float)
    t -= t.mean()
    return float((t @ (y-y.mean())) / (t @ t) * 1.e6/21480)


def checked(z, path, digest):
    raw = z.read(path)
    assert hashlib.sha256(raw).hexdigest() == digest
    return np.loadtxt(BytesIO(raw), delimiter=',', skiprows=1)


def collect():
    pairdata, traces, segments = [], [], []
    with ZipFile(DIR/'diffusion_nve_parts.zip') as parts, ZipFile(DIR/'diffusion_temperature.zip') as combined:
        meta = json.loads(parts.read('manifest.json'))
        md = json.loads(combined.read('manifest.json'))
        assert len(meta) == 20 and set(meta) == set(md)
        for model in ['A-21k','H-21k']:
            amoeba = model=='A-21k'
            xml, libs = set(),set()
            for pair in range(5):
                pairrow = dict(case=model,pair=pair,seed=(9100 if amoeba else 9200)+pair)
                start = set()
                for method in ['PME','ESP']:
                    key = f'{model}_pair{pair}_{method}'
                    orig, m = md[key],meta[key]
                    assert orig['seed']==pairrow['seed'] and orig['nve_result_sha256']==m['merged_sha256']
                    state=orig['nvt_terminal']
                    assert state==orig['nve_source']
                    start.add(state)
                    saved=checked(combined,key+'.csv',orig['samples_sha256'])
                    assert len(saved)==2001 and len(m['parts'])==8
                    np.testing.assert_array_equal(saved[:,0],np.arange(100000,2100001,1000))
                    ep = []
                    for i,k in enumerate(m['parts']):
                        assert k['idx']==i and state==k['source'] and not k['redraw']
                        state=k['final']
                        assert k['n_atoms']==21480 and k['precision']=='mixed'
                        assert k['constraints']==(0 if amoeba else 21480) and k['cm_remover']==amoeba
                        assert k['integrator']==dict(type='VerletIntegrator',dt_fs=1.0,constraint_tolerance=1.e-8,integration_force_groups=-1)
                        cut={'AmoebaMultipoleForce':.9,'AmoebaVdwForce':1.2} if amoeba else {'HippoNonbondedForce':.7}
                        assert k['cutoffs']==cut
                        pme=method=='PME'
                        grid = (147 if pme else 60) if amoeba else (192 if pme else 90)
                        disp = None if amoeba else (96 if pme else 42)
                        assert k['mesh']['electrostatics']['grid']==[grid]*3
                        if disp: assert k['mesh']['dispersion']['grid']==[disp]*3
                        xml.add(k['xml_sha256'])
                        libs.add(tuple(sorted(k['libraries'].items())))
                        data=checked(parts,f'{key}/part{i:03d}.csv',k['samples_sha256'])
                        assert k['equil']==(0 if i else 100000) and k['steps']==k['equil']+250000
                        np.testing.assert_array_equal(data[:,0],k['equil']+np.arange(251)*1000)
                        first=1 if i else 0
                        np.testing.assert_array_equal(data[first:,2:],saved[250*i+first:250*i+251,2:])
                        e=data[:,5]+data[:,6]
                        jump=e[0]-ep[-1][-1] if i else None
                        ep.append(e)
                        segments.append(dict(case=model,pair=pair,method=method,segment=i,job=k['job'],device=k['device'],
                            grid=grid,dispersion=disp,constraints=k['constraints'],remove_CM=amoeba,
                            length_ps=250,energy_first_kJ_mol=e[0],energy_last_kJ_mol=e[-1],
                            restart_jump_kJ_mol=jump,segment_slope=slope(e),source=k['source'],final=k['final']))
                    assert state==m['last_state']
                    p=np.array(ep)
                    e=saved[:,5]+saved[:,6]
                    np.testing.assert_array_equal(e,np.r_[p[0,0],p[:,1:].ravel()])
                    alt=np.r_[p[:,:-1].ravel(),p[-1,-1]]
                    jumps=p[1:,0]-p[:-1,-1]
                    continuous=p-np.r_[0.,np.cumsum(jumps)][:,None]
                    fits=dict(whole=slope(e),next_reading=slope(alt),
                              remove_jumps=slope(np.r_[continuous[0,0],continuous[:,1:].ravel()]),
                              separate_intercepts=np.mean([slope(x) for x in p]))
                    traces.append(dict(case=model,pair=pair,method=method,**fits,
                                      max_abs_jump_kJ_mol=max(abs(jumps)),mean_K=saved[:,4].mean()))
                    for test,value in fits.items():
                        pairrow[method+'_'+test]=value
                assert len(start)==1
                for test in fits:
                    pairrow['delta_abs_'+test]=abs(pairrow['ESP_'+test])-abs(pairrow['PME_'+test])
                pairdata.append(pairrow)
            assert len(xml)==len(libs)==1
    return pairdata,traces,segments


def paired_omissions(pairdata):
    """Sensitivity of mean absolute drift differences, in J/mol/ns/atom."""
    for model in ('A-21k','H-21k'):
        rows = [r for r in pairdata if r['case']==model]
        seeds = sorted(r['seed'] for r in rows)
        assert len(rows)==len(set(seeds))==5
        for fit in ('whole','separate_intercepts'):
            for omit in [None]+seeds:
                sample=[r for r in rows if r['seed']!=omit]
                delta=[abs(r['ESP_'+fit])-abs(r['PME_'+fit]) for r in sample]
                assert len(delta)==5-int(omit is not None)
                yield dict(case=model,fit=fit,omitted_seed=omit,n_pairs=len(delta),
                           mean_delta_abs=float(np.mean(delta)),
                           ESP_lower=sum(int(x<0) for x in delta))


if __name__=='__main__':
    pairs,records,fragments=collect()
    for model in ['A-21k','H-21k']:
        vals=[r for r in pairs if r['case']==model]
        print(model)
        for test in ['whole','next_reading','remove_jumps','separate_intercepts']:
            ma=[np.mean([abs(r[m+'_'+test]) for r in vals]) for m in ['PME','ESP']]
            print(test,*ma,'lower with ESP',sum(r['delta_abs_'+test]<0 for r in vals))
    summary=list(paired_omissions(pairs))
    for r in summary:
        if r['omitted_seed'] is None:
            means=[s['mean_delta_abs'] for s in summary if s['case']==r['case'] and s['fit']==r['fit'] and s['n_pairs']==4]
            print(r['case'],r['fit'],r['mean_delta_abs'],min(means),max(means))
    print('Checked',len(records),'energy records and',len(fragments),'segments.')
