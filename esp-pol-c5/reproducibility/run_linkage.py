"""Table 1, row 2. Reconcile input files, configuration readbacks and measurements.
No simulation, binary reconstruction or inference about repeatability.
"""
import csv,json
from pathlib import Path
from replay.receipt import D,C,sha,profiles,test_amoeba,require,fingerprint
read=lambda p:json.loads(p.read_text())
def csvrows(name):
    with (D/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))

def table_inputs():
    before=D/'a80_table_input.profile'
    ref=read(C/'coefficients.json')
    require(sha(before)==ref['profile_sha256'],'Changed radial input')
    now=profiles()['A21*']
    def parse(x):
        return {s.split()[0]:s for s in x.read_text().splitlines() if s.strip()}
    a,b=parse(before),parse(now)
    fields=['scalar_smoothness','far_h_degree','split_degree','psi0','c0',
        'dipole_far_field_A0','quadrupole_far_field_B0','plasma_energy_factor',
        'c_s','far_h_cheb','split_cheb','reciprocal_q_cut']+['far_r%d_cheb'%j for j in range(6)]
    require(all(a[f]==b[f] for f in fields),'Inconsistent scalar inputs')
    require(a['spread']!=b['spread'],'Check the two distinct assignment windows')
    header=(C/'C5NearTableData.h').read_text()
    for field,fp in [('profile',fingerprint(before)),('table',ref['table_fingerprint'])]:
        require(field+'Fingerprint="'+fp+'"' in header,'Wrong '+field+' fingerprint')
    return sha(now)

def linkage():
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    profile=table_inputs()
    build='esp_pol_c5/amoeba_build.json'
    folder=D/'implementation'
    label=read(folder/'build_index.json')[build]
    assert sha(folder/build)==label['local_sha256']
    libraries=read(folder/build)['libraries']
    rows=read(D/'a80_runtime.json')['rows']
    refs=read(D/'record_sha256.json')
    inputs=read(Path(__file__).parent/'replay/revisions.json')['A_input']
    scan={(v['method'],int(v['frame'])):v for v in csvrows('scan_frames')
          if v['study']=='mesh' and int(v['grid']) in (80,147)}
    comp={(v['method'],int(v['frame']),v['metric']):v for v in csvrows('static_frames')
          if v['case']=='A-21k-N80' and v['group']=='system'}
    timed={v['source']:v for v in csvrows('timing_metadata') if v['case']=='A-21k-N80'}
    blocks={(v['method'],v['record']):v for v in csvrows('timing_runs') if v['case']=='A-21k-N80'}
    assert len(rows)==9 and len(scan)==10 and len(timed)==len(blocks)==6
    assert len({(r['source'],r['method']) for r in rows})==9
    assert len({r['plugin_path'] for r in rows})==1
    proofs=[r['readback'] for r in rows if r['method']=='ESP']
    assert len(proofs)==4 and all(p==proofs[0] for p in proofs)
    for r in rows:
        static='frames' in r
        src=r['source']
        m=r['method']
        n={'ESP':80,'PME':147}[m]
        assert r['precision']=='mixed' and r['grid']==[n]*3 and r['multipole_cutoff_nm']==.9
        assert r['plugin_path_set_identical'] and r['plugin_path'] in libraries
        assert r['system']==inputs['system_sha256'] and r['state']==inputs['state_sha256']
        if static:
            assert refs[src]==r['sha256'] and r['snapshots']==inputs['snapshots_sha256']
            assert r['build']==label['original_sha256'] and r['cuda_plugin']==libraries[r['plugin_path']]
            assert [f['frame'] for f in r['frames']]==list(range(15,20))
            for f in r['frames']:
                test=scan[m,f['frame']]
                assert r['alpha']==float(test['alpha_inv_nm'])
                for k in ['affected_force','induced_dipoles','total_force']:
                    if 'N80' in src:
                        s=comp[m,f['frame'],k]
                        assert float(s['relative_rms'])==f[k] and float(s['reference_rms'])==float(test[k+'_ref_rms'])
                    if m=='ESP' or 'N80' not in src:
                        assert test['source']==src and test['sha256']==r['sha256'] and float(test[k])==f[k]
        else:
            t=timed[src]
            b=blocks[m,r['summary']]
            assert refs[r['summary']]==r['summary_sha256'] and r['sha256']==t['sha256']
            assert m==t['method'] and r['alpha']==float(t['alpha_inv_nm']) and int(t['grid'])==n
            assert r['device_code']==t['device_id']==b['device_id'] and r['device']==b['gpu']
            assert r['ms']==float(b['ms_per_step']) and r['position']==int(b['order'])
            assert int(t['steps'])==5000 and int(t['warmup'])==1000 and t['run']==b['run']
        proof=r.get('readback',{})
        if m=='ESP':test_amoeba(proof,n,.9)
        else:assert not proof
        yield dict(stage='screen' if static else 'timing',method=m,grid=n,job=r['job'],
                  device=r['device'],block=r.get('block'),ms=r.get('ms'),profile_sha256=profile if proof else None,
                  loaded_file=proof.get('loaded_file_fingerprint'),spline=proof.get('spline_fingerprint'),
                  GPU_buffer_check=proof.get('readback_exact'),plugin_SHA256=r.get('cuda_plugin'),
                  loaded_plugin_path=r['plugin_path'],result=src,result_sha256=r['sha256'])

def same_job():
    rows=read(D/'a80_runtime.json')['rows']
    def errors(device,method):
        row,=[r for r in rows if r['method']==method and r['device']==device and 'frames' in r]
        return {f['frame']:max(f['affected_force'],f['induced_dipoles']) for f in row['frames']}
    e=errors('NVIDIA H200','ESP')
    p=errors('NVIDIA H200','PME')
    q=errors('NVIDIA H100 PCIe','PME')
    for j in range(15,20):
        yield dict(frame=j,H200_ESP=e[j],H200_PME=p[j],H100_PME=q[j],
                   same_job_PME_minus_ESP=p[j]-e[j],scan_PME_minus_ESP=q[j]-e[j])

if __name__=='__main__':
    for row in linkage():
        print(*(row[k] for k in ['stage','job','method','grid','device','loaded_file','spline','GPU_buffer_check','ms']))
    for row in same_job(): print(row)
