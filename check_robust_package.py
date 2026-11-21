"""Submission and packaging guards; never logs in, submits, trains or reads test RGB."""
import subprocess
from pathlib import Path
from rutgers_robust import parse_job,safe_artifact,explicitly_rejected,CODE
from matched_common import ROOT,read,save,sha
from robust_sources import SPEC,verify_history


def reject(action):
    try:action()
    except (AssertionError,RuntimeError):return
    raise AssertionError('Expected rejection')


def main():
    assert read(SPEC/'gpu_pipeline_verification.json')['passed']
    for text in ['Submitted batch job 1360001','1360001;cluster','banner\n1360001\nwarning: queue']:
        assert parse_job(text)=='1360001'
    reject(lambda:parse_job('1360001\n1360002'))
    reject(lambda:parse_job('sbatch.real: error: Batch job submission failed: Job dependency problem'))
    assert explicitly_rejected('sbatch.real: error: Batch job submission failed: Invalid account')
    assert not explicitly_rejected('Connection lost before a scheduler response')
    assert not explicitly_rejected('1360001\nsbatch.real: error: Batch job submission failed: anything')
    safe_artifact('work/robust_roads/runs/mobilenet_unet_2026/best.pt')
    for name in ['/tmp/best.pt','work/robust_roads/runs/../../old.pt','results/matched_roads/heldout/metrics.json']:
        reject(lambda:safe_artifact(name))
    for name in CODE:
        if name.endswith('.py'):compile((ROOT/name).read_text(encoding='utf8'),str(ROOT/name),'exec')
    script=ROOT/'robust_gpu_ilab.sbatch';assert b'\r\n' not in script.read_bytes()
    # Git Bash is present on this Windows host; use the scheduler script's native shell parser.
    bash='C:/Program Files/Git/bin/bash.exe' if Path('C:/Program Files/Git/bin/bash.exe').exists() else 'bash'
    subprocess.run([bash,'-n',str(script).replace('\\','/')],check=True)
    sources=CODE+['rutgers_robust.py','check_robust_training.py','check_robust_package.py']
    result={'passed':True,'source_sha256':{name:sha(ROOT/name) for name in sources},
        'scheduler_banner_and_cluster_parser':'passed','ambiguous_submission_refuses_duplicate':'passed',
        'explicit_rejection_recovery':'passed','artifact_path_guards':'passed','Bash_syntax':'passed',
        'test_inference_in_launcher':False,'network_login_or_submission_performed':False,
        'historical_files_unchanged':verify_history()}
    save(SPEC/'gpu_package_verification.json',result);print({k:v for k,v in result.items() if k!='source_sha256'})


if __name__=='__main__':main()
