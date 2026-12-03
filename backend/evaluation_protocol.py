"""Write-once test lock: bind data, provenance, code, weights and accepted criteria."""
import json
from pathlib import Path

from backend.training import sha256

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'configs/evaluation/research-demo-v2.json'


def references(manifest, development, observed, attestation):
    paths = {'test_manifest':Path(manifest), 'attestation':Path(attestation), 'protocol':PROTOCOL,
             'model_manifest':ROOT/'configs/models/regional-ensemble-v1.json',
             'encoder':ROOT/'backend/models/xception_best.pth',
             'detector':ROOT/'backend/models/face_detection_yunet_2023mar.onnx',
             'dependencies':ROOT/'requirements.txt'}
    for kind, items in [('development',development),('observed',observed)]:
        paths.update({f'{kind}_{i}':Path(p) for i,p in enumerate(items)})
    for name in ('preprocessing','face_detector','face_regions','regional_contract','regional_detector',
                 'video_normalization','video_processor','video_prediction','video_aggregation','deepfake_detector',
                 'decision_policy'):
        paths['code_'+name]=ROOT/f'backend/app/services/{name}.py'
    for name in ('video_evaluation','evaluation_statistics','evaluation_protocol'):
        paths['code_'+name]=ROOT/f'backend/{name}.py'
    paths['code_head']=ROOT/'backend/app/models/regional_video.py'
    paths['code_encoder']=ROOT/'backend/app/models/xception.py'
    paths['code_cli']=ROOT/'scripts/evaluate_video_split.py'
    config=json.loads(paths['model_manifest'].read_text(encoding='utf-8'))
    for member in config['members']:
        p=(ROOT/member['path']).resolve()
        if not p.is_relative_to(ROOT.resolve()) or sha256(p)!=member['sha256']:
            raise ValueError('Regional weight differs from deployment manifest')
        paths[f'head_seed{member["seed"]}']=p
    return {key:{'path':str(path.resolve()),'sha256':sha256(path)} for key,path in paths.items()}


def write_lock(destination, refs, audit):
    if not audit['eligible_for_declared_separate_test']:
        raise ValueError('Test not eligible; a lock cannot make observed or unidentified data independent')
    lock={'protocol_version':'research-demo-v2','references':refs,
          'eligible_at_freeze':True,'test_used_for_tuning':False,
          'notice':'Hash lock detects changes; it is not a filesystem ACL or proof of identity/rights.'}
    with Path(destination).open('x',encoding='utf-8') as stream:
        json.dump(lock,stream,ensure_ascii=False,indent=2)
    return lock


def verify_lock(path, expected):
    lock=json.loads(Path(path).read_text(encoding='utf-8'))
    if (lock.get('protocol_version')!='research-demo-v2' or lock.get('references')!=expected or
            lock.get('eligible_at_freeze') is not True or lock.get('test_used_for_tuning') is not False):
        raise ValueError('Frozen test contract changed; no scoring permitted')
    return lock
