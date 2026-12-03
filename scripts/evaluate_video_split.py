"""Audit a separate video test before inference, or explicitly run development diagnostics."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from backend.video_evaluation import read_rows,videos,audit_split,video_summary
from backend.training import sha256
from backend.evaluation_protocol import references,verify_lock,PROTOCOL
from backend.evaluation_statistics import connected_groups,evaluate_statistics,assess_acceptance
from backend.app.services.deepfake_detector import PredictionThresholds
from backend.app.services.regional_detector import RegionalDetector,DEFAULT_MANIFEST
from backend.app.services.face_detector import YuNetDetector
from backend.app.services.video_normalization import normalize_video
from backend.app.services.video_prediction import predict_video
from backend.app.services.video_aggregation import VideoPolicy
from backend.app.services.preprocessing import MediaError


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--development',type=Path,action='append',required=True)
    parser.add_argument('--observed',type=Path,action='append',default=[])
    parser.add_argument('--media-root',type=Path)
    parser.add_argument('--attestation',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--audit-only',action='store_true')
    parser.add_argument('--development-diagnostic',action='store_true')
    parser.add_argument('--freeze-lock',type=Path)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output directory')
    rows=read_rows(args.manifest);selected=videos(rows)
    development=[r for path in args.development for r in read_rows(path)]
    observed=[r for path in args.observed for r in read_rows(path)]
    attestation=json.loads(args.attestation.read_text(encoding='utf-8')) if args.attestation else None
    audit=audit_split(rows,development,attestation,observed)
    args.output.mkdir(parents=True)
    def save(name,value):(args.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    save('split-audit.json',audit)
    if args.audit_only or (not audit['eligible_for_declared_separate_test'] and not args.development_diagnostic):
        save('summary.json',{'status':'AUDIT_ONLY' if args.audit_only else 'TEST_NOT_ADMITTED',
             'independent_test_performed':False,'model_scoring_performed':False,'audit':audit})
        print(json.dumps({'audit':audit,'scoring':False}));return
    if not selected or not args.media_root:parser.error('Scoring needs nonempty videos and --media-root')
    if not args.development_diagnostic:
        if not args.freeze_lock or not args.attestation:parser.error('Separate test scoring requires --freeze-lock and reviewed attestation')
        verify_lock(args.freeze_lock,references(args.manifest,args.development,args.observed,args.attestation))
    root=args.media_root.resolve();sources=[]
    for row in selected:
        source=(root/(row.get('source_path') or row.get('path') or '')).resolve()
        if not source.is_relative_to(root) or not source.is_file():raise ValueError('Unsafe/missing video path')
        if sha256(source)!=(row.get('source_sha256') or row.get('sha256')):raise ValueError('Source SHA256 differs')
        sources.append(source)
    model=RegionalDetector();detector=YuNetDetector();thresholds=PredictionThresholds();policy=VideoPolicy()
    frozen={'purpose':'DEVELOPMENT_DIAGNOSTIC_NOT_INDEPENDENT_TEST' if args.development_diagnostic else 'DECLARED_SEPARATE_VIDEO_TEST',
        'analysis_task':'face_manipulation_signals','evaluation_unit':'video',
        'manifest_sha256':sha256(args.manifest),'development_manifest_hashes':[sha256(p) for p in args.development],
        'observed_manifest_hashes':[sha256(p) for p in args.observed],
        'freeze_lock_sha256':sha256(args.freeze_lock) if args.freeze_lock else None,
        'accepted_protocol_sha256':sha256(PROTOCOL),
        'attestation_sha256':sha256(args.attestation) if args.attestation else None,
        'model_manifest_sha256':sha256(DEFAULT_MANIFEST),'model_version':model.model_version,
        'members':model.members,'preprocessing_contract':model.training_contract,
        'thresholds':asdict(thresholds),'policy':asdict(policy),'test_used_for_tuning':False}
    save('frozen-plan.json',frozen)
    start=time.perf_counter();results=[]
    with tempfile.TemporaryDirectory(prefix='video-eval-',dir=args.output) as temporary:
        preview=Path(temporary)/'normalized.mp4'
        for row,source in zip(selected,sources,strict=True):
            result={'source_video_id':row.get('source_video_id') or row.get('asset_id'),
                    'source_label':int(row.get('source_label',row.get('label'))),
                    'source_sha256':row.get('source_sha256') or row.get('sha256')}
            try:
                normalize_video(source,preview)
                prediction=predict_video(preview,detector,model,thresholds,thumbnails=False,policy=policy)
                result.update(prediction)
            except MediaError as exc:result.update(status='ERROR',fake_score=None,label=None,error_code=exc.code,reason=str(exc))
            finally:preview.unlink(missing_ok=True)
            results.append(result)
            save('predictions.json',results)
            print(json.dumps({'video':result['source_video_id'],'status':result['status'],'fake_score':result.get('fake_score')}),flush=True)
    report={'purpose':frozen['purpose'],'declared_separate_test_performed':not args.development_diagnostic,
            'model_scoring_performed':True,'test_used_for_tuning':False,'metrics':video_summary(results),
            'audit':audit,'seconds':time.perf_counter()-start,
            'statistics':evaluate_statistics(results,connected_groups(selected)),
            'accepted_protocol':json.loads(PROTOCOL.read_text(encoding='utf-8')),
            'limits':['Video source labels do not verify every frame.','Metadata separation is not verified biometric identity separation.',
                      'Pretrained data exposure unknown; do not call this an independently certified benchmark.']}
    report['acceptance']=assess_acceptance(report['statistics'],report['accepted_protocol'],not args.development_diagnostic)
    if not args.development_diagnostic:
        verify_lock(args.freeze_lock,references(args.manifest,args.development,args.observed,args.attestation))
    save('summary.json',report);print(json.dumps(report['metrics']))


if __name__=='__main__':main()
