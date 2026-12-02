"""Evaluate every image/video in a manifest ZIP with the unchanged web Engine."""
import argparse
from collections import Counter
from dataclasses import asdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.main import Engine
from backend.app.services.deepfake_detector import CHECKPOINT_SHA256, PredictionThresholds
from backend.app.services.face_detector import MODEL_SHA256


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def summarize(rows):
    scored = [r for r in rows if r['status'] == 'SUCCESS' and r.get('fake_score') is not None]
    confident = [r for r in scored if r['label'] in {'REAL', 'FAKE'}]
    matrix = dict(tn=0, fp=0, fn=0, tp=0)
    for row in scored:
        key = {(0,0):'tn',(0,1):'fp',(1,0):'fn',(1,1):'tp'}[
            (row['source_label'], int(row['binary_label'] == 'FAKE'))]
        matrix[key] += 1
    real_scored, fake_scored = matrix['tn']+matrix['fp'], matrix['tp']+matrix['fn']
    specificity = matrix['tn']/real_scored if real_scored else None
    recall = matrix['tp']/fake_scored if fake_scored else None
    correct_confident = sum(int(r['label']=='FAKE') == r['source_label'] for r in confident)
    by_class = {}
    for y, name in ((0,'REAL'),(1,'FAKE')):
        subset = [r for r in rows if r['source_label'] == y]
        counts = Counter(r.get('label') or r['status'] for r in subset)
        by_class[name] = {'inputs':len(subset), **{k:counts[k] for k in ('REAL','FAKE','UNCERTAIN','INSUFFICIENT_DATA','ERROR')}}
    return {'total_inputs':len(rows),'scored_inputs':len(scored),
        'scored_coverage':len(scored)/len(rows) if rows else None,
        'status_counts':dict(Counter(r['status'] for r in rows)),
        'label_or_status_counts':dict(Counter(r.get('label') or r['status'] for r in rows)),
        'decisions_by_source_label':by_class,
        'binary_confusion_matrix_scored_only':matrix,
        'binary_accuracy_scored_only':(matrix['tn']+matrix['tp'])/len(scored) if scored else None,
        'binary_balanced_accuracy_scored_only':(specificity+recall)/2 if specificity is not None and recall is not None else None,
        'binary_fake_recall_scored_only':recall,'binary_real_specificity_scored_only':specificity,
        'confident_inputs':len(confident),'confident_coverage_all_inputs':len(confident)/len(rows) if rows else None,
        'confident_accuracy_scored_confident_only':correct_confident/len(confident) if confident else None,
        'fake_alert_rate_all_fake_inputs':by_class['FAKE']['FAKE']/by_class['FAKE']['inputs'] if by_class['FAKE']['inputs'] else None,
        'false_alert_rate_all_real_inputs':by_class['REAL']['FAKE']/by_class['REAL']['inputs'] if by_class['REAL']['inputs'] else None}


def read_manifest(archive):
    seen = set()
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        if path.is_absolute() or '..' in path.parts or ':' in member.filename or '\\' in member.filename or stat.S_ISLNK(member.external_attr >> 16):
            raise ValueError('Unsafe ZIP member')
        if member.filename.casefold() in seen:
            raise ValueError('Duplicate ZIP member')
        seen.add(member.filename.casefold())
    rows = list(csv.DictReader(io.StringIO(archive.read('metadata.csv').decode('utf-8-sig'))))
    ids, paths = set(), set()
    for row in rows:
        if row['id'] in ids or row['path'] in paths:
            raise ValueError('Duplicate manifest ID/path')
        ids.add(row['id']);paths.add(row['path'])
        if row['type'] not in ('image','video') or row['label'] not in ('0','1'):
            raise ValueError('Invalid media type/label')
        if row['class_name'] != ('REAL' if row['label']=='0' else 'FAKE'):
            raise ValueError('Source class conflicts with label')
        if row['path'] not in archive.namelist() or len(row['sha256']) != 64:
            raise ValueError('Missing media/hash in manifest')
    if not rows:
        raise ValueError('Empty manifest')
    # Evaluate new videos first; preserve real/fake pair adjacency.
    return sorted(rows, key=lambda r:(r['type']!='video',r.get('pair_id') or r['id'],int(r['label'])))


def write_csv(path, rows, fields):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows(rows)


def write_reports(output, predictions, config, elapsed):
    summary={'purpose':'development regression, not an independent accuracy benchmark',
        'total_inputs':len(predictions),'by_media_type':{
            kind:summarize([r for r in predictions if r['media_type']==kind]) for kind in ('video','image')},
        'wall_seconds':round(elapsed,2),'training_performed':False,'threshold_tuning_performed':False,
        'production_model_updated':False,'archive_sha256':config['archive_sha256'],
        'checkpoint_sha256':CHECKPOINT_SHA256,
        'limitations':['Custom video reference labels are not independently verified camera authenticity.',
            'The images are legacy REAL/StyleGAN; videos are face swaps. Metrics must be reported separately.',
            'Same donor/target identities may be reused; the collection has already been used for development.',
            'Conditional binary accuracy includes UNCERTAIN scores thresholded at 0.5; it is not GUI confident-decision accuracy.',
            'Unsupported/error inputs remain in coverage and class decision counts.',
            'Single-face policy and 1fps sampling can miss short or occluded manipulations.']}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    fields=['id','media_type','source_label','status','label','binary_label','fake_score','pair_id','group_id',
        'donor_id','coverage','frames_valid','frames_expected','wall_seconds','reason','error_code','source']
    write_csv(output/'results.csv',predictions,fields)
    write_csv(output/'binary-false-negatives.csv',[r for r in predictions if r['source_label']==1 and r.get('binary_label')=='REAL'],fields)
    write_csv(output/'false-alerts.csv',[r for r in predictions if r['source_label']==0 and r.get('label')=='FAKE'],fields)
    write_csv(output/'uncertain.csv',[r for r in predictions if r.get('label')=='UNCERTAIN'],fields)
    write_csv(output/'unsupported-or-errors.csv',[r for r in predictions if r['status']!='SUCCESS'],fields)
    pairs={}
    for row in predictions:
        if row['media_type']=='video' and row.get('pair_id'):
            pairs.setdefault(row['pair_id'],{})[row['source_label']]=row
    comparisons=[]
    for pair_id, pair in sorted(pairs.items()):
        real,fake=pair.get(0,{}),pair.get(1,{})
        a,b=real.get('fake_score'),fake.get('fake_score')
        comparisons.append({'pair_id':pair_id,'real_id':real.get('id'),'fake_id':fake.get('id'),
            'real_status':real.get('status'),'fake_status':fake.get('status'),
            'real_score':a,'fake_score':b,'fake_minus_real':b-a if a is not None and b is not None else None})
    write_csv(output/'pair-comparison.csv',comparisons,['pair_id','real_id','fake_id','real_status','fake_status','real_score','fake_score','fake_minus_real'])
    lines=['# Đánh giá bộ ZIP mới — Xception pretrained','',
        'Đây là phép thử development theo nhãn manifest, không phải tập test độc lập. Không train hoặc chỉnh threshold.','',
        '| Loại | Tổng | Có điểm | REAL | FAKE | UNCERTAIN | Thiếu dữ liệu | Lỗi | Accuracy nhị phân trên mẫu có điểm |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for kind in ('video','image'):
        s=summary['by_media_type'][kind];counts=s['label_or_status_counts'];accuracy=s['binary_accuracy_scored_only']
        text=f'{accuracy:.2%}' if accuracy is not None else 'N/A'
        lines.append(f'| {kind} | {s["total_inputs"]} | {s["scored_inputs"]} | {counts.get("REAL",0)} | {counts.get("FAKE",0)} | {counts.get("UNCERTAIN",0)} | {counts.get("INSUFFICIENT_DATA",0)} | {counts.get("ERROR",0)} | {text} |')
    lines+=['','Accuracy nhị phân dùng ngưỡng 0.5 và bao gồm điểm UNCERTAIN; giao diện dùng ngưỡng 0.3/0.7. Xem số cảnh báo FAKE đúng và coverage trong summary.json.','',
        'Nhãn REAL của video chỉ là bản nguồn do người dùng cung cấp; ảnh StyleGAN là loại giả mạo khác ghép mặt. Giữ riêng các kết quả.','',
        'results.csv chứa từng mẫu; pair-comparison.csv đối chiếu từng cặp video; các CSV còn lại tách lỗi, báo nhầm, bỏ sót nhị phân và chưa đủ căn cứ.']
    (output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Choose a new output directory')
    args.output.mkdir(parents=True)
    started=time.perf_counter()
    with zipfile.ZipFile(args.archive) as archive:
        rows=read_manifest(archive)
        engine=Engine(video_model='pretrained',image_model='pretrained')  # frozen pretrained baseline
        config={'archive_name':args.archive.name,'archive_sha256':digest(args.archive),
            'inputs':dict(Counter(r['type'] for r in rows)),'model_version':engine.classifier.model_version,
            'checkpoint_sha256':CHECKPOINT_SHA256,'face_detector_sha256':MODEL_SHA256,
            'preprocessing':asdict(engine.classifier.preprocess_config),'video_policy':asdict(engine.video_policy),
            'thresholds':asdict(PredictionThresholds()),'device':str(engine.classifier.device),
            'normalization':'h264_24fps_max720_crf20','training_performed':False,'threshold_tuning_performed':False}
        (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        predictions=[]
        with (args.output/'predictions.jsonl').open('x',encoding='utf-8') as stream:
            for index,row in enumerate(rows):
                begin=time.perf_counter()
                record={'id':row['id'],'media_type':row['type'],'source_label':int(row['label']),
                    'source':row['source'],'source_path':row['path'],'source_sha256':row['sha256'],
                    **{k:row.get(k,'') for k in ('pair_id','group_id','donor_id','split')}}
                def progress(value):
                    (args.output/'progress.json').write_text(json.dumps({'completed':index,'total':len(rows),
                        'current':row['id'],'current_type':row['type'],'current_progress':round(value*100),
                        'elapsed_seconds':round(time.perf_counter()-started,2)}),encoding='utf-8')
                try:
                    progress(0)
                    member=archive.getinfo(row['path'])
                    limit=(50 if row['type']=='video' else 10)*1024*1024
                    if not 0<member.file_size<=limit:raise ValueError('Archive media exceeds web byte limit')
                    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
                        directory=Path(temporary);source=directory/('input'+PurePosixPath(row['path']).suffix.lower())
                        hashed=hashlib.sha256();count=0
                        with archive.open(member) as incoming,source.open('xb') as outgoing:
                            while block:=incoming.read(1024*1024):
                                count+=len(block)
                                if count>limit:raise ValueError('Expanded media exceeds byte limit')
                                hashed.update(block);outgoing.write(block)
                        if hashed.hexdigest()!=row['sha256']:raise ValueError('Media hash mismatch')
                        analysis=engine.analyze(source,directory,progress)
                        if analysis['status']=='SUCCESS':
                            score=analysis['fake_score']
                            if not math.isfinite(score) or not 0<=score<=1:raise ValueError('Invalid model score')
                        elif analysis.get('fake_score') is not None or analysis.get('label') is not None:
                            raise ValueError('Unsupported input returned a prediction')
                        for field in ('frame_scores','suspicious_frames'):
                            for frame in analysis.get(field,[]):frame.pop('thumbnail',None)
                        record.update(analysis)
                except Exception as exc:
                    record.update(status='ERROR',label=None,binary_label=None,fake_score=None,real_score=None,
                        error_code=getattr(exc,'code',type(exc).__name__),reason=str(exc)[:500])
                record['wall_seconds']=round(time.perf_counter()-begin,3)
                predictions.append(record);stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush()
                progress(1)
                print(f'{index+1}/{len(rows)} {row["id"]} {record["status"]} {record.get("label")} {record.get("fake_score")}',flush=True)
    summary=write_reports(args.output,predictions,config,time.perf_counter()-started)
    (args.output/'progress.json').write_text(json.dumps({'stage':'complete','completed':len(predictions),'total':len(rows)}),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':main()
