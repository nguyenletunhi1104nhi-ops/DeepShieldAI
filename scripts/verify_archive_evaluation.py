"""Independently cross-check archive evaluation counts, thresholds and frame aggregation."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--results',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads((args.results/'config.json').read_text())
    summary=json.loads((args.results/'summary.json').read_text(encoding='utf-8'))
    with args.archive.open('rb') as stream:
        archive_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    assert archive_hash==config['archive_sha256']==summary['archive_sha256']
    with zipfile.ZipFile(args.archive) as archive:
        expected=list(csv.DictReader(io.StringIO(archive.read('metadata.csv').decode('utf-8-sig'))))
    predictions=[json.loads(line) for line in (args.results/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(predictions)==len(expected)==summary['total_inputs']
    assert len({r['id'] for r in predictions})==len(predictions)
    expected={r['id']:r for r in expected}
    thresholds=config['thresholds'];aggregations=0
    for row in predictions:
        source=expected[row['id']]
        assert row['media_type']==source['type'] and row['source_label']==int(source['label'])
        assert row['source_sha256']==source['sha256']
        if row['status']=='SUCCESS':
            p=row['fake_score'];assert math.isfinite(p) and 0<=p<=1
            assert abs(row['real_score']+p-1)<1e-7
            label='REAL' if p<=thresholds['real_max'] else 'FAKE' if p>=thresholds['fake_min'] else 'UNCERTAIN'
            assert row['label']==label
            assert row['binary_label']==('FAKE' if p>=thresholds['binary'] else 'REAL')
            if row['media_type']=='video':
                scores=[f['fake_score'] for f in row['frame_scores'] if f.get('fake_score') is not None]
                assert scores and len(scores)==row['frames_valid']
                assert abs(p-math.fsum(scores)/len(scores))<1e-6
                assert row['coverage']>=.5
                aggregations+=1
        else:
            assert row.get('label') is None and row.get('fake_score') is None and row.get('binary_label') is None
    for kind in ('video','image'):
        rows=[r for r in predictions if r['media_type']==kind]
        s=summary['by_media_type'][kind]
        assert s['total_inputs']==len(rows)
        assert s['status_counts']==dict(Counter(r['status'] for r in rows))
        assert s['label_or_status_counts']==dict(Counter(r.get('label') or r['status'] for r in rows))
        scored=[r for r in rows if r['status']=='SUCCESS']
        tn=sum(r['source_label']==0 and r['binary_label']=='REAL' for r in scored)
        fp=sum(r['source_label']==0 and r['binary_label']=='FAKE' for r in scored)
        fn=sum(r['source_label']==1 and r['binary_label']=='REAL' for r in scored)
        tp=sum(r['source_label']==1 and r['binary_label']=='FAKE' for r in scored)
        assert s['binary_confusion_matrix_scored_only']==dict(tn=tn,fp=fp,fn=fn,tp=tp)
        if scored:assert abs(s['binary_accuracy_scored_only']-(tn+tp)/len(scored))<1e-12
        assert s['scored_inputs']==len(scored)
        assert abs(s['scored_coverage']-len(scored)/len(rows))<1e-12
    table=list(csv.DictReader((args.results/'results.csv').open(encoding='utf-8-sig',newline='')))
    assert {r['id'] for r in table}==set(expected) and len(table)==len(expected)
    pairs=list(csv.DictReader((args.results/'pair-comparison.csv').open(encoding='utf-8-sig',newline='')))
    expected_pairs={r.get('pair_id') for r in expected.values() if r['type']=='video'}
    assert len(pairs)==len(expected_pairs) and {p['pair_id'] for p in pairs}==expected_pairs
    assert not any(p.is_dir() for p in args.results.iterdir()),'Temporary media directories remain'
    report={'archive_sha256_verified':True,'all_manifest_inputs_reported':len(predictions),
        'labels_and_thresholds_verified':True,'mean_frame_aggregations_verified':aggregations,
        'confusion_matrices_and_denominators_verified':True,'csv_inputs_verified':len(table),
        'pairs_verified':len(pairs),'temporary_media_cleaned':True,'training_performed':False}
    (args.results/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
