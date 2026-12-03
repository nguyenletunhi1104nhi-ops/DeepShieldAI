"""Inventory a locally obtained DFDC release, without inferring people or scoring media."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re


FIELDS = ('source_video_id','source_path','label','dataset_id','release_revision','publisher_split',
    'group_id','pair_id','lineage_component_id','source_ids','source_sha256','split','training_allowed',
    'label_basis','rights_status','rights_evidence_id','target_person_id','donor_person_ids',
    'donor_image_ids','capture_session_id','decode_verified','intake_issues')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def basename(value):
    if (not isinstance(value,str) or not value or Path(value).name!=value or
            '/' in value or '\\' in value or ':' in value or not value.lower().endswith('.mp4')):
        raise ValueError('DFDC filename must be a bare MP4 filename, not a path')
    return value


def prepare(source, release):
    """Read labels/parent-original only; neither filename nor parent is a person ID."""
    source=Path(source).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}',release):raise ValueError('Use an explicit safe release identifier')
    if not source.is_dir():raise ValueError('Missing local DFDC source directory')
    metadata_files=sorted(source.rglob('metadata.json'))
    if not metadata_files:raise ValueError('No metadata.json; do not guess labels from filenames')
    rows=[];seen=set();evidence=[]
    for path in metadata_files:
        if not path.resolve().is_relative_to(source):raise ValueError('Metadata symlink escapes source')
        data=json.loads(path.read_text(encoding='utf-8-sig'))
        if not isinstance(data,dict):raise ValueError('Expected filename-to-metadata dictionary')
        evidence.append({'path':path.relative_to(source).as_posix(),'sha256':digest(path)})
        for name,item in sorted(data.items()):
            name=basename(name)
            if not isinstance(item,dict) or item.get('label') not in ('REAL','FAKE'):
                raise ValueError('Unknown label/schema; explicit adapter review required')
            video=(path.parent/name).resolve()
            if not video.is_relative_to(source):raise ValueError('Video symlink escapes source')
            video_id=f'dfdc:{release}:{name}'
            if video_id in seen:raise ValueError('Duplicate video IDs across chunks; resolve before splitting')
            seen.add(video_id)
            label=int(item['label']=='FAKE')
            original=item.get('original') if label else name
            if original:original=basename(original)
            issues=['PERSON_MAPPING_NOT_REVIEWED','RIGHTS_NOT_REVIEWED','DECODE_NOT_VERIFIED']
            if label and not original:issues.append('MISSING_PARENT_ORIGINAL')
            if not video.is_file():issues.append('MISSING_MEDIA')
            parent_id=f'dfdc:{release}:{original}' if original else None
            rows.append({'source_video_id':video_id,'source_path':video.relative_to(source).as_posix(),
                'label':str(label),'dataset_id':'DFDC','release_revision':release,
                'publisher_split':item.get('split',''),'group_id':'','pair_id':'','lineage_component_id':'',
                'source_ids':json.dumps([parent_id] if parent_id else []),'source_sha256':digest(video) if video.is_file() else '',
                'split':'quarantine','training_allowed':'False','label_basis':'publisher_metadata_not_independent_frame_verification',
                'rights_status':'NOT_VERIFIED','rights_evidence_id':'','target_person_id':'',
                'donor_person_ids':'[]','donor_image_ids':'[]','capture_session_id':'','decode_verified':'False',
                'intake_issues':json.dumps(issues)})
    return rows,evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--release',required=True,help='Actual acquired release/version; do not confuse preview and full')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a new output; never overwrite reviewed manifests')
    if args.output.resolve().is_relative_to(args.source.resolve()):parser.error('Keep output outside original release')
    rows,evidence=prepare(args.source,args.release)
    args.output.mkdir(parents=True)
    with (args.output/'intake.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows)
    report={'status':'QUARANTINE_NOT_ADMITTED','dataset':'DFDC','release':args.release,
        'videos':len(rows),'labels':{str(y):sum(r['label']==str(y) for r in rows) for y in (0,1)},
        'metadata_evidence':evidence,'missing_media':sum('MISSING_MEDIA' in r['intake_issues'] for r in rows),
        'people_verified':False,'rights_verified':False,'decoding_performed':False,
        'training_performed':False,'model_scoring_performed':False,'split_assigned':False,
        'limits':['Publisher original links group source videos, not donor identities.',
                  'Publisher split is recorded only; never automatically adopted as project split.',
                  'File hashing verifies bytes, not actor consent or identity-disjointness.']}
    (args.output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report))


if __name__=='__main__':main()
