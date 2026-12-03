"""Video-level split audit and fixed-score metrics; never reassign development data."""
import csv
import json
import math

from scripts.evaluate_media_archive import summarize

GROUP_KEYS=('group_id','user_source_group','donor_group_id','lineage_component_id','pair_id','parent_video_id')
IDENTITY_KEYS=('target_person_id','donor_person_ids','donor_image_ids','capture_session_id')


def identity_ids(row, key):
    values=row.get(key, '[]') or '[]'
    values=json.loads(values) if isinstance(values,str) else values
    if not isinstance(values,list) or any(not isinstance(v,str) or not v.strip() or v!=v.strip()
                                         or v.lower() in {'unknown','pending','unverified'} for v in values):
        raise ValueError('Identity/image IDs must be JSON arrays of nonempty canonical strings')
    return values


def identity_complete(row):
    target=row.get('target_person_id','').strip()
    if not target or target!=row.get('target_person_id') or target.lower() in {'unknown','pending','unverified'}:return False
    return (row.get('label',row.get('source_label'))!='1' or
            bool(identity_ids(row,'donor_person_ids')) and bool(identity_ids(row,'donor_image_ids')))


def read_rows(path):
    with open(path,encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))


def videos(rows):
    result={}
    for row in rows:
        name=row.get('source_video_id') or row.get('asset_id')
        if not name:raise ValueError('Missing unique video ID')
        label=row.get('source_label',row.get('label'))
        digest=row.get('source_sha256') or row.get('sha256')
        if label not in ('0','1') or not digest or len(digest)!=64:
            raise ValueError('Video needs binary source label and SHA256')
        if name in result:
            if (result[name].get('source_label',result[name].get('label'))!=label or
                    (result[name].get('source_sha256') or result[name].get('sha256'))!=digest):
                raise ValueError('Conflicting video metadata')
            if any(result[name].get(k)!=row.get(k) for k in GROUP_KEYS+IDENTITY_KEYS):
                raise ValueError('Conflicting video lineage')
        else:result[name]=row
    return list(result.values())


def lineage_tokens(row):
    tokens={(key,str(row[key])) for key in GROUP_KEYS if row.get(key)}
    # Same namespace across roles: a train donor cannot reappear as a test target.
    if row.get('target_person_id'):tokens.add(('person',row['target_person_id']))
    tokens.update(('person',value) for value in identity_ids(row,'donor_person_ids'))
    tokens.update(('donor_image',value) for value in identity_ids(row,'donor_image_ids'))
    if row.get('capture_session_id'):tokens.add(('capture_session',row['capture_session_id']))
    for key in ('source_video_id','asset_id','source_sha256','sha256','crop_sha256'):
        if row.get(key):tokens.add(('hash' if key.endswith('sha256') else 'video',row[key]))
    sources=row.get('source_ids','[]')
    sources=json.loads(sources) if isinstance(sources,str) else sources
    if not isinstance(sources,list):raise ValueError('source_ids must be a JSON array')
    tokens.update(('source',str(value)) for value in sources)
    return tokens


def audit_split(candidate,development,attestation=None,observed=()):
    candidate_videos=videos(candidate)
    development_tokens=set().union(*(lineage_tokens(r) for r in development)) if development else set()
    observed_tokens=set().union(*(lineage_tokens(r) for r in observed)) if observed else set()
    overlaps=[];seen=[]
    for row in candidate_videos:
        name=row.get('source_video_id') or row.get('asset_id')
        matched=sorted(lineage_tokens(row)&development_tokens)
        if matched:overlaps.append({'video':name,'tokens':matched})
        matched=sorted(lineage_tokens(row)&observed_tokens)
        if matched:seen.append({'video':name,'tokens':matched})
    reasons=[]
    if not development:reasons.append('EMPTY_DEVELOPMENT_REFERENCE')
    if not candidate_videos:reasons.append('EMPTY_TEST')
    digests=[r.get('source_sha256') or r.get('sha256') for r in candidate_videos]
    if len(set(digests))!=len(digests):reasons.append('DUPLICATE_TEST_VIDEO_CONTENT')
    if {r.get('source_label',r.get('label')) for r in candidate_videos}!={'0','1'}:
        reasons.append('TEST_REQUIRES_BOTH_SOURCE_CLASSES')
    if any(r.get('split')!='test' for r in candidate):reasons.append('NOT_DECLARED_TEST')
    if any(str(r.get('training_allowed','')).lower()!='false' for r in candidate):reasons.append('MISSING_TEST_TRAINING_PROHIBITION')
    if overlaps:reasons.append('DEVELOPMENT_LINEAGE_OVERLAP')
    if seen:reasons.append('PREVIOUSLY_OBSERVED_SOURCE_OR_LINEAGE')
    attestation=attestation or {}
    required=('never_used_for_training_or_model_selection','groups_and_donors_reviewed','labels_and_rights_reviewed',
              'person_ids_and_cross_roles_reviewed')
    if any(attestation.get(key) is not True for key in required) or not attestation.get('reviewer'):
        reasons.append('MISSING_TEST_PROVENANCE_REVIEW')
    if any(not r.get('group_id') or not r.get('pair_id') or not r.get('lineage_component_id') for r in candidate_videos):
        reasons.append('MISSING_GROUP_PAIR_OR_LINEAGE')
    if any(r.get('label',r.get('source_label'))=='1' and not r.get('donor_group_id') for r in candidate_videos):
        reasons.append('MISSING_FAKE_DONOR_LINEAGE')
    if any(not identity_complete(r) for r in candidate_videos+videos(development)):
        reasons.append('MISSING_REVIEWED_PERSON_OR_DONOR_IMAGE_IDENTITIES')
    if any(r.get('rights_status') not in {'CLEARED_FOR_EVALUATION','USER_CONSENT_VERIFIED','LICENSE_REVIEWED'}
           or not r.get('rights_evidence_id') for r in candidate_videos):
        reasons.append('MISSING_TEST_RIGHTS_EVIDENCE')
    return {'eligible_for_declared_separate_test':not reasons,'reasons':reasons,
            'candidate_videos':len(candidate_videos),'development_overlap':overlaps,'previously_observed':seen,
            'identity_matching_performed':False,'person_metadata_reviewed':attestation.get('person_ids_and_cross_roles_reviewed') is True,
            'pretrained_exposure_verified':False,
            'limits':'Metadata/attestation audit; no proof of identity-disjointness, unseen pretraining data or forensic ground truth.'}


def video_summary(rows):
    report=summarize(rows)
    positives=[r['fake_score'] for r in rows if r.get('fake_score') is not None and r['status']=='SUCCESS' and r['source_label']==1]
    negatives=[r['fake_score'] for r in rows if r.get('fake_score') is not None and r['status']=='SUCCESS' and r['source_label']==0]
    if any(not math.isfinite(p) or not 0<=p<=1 for p in positives+negatives):raise ValueError('Invalid video score')
    report['video_roc_auc_scored_only']=(sum(float(p>n)+.5*float(p==n) for p in positives for n in negatives)/
        (len(positives)*len(negatives)) if positives and negatives else None)
    report['unit']='video; exactly one aggregate per input video'
    return report
