"""Video metrics with connected-source cluster bootstrap and honest low-FPR resolution."""
from collections import defaultdict
import math

import numpy as np

from backend.video_evaluation import lineage_tokens


def connected_groups(manifest):
    """Join all known people across donor/target roles and all shared source tokens."""
    parents = {}
    def find(x):
        parents.setdefault(x, x)
        if parents[x] != x:parents[x] = find(parents[x])
        return parents[x]
    owners = {}
    for row in manifest:
        name = row.get('source_video_id') or row.get('asset_id')
        find(name)
        for token in lineage_tokens(row):
            if token in owners:parents[find(name)] = find(owners[token])
            else:owners[token] = name
    return {name: find(name) for name in parents}


def auc(positive, negative):
    if not len(positive) or not len(negative):return None
    negatives = np.sort(negative)
    left = np.searchsorted(negatives, positive, side='left')
    right = np.searchsorted(negatives, positive, side='right')
    return float(np.sum((left+right)/2)/(len(positive)*len(negative)))


def points(rows, real_max=.3, fake_min=.7):
    if not 0 <= real_max < fake_min <= 1:raise ValueError('Invalid fixed thresholds')
    scored = [r for r in rows if r['status']=='SUCCESS' and r.get('fake_score') is not None]
    if any(r['source_label'] not in (0,1) for r in rows):raise ValueError('Binary source labels required')
    if any(not math.isfinite(r['fake_score']) or not 0<=r['fake_score']<=1 for r in scored):
        raise ValueError('Invalid model scores')
    positive = np.array([r['fake_score'] for r in scored if r['source_label']==1])
    negative = np.array([r['fake_score'] for r in scored if r['source_label']==0])
    real_inputs = sum(r['source_label']==0 for r in rows)
    fake_inputs = len(rows)-real_inputs
    alerts = lambda y: sum(r['source_label']==y and r['fake_score']>=fake_min for r in scored)
    uncertain = sum(real_max<r['fake_score']<fake_min for r in scored)
    unscorable = len(rows)-len(scored)
    return {'roc_auc_scored_only': auc(positive,negative),
        'alert_tpr_all_fake_inputs': alerts(1)/fake_inputs if fake_inputs else None,
        'alert_fpr_all_real_inputs': alerts(0)/real_inputs if real_inputs else None,
        'alert_tpr_scored_fake': alerts(1)/len(positive) if len(positive) else None,
        'alert_fpr_scored_real': alerts(0)/len(negative) if len(negative) else None,
        'uncertain_rate_all_inputs': uncertain/len(rows) if rows else None,
        'unscorable_rate_all_inputs': unscorable/len(rows) if rows else None,
        'abstention_rate_all_inputs': (uncertain+unscorable)/len(rows) if rows else None}


def tpr_at_fpr(rows, targets=(.01,.05)):
    scored = [r for r in rows if r['status']=='SUCCESS' and r.get('fake_score') is not None]
    positive = np.array([r['fake_score'] for r in scored if r['source_label']==1])
    negative = np.array([r['fake_score'] for r in scored if r['source_label']==0])
    result = {}
    for target in targets:
        if not 0 < target < 1:raise ValueError('FPR target must be in (0,1)')
        best_tpr, best_fpr = None, None
        if len(positive) and len(negative):
            best_tpr, best_fpr = 0., 0.
            # Unique observed thresholds, no interpolation through ties or invented fractional false positives.
            thresholds = np.unique(np.concatenate((positive,negative)))
            fprs = (len(negative)-np.searchsorted(np.sort(negative),thresholds,side='left'))/len(negative)
            tprs = (len(positive)-np.searchsorted(np.sort(positive),thresholds,side='left'))/len(positive)
            for fpr,tpr in zip(fprs,tprs):
                if fpr <= target+1e-12 and tpr > best_tpr:best_tpr,best_fpr=float(tpr),float(fpr)
        result[str(target)] = {'empirical_tpr_at_or_below_fpr':best_tpr,'achieved_empirical_fpr':best_fpr,
            'scored_real_videos':len(negative), 'fpr_resolution':1/len(negative) if len(negative) else None,
            'resolution_sufficient':len(negative)>0 and 1/len(negative)<=target+1e-12,
            'purpose':'descriptive ROC only; never select a deployment threshold from test',
            'minimum_real_for_one_empirical_false_positive':math.ceil(1/target)}
    return result


def evaluate_statistics(rows, group_by_video, repetitions=2000, seed=42, real_max=.3, fake_min=.7):
    if repetitions < 100:raise ValueError('At least 100 bootstrap repetitions required')
    names = [r['source_video_id'] for r in rows]
    if len(names)!=len(set(names)):raise ValueError('Exactly one aggregate per video is required')
    if any(name not in group_by_video for name in names):raise ValueError('Missing bootstrap source groups')
    grouped = defaultdict(list)
    for row in rows:grouped[group_by_video[row['source_video_id']]].append(row)
    point = points(rows,real_max,fake_min)
    intervals = {key:None for key in point}
    valid = {key:0 for key in point}
    if len(grouped)>=2:
        values = {key:[] for key in point}
        clusters = list(grouped.values())
        rng = np.random.default_rng(seed)
        for _ in range(repetitions):
            sample = [row for index in rng.integers(0,len(clusters),len(clusters)) for row in clusters[index]]
            for key,value in points(sample,real_max,fake_min).items():
                if value is not None:values[key].append(value)
        for key,results in values.items():
            valid[key]=len(results)
            if len(results)>=.8*repetitions:
                intervals[key]=np.quantile(results,[.025,.975]).tolist()
    negatives = [r for r in rows if r['source_label']==0 and r['status']=='SUCCESS' and r.get('fake_score') is not None]
    zero_fp_upper = (1-.05**(1/len(negatives)) if negatives and
                     all(r['fake_score']<fake_min for r in negatives) else None)
    return {'point_estimates':point,'cluster_bootstrap_ci95':intervals,
        'bootstrap':{'groups':len(grouped),'repetitions':repetitions,'seed':seed,'valid_replicates':valid,
            'status':'INSUFFICIENT_INDEPENDENT_GROUPS' if len(grouped)<2 else 'COMPUTED',
            'warning':'Few or unreviewed clusters limit interpretation; bootstrap cannot create new people.'},
        'tpr_at_fixed_fpr_descriptive':tpr_at_fpr(rows),
        'zero_false_positive_upper95_one_sided_binomial':zero_fp_upper,
        'binomial_bound_limits':'Assumes independent REAL videos; not a replacement for person-cluster inference.',
        'thresholds':{'real_max':real_max,'fake_min':fake_min},
        'evaluation_unit':'one aggregate per video; resample whole connected person/source groups'}


def assess_acceptance(statistics, protocol, separate_test=False):
    point=statistics['point_estimates']
    targets=protocol['acceptance_targets']
    checks={'tpr':point['alert_tpr_all_fake_inputs'] is not None and point['alert_tpr_all_fake_inputs']>=targets['tpr_min'],
        'fpr':point['alert_fpr_scored_real'] is not None and point['alert_fpr_scored_real']<=targets['fpr_max'],
        'abstention':point['abstention_rate_all_inputs'] is not None and point['abstention_rate_all_inputs']<=targets['abstention_rate_max']}
    intervals=statistics['cluster_bootstrap_ci95']
    enough_ci=all(intervals[k] is not None for k in ('alert_tpr_all_fake_inputs','alert_fpr_scored_real','abstention_rate_all_inputs'))
    fpr=statistics['tpr_at_fixed_fpr_descriptive'][str(targets['fpr_max'])]
    evidence=bool(separate_test and enough_ci and fpr['resolution_sufficient'])
    return {'point_target_checks':checks,'point_targets_met':all(checks.values()),
        'separate_test':separate_test,'intervals_available':enough_ci,'fpr_resolution_sufficient':fpr['resolution_sufficient'],
        'status':'FAIL_TARGETS' if not all(checks.values()) else 'PASS_DEMO_POINT_TARGETS' if evidence else 'NOT_VALIDATED',
        'limits':'Point-target acceptance is not a guarantee on population CI bounds or a production certification.'}
