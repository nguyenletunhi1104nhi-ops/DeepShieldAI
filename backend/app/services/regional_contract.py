"""Frozen geometry used to train the published regional heads."""
from dataclasses import asdict

from .deepfake_detector import MODEL_CONFIG,ModelError

GEOMETRY_KEYS=('size','margin','mean','std','min_face_size','interpolation','alignment','alignment_scale')
NORMALIZATION='h264_24fps_max720_crf20'


def validate_contract(contract,encoder_config=None):
    expected=asdict(MODEL_CONFIG)
    supplied=contract.get('preprocessing',{})
    for key in GEOMETRY_KEYS:
        actual=supplied.get(key)
        target=expected[key]
        if key in ('mean','std'):
            actual=tuple(actual) if isinstance(actual,(tuple,list)) else actual
        if actual!=target:raise ModelError('Regional training alignment/preprocessing mismatch: '+key)
        if encoder_config is not None and getattr(encoder_config,key)!=target:
            raise ModelError('Regional model requires its trained square-crop contract: '+key)
    if contract.get('normalization')!=NORMALIZATION:
        raise ModelError('Regional video normalization differs from training')
    return supplied
