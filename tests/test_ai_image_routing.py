from pathlib import Path
from types import SimpleNamespace
import pytest
from backend.app import main
from backend.app.services import ai_image_detector as ai
from backend.app.services.preprocessing import MediaError

def engine(mode):
    instance=main.Engine.__new__(main.Engine)
    instance.image_model=mode;instance.ai_classifier=None
    instance.classifier=SimpleNamespace(device='cpu');instance.detector=object()
    return instance

def test_ai_image_route_does_not_use_face_swap_scores(monkeypatch):
    monkeypatch.setattr(ai,'ai_model_available',lambda:True)
    class Stub:
        def __init__(self,**kwargs):pass
        def analyze(self,path):return {'analysis_task':'ai_image_generation','label':'AI_GENERATED','ai_score':.9,'fake_score':None}
    monkeypatch.setattr(ai,'AIImageDetector',Stub)
    monkeypatch.setattr(main,'predict_image',lambda *a:pytest.fail('Face head must not provide AI score'))
    result=engine('auto').analyze(Path('sample.png'),Path('.'),lambda p:None)
    assert result['ai_score']==.9 and result['fake_score'] is None

def test_explicit_ai_profile_fails_instead_of_falling_back(monkeypatch):
    from backend.app.services.deepfake_detector import ModelError
    def fail(**kw):raise ModelError('Missing weights')
    monkeypatch.setattr(ai,'AIImageDetector',fail)
    monkeypatch.setattr(main,'predict_image',lambda *a:pytest.fail('No silent fallback'))
    with pytest.raises(MediaError,match='Missing weights'):
        engine('ai').analyze(Path('sample.png'),Path('.'),lambda p:None)

def test_unavailable_auto_keeps_face_analysis_explicitly_separate(monkeypatch):
    monkeypatch.setattr(ai,'ai_model_available',lambda:False)
    monkeypatch.setattr(main,'predict_image',lambda *a:{'label':'FAKE','status':'SUCCESS','faces_detected':1,
      'analysis_task':'face_manipulation_signals','ai_generation_assessment':{'supported':False,'label':None}})
    result=engine('auto').analyze(Path('sample.png'),Path('.'),lambda p:None)
    assert result['label']=='FAKE' and result['ai_generation_assessment']['label'] is None
