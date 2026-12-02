import base64
import time

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.services.gradcam import cam_map,direct_token_cam,render_region
from backend.app.services.face_regions import extract_regions
from tests.test_face_regions import metadata
from tests.test_web_api import finish


@pytest.mark.parametrize('target',[0,1])
def test_direct_cam_reconstructs_logit_and_matches_gradcam(target):
    torch.manual_seed(42)
    tokens=torch.randn(1,12,5,dtype=torch.float64,requires_grad=True)
    head=torch.nn.Linear(5,2).double()
    logits=head(tokens.mean(1))
    gradient,=torch.autograd.grad(logits[0,target],tokens)
    signed,direct,reconstructed=direct_token_cam(tokens,head,target)
    torch.testing.assert_close(reconstructed,logits[:,target])
    reshape=lambda x:x.transpose(1,2).reshape(1,5,3,4)
    np.testing.assert_allclose(cam_map(reshape(tokens),reshape(gradient)),direct.reshape(3,4),atol=1e-7)
    # Signed contribution, not the positive display map, reconstructs the logit.
    torch.testing.assert_close(signed.mean(1)+head.bias[target],reconstructed)
    epsilon=1e-5
    changed=tokens.detach().clone();changed[0,2,3]+=epsilon
    finite_difference=(head(changed.mean(1))[0,target]-logits[0,target])/epsilon
    torch.testing.assert_close(finite_difference,gradient[0,2,3],atol=1e-9,rtol=1e-6)


def test_roi_pixels_and_heatmap_bounds_refer_to_same_crop():
    y,x=np.indices((256,256));rgb=np.stack((x,y,(x+y)%256),2).astype(np.uint8)
    result=extract_regions(rgb,metadata())
    for name in ('eyes','mouth'):
        bounds=result['regions'][name]['used_xyxy_on_face'];left,top,right,bottom=bounds
        pixels=result['images'][name]
        expected=cv2.resize(rgb[top:bottom,left:right],(pixels.shape[1],pixels.shape[0]),interpolation=cv2.INTER_CUBIC)
        np.testing.assert_array_equal(pixels,expected)
        region=render_region(pixels,np.ones((2,4),np.float32),name,bounds)
        assert region['bounds_xyxy_on_face']==bounds
        data=base64.b64decode(region['heat_overlay'].split(',')[1])
        rgba=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)
        assert rgba.shape==(*pixels.shape[:2],4) and np.all(rgba[:,:,3]==255)


@pytest.mark.parametrize('expired',[False,True])
def test_heatmap_results_and_files_removed_together(tmp_path,expired):
    class Engine:
        def analyze(self,path,directory,progress):
            (directory/'preview.mp4').write_bytes(b'test preview')
            (directory/'test-heatmap.png').write_bytes(b'test heatmap')
            return {'status':'SUCCESS','gradcam':{'regions':[{'overlay':'data:image/png;base64,TEST'}]}}
    app=create_app(tmp_path,Engine,ttl=600)
    with TestClient(app) as client:
        key=client.post('/api/jobs?filename=test.png',content=b'test').json()['request_id']
        assert finish(client,key)['result']['gradcam']['regions']
        assert client.get('/api/jobs/'+key).headers['cache-control']=='no-store'
        assert not list(tmp_path.glob('*/input*'))
        if expired:
            app.state.jobs.items[key]['finished']=time.time()-601
        else:
            assert client.delete('/api/jobs/'+key).status_code==200
        assert client.get('/api/jobs/'+key).status_code==404
        assert client.get('/api/jobs/'+key+'/media').status_code==404
        assert key not in app.state.jobs.items and not list(tmp_path.iterdir())
