"""Bounded Grad-CAM explanations of the actual classifier, never edit masks."""
import base64
import logging

import cv2
import numpy as np
import torch

LIMITATIONS = [
    'Vùng nóng ảnh hưởng tới điểm lớp mục tiêu; không xác nhận vùng bị giả mạo.',
    'Heatmap có độ phân giải thấp, được nội suy và chuẩn hóa riêng từng vùng; không so cường độ giữa ảnh/vùng.',
    'Model có thể dự đoán sai dù heatmap rõ. Không xác minh danh tính, người sống hoặc công cụ chỉnh sửa.',
    'Bản đồ chỉ giữ đóng góp dương; bản đồ rỗng không có nghĩa ảnh thật.',
]


def cam_map(activation, gradient):
    """Standard positive Grad-CAM, NCHW (one image), float32 CPU output."""
    if activation.ndim != 4 or activation.shape != gradient.shape or activation.shape[0] != 1:
        raise ValueError('Grad-CAM requires matching single-image NCHW tensors')
    heat = (activation.detach() * gradient.detach().mean((2, 3), keepdim=True)).sum(1).relu()[0]
    if not torch.isfinite(heat).all():
        raise ValueError('Nonfinite Grad-CAM')
    peak = float(heat.max())
    return (heat / peak if peak > 1e-12 else torch.zeros_like(heat)).float().cpu().numpy()


def direct_token_cam(tokens, classifier, target=0):
    """Exact signed per-token logit contribution for mean pooling + Linear."""
    if tokens.ndim!=3 or tokens.shape[0]!=1 or not isinstance(classifier,torch.nn.Linear):
        raise ValueError('Direct CAM requires single token sequence and Linear classifier')
    signed=tokens.detach() @ classifier.weight[target].detach()
    bias=classifier.bias[target].detach() if classifier.bias is not None else 0.
    reconstructed=signed.mean(1)+bias
    positive=signed.relu()
    peak=positive.max()
    normalized=positive/peak if float(peak)>1e-12 else torch.zeros_like(positive)
    if not torch.isfinite(signed).all():raise ValueError('Nonfinite Direct CAM')
    return signed,normalized,reconstructed


def render_region(rgb, heat, name, bounds=None):
    native_size = [int(v) for v in heat.shape[::-1]]
    heat = cv2.resize(heat, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    colored = cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(heat, 0, 1)*255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    # Zero evidence leaves the original pixels visible, avoiding a misleading solid blue map.
    alpha = .5*heat[..., None]
    overlay = np.uint8(np.clip(rgb*(1-alpha)+colored*alpha, 0, 255))
    rgba=np.dstack((colored,np.uint8(heat*255)))
    def encode(pixels,png=False):
        scale=min(1.,480/max(pixels.shape[:2]))
        if scale<1:pixels=cv2.resize(pixels,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        pixels=cv2.cvtColor(pixels,cv2.COLOR_RGBA2BGRA if pixels.shape[2]==4 else cv2.COLOR_RGB2BGR)
        ok,data=cv2.imencode('.png' if png else '.jpg',pixels,[] if png else [cv2.IMWRITE_JPEG_QUALITY,85])
        if not ok:raise ValueError('Could not encode Grad-CAM')
        return 'data:image/'+('png' if png else 'jpeg')+';base64,'+base64.b64encode(data).decode('ascii')
    return {'name': name, 'overlay': encode(overlay), 'original':encode(rgb),
            'heatmap':encode(colored),'heat_overlay':encode(rgba,True),
            'empty': bool(heat.max() <= 1e-12), 'native_map_size_wh': native_size,
            'bounds_xyxy_on_face': bounds}


def explanation(target, layer, score, regions, scope):
    return {'status': 'AVAILABLE', 'method': 'Grad-CAM', 'target_class': target,
            'target_layer': layer, 'explained_score': float(score), 'scope': scope,
            'regions': regions, 'limitations': LIMITATIONS}


def safe_explain(callback):
    try:
        return callback()
    except (RuntimeError, ValueError, KeyError, AttributeError):
        logging.getLogger(__name__).exception('Grad-CAM unavailable; prediction preserved')
        return {'status': 'UNAVAILABLE', 'reason': 'Không tạo được heatmap cho mẫu này; giữ nguyên kết quả dự đoán.',
                'regions': [], 'limitations': LIMITATIONS}
