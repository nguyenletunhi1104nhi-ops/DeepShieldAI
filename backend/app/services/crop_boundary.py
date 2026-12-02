"""Explicit crop-border experiment, separate from the production crop default."""
import math

import cv2
import numpy as np


class CropBoundaryError(ValueError):
    pass


def render_crop(bgr, requested_xyxy, bbox_xywh, size=256, mode='reflect'):
    box=np.asarray(requested_xyxy,dtype=np.float64)
    face=np.asarray(bbox_xywh,dtype=np.float64)
    if (box.shape!=(4,) or face.shape!=(4,) or not np.isfinite(box).all() or
        not np.isfinite(face).all() or (face[2:]<=0).any() or size<1):
        raise CropBoundaryError('INVALID_CROP_GEOMETRY')
    if not np.array_equal(box,np.round(box)):
        raise CropBoundaryError('RECORDED_INTEGER_CROP_REQUIRED')
    left,top,right,bottom=map(int,box)
    requested_side=right-left
    if requested_side<1 or bottom-top!=requested_side:
        raise CropBoundaryError('SQUARE_CROP_REQUIRED')
    height,width=bgr.shape[:2]
    if mode=='shift_inside':
        side=min(requested_side,width,height)
        left=min(max(0,math.floor((box[0]+box[2]-side)/2)),width-side)
        top=min(max(0,math.floor((box[1]+box[3]-side)/2)),height-side)
        right,bottom=left+side,top+side
    elif mode=='reflect':
        side=requested_side
    else:
        raise CropBoundaryError('UNKNOWN_BORDER_MODE')
    x1,y1,x2,y2=max(0,left),max(0,top),min(width,right),min(height,bottom)
    if x2<=x1 or y2<=y1:raise CropBoundaryError('EMPTY_CROP')
    fx,fy,fw,fh=face
    fx1,fy1,fx2,fy2=max(0,fx),max(0,fy),min(width,fx+fw),min(height,fy+fh)
    visible_area=max(0,fx2-fx1)*max(0,fy2-fy1)
    retained_area=max(0,min(x2,fx2)-max(x1,fx1))*max(0,min(y2,fy2)-max(y1,fy1))
    retained=retained_area/visible_area if visible_area>0 else 0
    if mode=='shift_inside' and retained<.999:
        raise CropBoundaryError('FACE_WOULD_BE_CUT')
    padding=[max(0,-top),max(0,bottom-height),max(0,-left),max(0,right-width)]
    pixels=bgr[y1:y2,x1:x2]
    if mode=='reflect':pixels=cv2.copyMakeBorder(pixels,*padding,cv2.BORDER_REFLECT_101)
    rgb=cv2.cvtColor(cv2.resize(pixels,(size,size),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB)
    return rgb,{'border_mode':mode,'requested_xyxy':list(map(int,box)),
        'crop_xyxy_unclipped':[left,top,right,bottom],'crop_xyxy_clipped':[x1,y1,x2,y2],
        'padding_tblr':padding,'requested_side':requested_side,'actual_side':side,
        'context_reduced':side<requested_side,'visible_face_retained_fraction':retained,
        'shift_xy':[left-int(box[0]),top-int(box[1])],'output_size':size}
