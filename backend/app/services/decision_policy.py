"""Versioned review-only demo policy; thresholds are not calibrated probabilities."""
PROFILE='face-manipulation-demo-review-v1'
LIMITATIONS=[
    'Điểm 0,70 không có nghĩa xác suất giả mạo 70%; model chưa được hiệu chỉnh xác suất.',
    'Chưa có tập test độc lập. Có thể báo nhầm video thật hoặc bỏ sót video bị ghép mặt.',
    'Nén, độ phân giải, góc mặt, ánh sáng và che khuất có thể làm thay đổi điểm.',
    'Lấy mẫu video có thể bỏ sót đoạn chỉnh sửa ngắn; điểm trung bình có thể làm loãng tín hiệu.',
    'Grad-CAM chỉ giải thích ảnh hưởng tới điểm model, không xác nhận vùng bị ghép.',
    'Không xác minh danh tính, người sống, ý định giả danh, nguồn camera hoặc công cụ chỉnh sửa.',
]


def decision_policy(thresholds,video_policy=None):
    default=(thresholds.real_max,thresholds.fake_min,thresholds.binary)==(.3,.7,.5)
    if video_policy is not None:
        default=default and video_policy.sample_fps==1. and video_policy.aggregation=='mean'
    return {'version':PROFILE if default else 'experimental-override',
            'purpose':'review_only','independent_test_validated':False,
            'probability_calibrated':False,'threshold_selection':'unchanged demo defaults; not optimized on observed validation',
            'low_max':thresholds.real_max,'alert_min':thresholds.fake_min,
            'binary_evaluation_only':thresholds.binary,
            'labels':{'REAL':'Chưa phát hiện dấu hiệu rõ','UNCERTAIN':'Chưa đủ căn cứ',
                      'FAKE':'Có dấu hiệu nghi ngờ ghép/thay mặt','INSUFFICIENT_DATA':'Không đủ dữ liệu để đánh giá'},
            'limitations':LIMITATIONS,
            'follow_up':'Xem nội dung gốc; với video, xem các mốc đã lấy mẫu. Yêu cầu nguồn gốc hoặc xác minh qua kênh độc lập. Không dùng riêng điểm model để quyết định giao dịch.'}
