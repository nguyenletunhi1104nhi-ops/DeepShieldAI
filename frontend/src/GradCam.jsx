import React,{useState} from 'react';

export default function GradCam({value}) {
 const [mode,setMode]=useState('overlay'),[opacity,setOpacity]=useState(50);
 if(!value)return null;
 return <section className="gradcam" aria-label="Giải thích Grad-CAM"><h3>Grad-CAM · vùng ảnh hưởng tới điểm model</h3>
 {value.status==='AVAILABLE'?<><p>Lớp mục tiêu: <strong>{value.target_class}</strong> · Điểm {value.explained_score.toFixed(3)}. Màu nóng thể hiện đóng góp dương mạnh hơn trong từng bản đồ.</p>
 <div className="cam-controls" role="group" aria-label="Chế độ xem heatmap">{[['original','Ảnh gốc'],['heatmap','Heatmap'],['overlay','Chồng lớp']].map(([key,text])=><button key={key} aria-pressed={mode===key} onClick={()=>setMode(key)}>{text}</button>)}</div>
 {mode==='overlay'&&<label className="cam-opacity">Độ đậm heatmap: {opacity}% <input aria-label="Độ đậm heatmap" type="range" min="0" max="100" value={opacity} onChange={e=>setOpacity(Number(e.target.value))}/></label>}
 <div className="cam-regions">{value.regions.map(region=><figure key={region.name}><div className="cam-stack"><img src={mode==='heatmap'?region.heatmap||region.overlay:region.original||region.overlay} alt={`${region.name} · ${mode==='original'?'ảnh gốc':mode==='heatmap'?'heatmap':'nền ảnh gốc'}`}/>{mode==='overlay'&&region.heat_overlay&&<img className="cam-layer" src={region.heat_overlay} style={{opacity:opacity/100}} alt="Lớp đóng góp dương; không phải mặt nạ giả mạo"/>}</div><figcaption>{region.name}{region.empty?' · Không có đóng góp dương rõ':''}<br/>Lưới gốc {region.native_map_size_wh?.join(' × ')}{region.bounds_xyxy_on_face&&<> · ROI trên crop mặt: {region.bounds_xyxy_on_face.join(', ')}</>}</figcaption></figure>)}</div>
 {mode!=='original'&&<p className="cam-legend">Xanh: đóng góp dương thấp → Đỏ: đóng góp dương cao. Chuẩn hóa riêng từng vùng.</p>}
 {value.direct_cam_check&&<p>Đối chiếu Direct CAM: {value.direct_cam_check.equivalent_within_tolerance?'khớp Grad-CAM trong dung sai':'chưa khớp'}. Đây là kiểm tra toán học, không chứng minh dự đoán đúng.</p>}
 <p>Phạm vi: {value.scope} · Lớp đặc trưng: {value.target_layer}</p></>:<p>{value.reason}</p>}
 <p>Heatmap không xác định vùng bị ghép và không chứng minh dự đoán đúng.</p>
 <details><summary>Giới hạn heatmap</summary><ul>{value.limitations?.map(text=><li key={text}>{text}</li>)}</ul></details>
 </section>;
}
