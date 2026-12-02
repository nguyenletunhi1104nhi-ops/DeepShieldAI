import GradCam from './GradCam.jsx';
import React,{useEffect,useState} from 'react';
import {timestamp,reviewFrames,frameCsv} from './videoEvidence.js';

export default function VideoEvidence({result,onSeek}) {
 const frames=result.frame_scores||[],summary=result.video_summary;
 const threshold=summary?.high_score_threshold??result.thresholds?.fake_min??.7;
 const [active,setActive]=useState(null),[onlyHigh,setOnlyHigh]=useState(false),[order,setOrder]=useState('score'),[expanded,setExpanded]=useState(false);
 useEffect(()=>{setActive(null);setOnlyHigh((result.suspicious_frames||[]).length>0);setExpanded(false);},[result]);
 const candidates=reviewFrames(frames,onlyHigh,threshold,order);
 const current=frames.find(f=>f.frame_index===active)||reviewFrames(frames,false,threshold)[0];
 function inspect(frame){setActive(frame.frame_index);onSeek(frame.timestamp_seconds);}
 function csv(){const url=URL.createObjectURL(new Blob(['\uFEFF',frameCsv(frames,result.model_version)],{type:'text/csv;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='deepshield-frames.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
 return <section className="video-evidence" aria-label="Timestamp và khung hình cần xem lại">
  {summary&&<div className="evidence-summary"><strong>{summary.scored_frames}/{summary.sampled_frames} mẫu có điểm</strong><span>{summary.high_score_frames} mẫu điểm cao · {summary.unscored_frames} mẫu chưa chấm được</span>{summary.peak&&<span>Điểm cao nhất {summary.peak.fake_score.toFixed(3)} tại <button onClick={()=>inspect(frames.find(f=>f.frame_index===summary.peak.frame_index))}>{timestamp(summary.peak.timestamp_seconds)}</button></span>}</div>}
  <div className="section-label">Điểm theo thời gian <span>Bấm để dừng video tại mốc đã lấy mẫu</span></div>
  <div className="timeline" role="group" aria-label="Điểm nghi ngờ từng khung hình">{frames.map((f,i)=><button key={f.frame_index} className={`${f.fake_score==null?'missing':f.fake_score>=threshold?'high':'low'} ${current?.frame_index===f.frame_index?'active-frame':''}`} aria-pressed={current?.frame_index===f.frame_index} onClick={()=>inspect(f)} title={`${timestamp(f.timestamp_seconds)} · ${f.fake_score==null?'Không có điểm':f.fake_score.toFixed(3)}`}><span style={{height:`${f.fake_score==null?5:Math.max(6,f.fake_score*100)}%`}}/><small style={{visibility:current?.frame_index===f.frame_index||i%Math.max(1,Math.ceil(frames.length/6))===0?'visible':'hidden'}}>{timestamp(f.timestamp_seconds)}</small></button>)}</div>
  <div className="legend"><i/>Điểm cao <i/>Điểm thấp hoặc trung gian <i/>Không có điểm</div>
  <div className="segments">{result.suspicious_moments?.map((moment,i)=><button key={i} onClick={()=>inspect(frames.find(f=>f.timestamp_seconds===moment.peak_seconds))}>Mẫu điểm cao {timestamp(moment.start_seconds)}{moment.end_seconds!==moment.start_seconds?`–${timestamp(moment.end_seconds)}`:''} · {moment.samples} mẫu</button>)}</div>
  <p className="evidence-note">Mốc thuộc bản video xem lại. Các mẫu điểm cao không xác định chính xác đoạn giả mạo.</p>
  {current&&<figure className="frame-inspector"><div className="frame-images">{(current.context_thumbnail||current.thumbnail)?<img className="context-image" src={current.context_thumbnail||current.thumbnail} alt={`${current.context_thumbnail?'Khung hình video':'Crop mặt'} tại ${timestamp(current.timestamp_seconds)}`}/>:<p>Không có crop mặt hợp lệ tại mốc này. Bạn vẫn có thể xem lại video.</p>}{current.context_thumbnail&&current.thumbnail&&<img className="face-inset" src={current.thumbnail} alt="Khuôn mặt được model phân tích"/>}</div><figcaption><strong>{timestamp(current.timestamp_seconds)}</strong><span>{current.fake_score==null?'Chưa có điểm':`Điểm model: ${current.fake_score.toFixed(3)}`}</span><small>{current.context_thumbnail?'Khung hình video và crop mặt':'Crop khuôn mặt'} · #{current.frame_index}</small></figcaption></figure>}
  <p className="evidence-note">Grad-CAM chỉ tạo cho mẫu hợp lệ có điểm cao nhất. Chọn mẫu đó để xem heatmap; không phải bản đồ toàn video.</p>
  <GradCam value={current?.gradcam}/>
  <div className="evidence-controls"><label><input type="checkbox" checked={onlyHigh} onChange={e=>{setOnlyHigh(e.target.checked);setExpanded(false);}}/> Chỉ mẫu điểm cao</label><label>Sắp xếp <select value={order} onChange={e=>setOrder(e.target.value)}><option value="score">Điểm cao trước</option><option value="time">Theo thời gian</option></select></label></div>
  {!candidates.length&&<p className="evidence-note">Không có mẫu vượt ngưỡng điểm cao trong các frame đã chấm.</p>}
  <div className="thumbs">{(expanded?candidates:candidates.slice(0,8)).map(f=><button key={f.frame_index} aria-pressed={current?.frame_index===f.frame_index} onClick={()=>inspect(f)}>{f.thumbnail?<img src={f.thumbnail} alt={`Crop mặt ${timestamp(f.timestamp_seconds)}`}/>:<div className="missing-thumb">Chưa có crop</div>}<span>{timestamp(f.timestamp_seconds)}<b>{f.fake_score==null?'—':f.fake_score.toFixed(3)}</b></span></button>)}</div>
  {candidates.length>8&&<button className="report" onClick={()=>setExpanded(!expanded)}>{expanded?'Thu gọn':`Xem đủ ${candidates.length} mẫu`}</button>}
  <button className="report frame-export" onClick={csv} disabled={!frames.length}>↓ Tải điểm từng frame CSV</button>
 </section>;
}
