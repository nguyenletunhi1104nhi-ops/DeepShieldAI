export function timestamp(value) {
 const ticks=Math.round(Math.max(0,Number(value)||0)*10);
 return `${Math.floor(ticks/600).toString().padStart(2,'0')}:${(Math.floor(ticks/10)%60).toString().padStart(2,'0')}${ticks%10?'.'+ticks%10:''}`;
}
export function reviewFrames(frames,onlyHigh,threshold=.7,order='score') {
 return frames.filter(f=>!onlyHigh||(Number.isFinite(f.fake_score)&&f.fake_score>=threshold)).slice().sort((a,b)=>
  order==='time'?a.timestamp_seconds-b.timestamp_seconds:(b.fake_score??-1)-(a.fake_score??-1)||a.timestamp_seconds-b.timestamp_seconds);
}
export function frameCsv(frames,modelVersion='') {
 const quote=value=>`"${String(value??'').replace(/^[=+@-]/,"'$&").replaceAll('"','""')}"`;
 const columns=['frame_index','timestamp_seconds','timestamp','fake_score','label','status','faces_detected','model_version'];
 return [columns.join(','),...frames.map(f=>[f.frame_index,f.timestamp_seconds,timestamp(f.timestamp_seconds),f.fake_score,f.label,f.status,f.faces_detected,modelVersion].map(quote).join(','))].join('\r\n');
}
