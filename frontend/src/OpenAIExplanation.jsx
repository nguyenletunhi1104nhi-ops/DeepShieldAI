import {explainMediaJob} from './mediaApi.js';
import React,{useEffect,useRef,useState} from 'react';

export default function OpenAIExplanation({jobId,configured,value,onResult}) {
 const [consent,setConsent]=useState(false),[busy,setBusy]=useState(false),[error,setError]=useState('');
 const request=useRef(null),alive=useRef(true);
 useEffect(()=>{alive.current=true;return()=>{alive.current=false;request.current?.abort();};},[]);
 async function explain(){
  if(!consent||busy||!configured||value)return;
  setBusy(true);setError('');request.current=new AbortController();
  try{
   const data=await explainMediaJob(jobId,consent,{signal:request.current.signal});
   if(alive.current)onResult(data);
  }catch(e){if(alive.current&&e.name!=='AbortError')setError(e.message);}
  finally{if(alive.current)setBusy(false);}
 }
 return <section className="openai-explanation" aria-label="OpenAI giải thích kết quả"><h3>AI giải thích kết quả · OpenAI</h3>
 <p>Tùy chọn: gửi điểm model, số frame/độ phủ và tối đa 5 mốc nghi ngờ tới OpenAI. Không gửi ảnh, video, tên file hoặc API key lên trình duyệt. Có phí sử dụng API.</p>
 {!configured&&!value&&<p className="error">Chưa cấu hình API key ở backend. Mở Open-DeepShield-OpenAI.cmd trên máy để nhập key an toàn, sau đó mở lại web. Không gửi key qua chat.</p>}
 {value?<><p className="ai-explanation-text">{value.text}</p><small>{value.notice}</small></>:<>
 <label className="ai-consent"><input type="checkbox" checked={consent} disabled={busy||!configured} onChange={e=>setConsent(e.target.checked)}/> Tôi đồng ý gửi tóm tắt số liệu tới OpenAI để giải thích, có thể phát sinh phí.</label>
 <button className="report" disabled={!configured||!consent||busy} onClick={explain}>{busy?'Đang yêu cầu OpenAI…':'AI giải thích kết quả'}</button>
 </>}
 {error&&<p className="error" role="alert">{error} Điểm và kết quả model cục bộ vẫn giữ nguyên.</p>}
 <p className="caption">OpenAI chỉ đọc số liệu, chưa xem nội dung gốc; không phải lần kiểm định thật/giả thứ hai. Giải thích có thể sai.</p>
 </section>;
}
