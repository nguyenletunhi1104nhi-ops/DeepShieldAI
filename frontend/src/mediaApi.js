const tasks=new Set(['ai_image_generation','face_manipulation_signals']);
const states=new Set(['queued','running','done','error','cancelled']);
export const isVideoFilename=name=>/\.(mp4|mov)$/i.test(name);

function errorMessage(data,fallback){
 if(typeof data?.detail==='string')return data.detail;
 if(typeof data?.detail?.message==='string')return data.detail.message;
 if(Array.isArray(data?.detail))return 'Yêu cầu API không hợp lệ. Kiểm tra file và mục tiêu phân tích.';
 return fallback;
}

async function jsonRequest(url,options,fetcher){
 const response=await fetcher(url,options);
 let data;
 try{data=await response.json();}catch{throw Error('Không đọc được phản hồi API. Kiểm tra backend đang chạy.');}
 if(!response.ok)throw Error(errorMessage(data,'API chưa xử lý được yêu cầu.'));
 return data;
}

export async function uploadMedia(file,imageTask,{signal,fetcher=fetch}={}){
 if(!file||! /\.(jpg|jpeg|png|mp4|mov)$/i.test(file.name))throw Error('Chọn ảnh JPG/PNG hoặc video MP4/MOV.');
 const task=isVideoFilename(file.name)?'face_manipulation_signals':imageTask;
 if(!tasks.has(task))throw Error('Chọn mục tiêu phân tích ảnh hợp lệ.');
 const query=new URLSearchParams({filename:file.name,analysis_task:task});
 const data=await jsonRequest(`/api/jobs?${query}`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:file,signal},fetcher);
 if(typeof data?.request_id!=='string'||!data.request_id)throw Error('API chưa trả mã tác vụ hợp lệ.');
 return data;
}

export async function getMediaJob(id,{signal,fetcher=fetch}={}){
 const data=await jsonRequest(`/api/jobs/${encodeURIComponent(id)}`,{signal},fetcher);
 if(!states.has(data?.state)||(data.state==='done'&&!data.result))throw Error('Trạng thái tác vụ từ API không hợp lệ.');
 return data;
}

export async function deleteMediaJob(id,{fetcher=fetch}={}){
 const response=await fetcher(`/api/jobs/${encodeURIComponent(id)}`,{method:'DELETE'});
 if(!response.ok&&response.status!==404)throw Error('Chưa xóa được tác vụ; server sẽ dọn theo thời hạn lưu.');
}

export async function explainMediaJob(id,consent,{signal,fetcher=fetch}={}){
 if(consent!==true)throw Error('Cần đồng ý gửi tóm tắt số liệu trước khi yêu cầu OpenAI.');
 return jsonRequest(`/api/jobs/${encodeURIComponent(id)}/explanation`,{
  method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({consent:true}),signal},fetcher);
}
