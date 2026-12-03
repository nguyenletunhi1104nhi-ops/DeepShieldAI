import test from 'node:test';
import assert from 'node:assert/strict';
import {uploadMedia,getMediaJob,deleteMediaJob,explainMediaJob} from './mediaApi.js';

const response=(data,status=200)=>({ok:status>=200&&status<300,status,json:async()=>data});

test('image tasks reach API explicitly; filename keeps Unicode and query characters',async()=>{
 for(const task of ['ai_image_generation','face_manipulation_signals']){
  const file={name:'ảnh & mặt #1.JPG'};
  await uploadMedia(file,task,{fetcher:async(url,options)=>{
   const query=new URL(url,'http://localhost').searchParams;
   assert.equal(query.get('filename'),file.name);assert.equal(query.get('analysis_task'),task);
   assert.equal(options.body,file);assert.equal(options.headers['Content-Type'],'application/octet-stream');
   return response({request_id:'test-job'},202);
  }});
 }
});

test('video always requests face manipulation even after image AI was selected',async()=>{
 await uploadMedia({name:'video.MOV'},'ai_image_generation',{fetcher:async url=>{
  assert.equal(new URL(url,'http://localhost').searchParams.get('analysis_task'),'face_manipulation_signals');
  return response({request_id:'test-job'},202);
 }});
});

test('failed or malformed API response cannot become a successful result',async()=>{
 await assert.rejects(uploadMedia({name:'image.png'},'ai_image_generation',{fetcher:async()=>response({detail:'Chưa có model'},503)}),/Chưa có model/);
 await assert.rejects(uploadMedia({name:'image.png'},'ai_image_generation',{fetcher:async()=>response({})}),/mã tác vụ/);
 await assert.rejects(getMediaJob('id',{fetcher:async()=>response({state:'done'})}),/không hợp lệ/);
 await assert.rejects(getMediaJob('id',{fetcher:async()=>({ok:true,json:async()=>{throw Error('HTML instead');}})}),/backend/);
});

test('OpenAI cannot be requested without consent, and receives only consent and job ID',async()=>{
 let calls=0;
 const fetcher=async(url,options)=>{
  calls++;assert.equal(url,'/api/jobs/test%2Fid/explanation');
  assert.deepEqual(JSON.parse(options.body),{consent:true});
  return response({text:'Mock explanation'});
 };
 await assert.rejects(explainMediaJob('test/id',false,{fetcher}),/đồng ý/);assert.equal(calls,0);
 assert.equal((await explainMediaJob('test/id',true,{fetcher})).text,'Mock explanation');assert.equal(calls,1);
});

test('OpenAI quota errors remain readable and expired jobs can be cleared',async()=>{
 await assert.rejects(explainMediaJob('id',true,{fetcher:async()=>response({detail:{code:'QUOTA',message:'Kiểm tra quota'}},429)}),/Kiểm tra quota/);
 await deleteMediaJob('expired',{fetcher:async()=>response({},404)});
 const job=await getMediaJob('id',{fetcher:async()=>response({state:'done',result:{label:'UNCERTAIN',fake_score:.5}})});
 assert.equal(job.result.fake_score,.5);
});
