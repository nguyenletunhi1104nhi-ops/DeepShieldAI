import {test} from 'node:test';
import assert from 'node:assert/strict';
import {timestamp,reviewFrames,frameCsv} from './videoEvidence.js';
test('timestamps preserve half-second samples and minute rollover',()=>{assert.equal(timestamp(.5),'00:00.5');assert.equal(timestamp(59.96),'01:00');});
test('filter and sorting never label an unscored sample as suspicious',()=>{const data=[{timestamp_seconds:1,fake_score:null},{timestamp_seconds:.5,fake_score:.8},{timestamp_seconds:0,fake_score:.9}];assert.equal(reviewFrames(data,true).length,2);assert.equal(reviewFrames(data,true,.7,'time')[0].timestamp_seconds,0);assert.equal(data[0].fake_score,null);});
test('CSV includes missing scores but excludes images and escapes text',()=>{const result=frameCsv([{frame_index:0,timestamp_seconds:.5,fake_score:null,status:'=unsafe',thumbnail:'private-image'}]);assert.ok(result.includes('00:00.5'));assert.ok(result.includes("'=unsafe"));assert.ok(!result.includes('private-image'));});
