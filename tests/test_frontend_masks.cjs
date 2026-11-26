// Run with node --test tests/test_frontend_masks.cjs.
const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../outputs/triple_diff/explorer/index.html'),'utf8');
const restore=vm.runInNewContext('('+source.match(/function restoreMasks\(v\)\{[^\n]+/)[0]+')');
test('noise-free results keep absent uncertainty objects while restoring masked arrays',()=>{
 const result=restore({interferometry:{uncertainty:null,instrument_prediction:null},pupil:[[1,null]],sigma:[null,.1]});
 assert.equal(result.interferometry.uncertainty,null);
 assert.equal(result.interferometry.instrument_prediction,null);
 assert(Number.isNaN(result.pupil[0][1]));
 assert(Number.isNaN(result.sigma[0]));
 assert.equal(result.sigma[1],.1);
 assert.equal(result.interferometry.uncertainty?.log_ratio_sigma[2],undefined);
});
test('Run is Done only for the successfully extracted current revision',()=>{
 const button={};const context=vm.createContext({busy:false,fullRun:false,completedRevision:-1,revision:0,$:()=>button});
 vm.runInContext(source.match(/function updateRunButton\(\)\{[^\n]+/)[0],context);
 vm.runInContext('updateRunButton()',context);assert.equal(button.textContent,'Run');assert.equal(button.disabled,false);
 vm.runInContext('completedRevision=revision;updateRunButton()',context);assert.equal(button.textContent,'Done');assert.equal(button.disabled,true);
 vm.runInContext('revision++;updateRunButton()',context);assert.equal(button.textContent,'Run');assert.equal(button.disabled,false);
 vm.runInContext('busy=true;updateRunButton()',context);assert.equal(button.textContent,'Running…');assert.equal(button.disabled,true);
 vm.runInContext('busy=false;completedRevision=-1;updateRunButton()',context);assert.equal(button.textContent,'Run');assert.equal(button.disabled,false);
});
