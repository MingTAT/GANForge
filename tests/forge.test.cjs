const test=require('node:test'),assert=require('node:assert/strict')
const api=require('../docs/engine.js')
global.window={}
for(const n of ['archive','new','timeline','comparison'])require('../docs/'+n+'.js')
for(const id of ['ORIGINAL','ALIGNED']){
 const r=window[id]
 test(id+' · 10 quantized inferences match held reference samples',()=>{
  const model=api.generator(r),ref=api.decode(r.reference)
  const errs=[]
  for(let i=0;i<10;i++){
   const a=model.blend(i,(i+1)%10,0)
   assert.deepEqual(a,model.blend(2,i,1))
   assert.equal(a.length,784)
   a.forEach((x,j)=>errs.push(Math.abs(x-ref[i*784+j])))
  }
  const mae=errs.reduce((a,b)=>a+b,0)/errs.length
  console.log(id,'mean absolute grayscale error',mae)
  assert.ok(mae<6)
 })
 test(id+' · balanced challenge and opponent on same 16 samples',()=>{
  const cards=api.round(r.bank),correct=new Set(cards.flatMap((v,i)=>v.real?[i]:[]))
  assert.equal(correct.size,8)
  assert.ok(cards.every(c=>c.data.length===784&&c.score>=0&&c.score<=1))
  assert.equal(api.judge(cards,correct).human,16)
  assert.equal(api.judge(cards,correct).machine,cards.filter(c=>c.real===(c.score>=.5)).length)
  assert.throws(()=>api.judge(cards,new Set()))
 })
}
test('identical initial outputs, ten checkpoints × 32 inputs each',()=>{
 const {aligned,legacy}=window.TRAINING
 assert.equal(aligned[0].samples,legacy[0].samples)
 for(let r of [aligned,legacy])for(let epoch of [0,1,2,5,10,20,30,50,75,100])assert.equal(api.decode(r[epoch].samples).length,32*784)
 assert.notEqual(aligned[100].samples,legacy[100].samples)
})
test('four companion models at five points, eight fixed examples',()=>{
 for(let name of ['vae','dcgan','diffusion','conditional'])
 for(let t of [0,1,5,10,30])assert.equal(api.decode(window.COMPARE[name][t]).length,784*8)
})
