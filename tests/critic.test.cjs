'use strict'
const {test} = require('node:test')
const assert = require('node:assert/strict')
const critic = require('../docs/critic.js')
global.window = {}
require('../docs/archive.js')
const bank = window.ORIGINAL.bank
const real = Buffer.from(bank.real,'base64')
const sample = i => Uint8Array.from(real.subarray(784*i,784*(i+1)))

test('2023 model agrees with all real-image PyTorch scores', () => {
  assert.equal(bank.scoreReal.length,128)
  let max=0, sum=0
  bank.scoreReal.forEach((reference,i) => {
    const result = critic.score(sample(i))
    const delta = Math.abs(reference-result)
    max = Math.max(max,delta)
    sum += delta
    assert.equal(result>=0.5,reference>=0.5)
  })
  assert.ok(max<0.000005)
  console.log('2023 real-image scores · maximum absolute error',max,'· mean',sum/128)
})

test('each cell is the difference after erasing one 4 × 4 block, without changing input', () => {
  for (const i of [0,12,49]){
    const x = sample(i), z = critic.logit(x), effects = critic.occlusion(x)
    assert.deepEqual(x,sample(i))
    assert.equal(effects.length,49)
    assert.equal(critic.score(x),1/(1+Math.exp(-z)))
    for (let cell=0;cell<49;++cell) {
      const masked = x.map((v,j) => {
        const tile = Math.floor(j/112)*7 + Math.floor((j%28)/4)
        return tile===cell ? 0 : v
      })
      assert.equal(effects[cell],Math.fround(z-critic.logit(masked)))
    }
  }
})

test('a real sample moves by one pixel without losing ink and changes the decision', () => {
  const x = sample(12)
  const shifted = x.map((v,j) => j%28===0 ? 0 : x[j-1])
  assert.equal(x.reduce((a,b)=>a+b),shifted.reduce((a,b)=>a+b))
  assert.ok(Math.abs(critic.score(x)-0.9892701)<0.00001)
  assert.ok(Math.abs(critic.score(shifted)-0.0006525)<0.00001)
})

test('canvas byte arrays, empty drawing and malformed inputs', () => {
  const pixels = new Uint8ClampedArray(sample(49))
  assert.equal(critic.score(pixels),critic.score(sample(49)))
  assert.ok(critic.occlusion(new Uint8Array(784)).every(n=>n===0))
  for (const input of [null,'',new Uint8Array(783),new Uint8Array(785),new Float32Array(784)]) {
    for (const fn of Object.values(critic)) assert.throws(()=>fn(input),TypeError)
  }
})
