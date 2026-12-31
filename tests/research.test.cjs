'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const {gunzipSync} = require('node:zlib')
const F = require('../docs/engine.js')
const M = require('../docs/metrics.js')
global.window = {}
for (const file of ['archive','new','timeline','journey','comparison','conditional','nearest','evidence']) {
  require('../docs/'+file+'.js')
}
const {ORIGINAL, ALIGNED, TRAINING, JOURNEY, COMPARE, CONDITION, NEAREST, EVIDENCE} = window
const frame = (data, n) => data.subarray(n*784, (n+1)*784)

test('both stopwatches track the third fixed input through all 101 real frames', () => {
  for (const mode of ['legacy','aligned']) {
    const records = JOURNEY.stream[mode]
    assert.equal(records.length, 101)
    assert.equal(records[0].wall, 0)
    for (const [epoch, record] of records.entries()) {
      assert.equal(F.decode(record.probe).length, 784)
      if (epoch) {
        assert.ok(record.cpu > records[epoch-1].cpu)
        assert.ok(record.wall > records[epoch-1].wall)
        assert.ok(record.loss.every(Number.isFinite))
      }
      const snapshot = TRAINING[mode][epoch]
      if (snapshot) {
        assert.deepEqual(F.fixed(snapshot, 2), F.decode(record.probe))
        assert.deepEqual(snapshot.loss, record.loss)
      }
    }
  }
})

test('all twenty replay challenges pair the original MNIST test bank with the correct generator snapshot', () => {
  assert.equal(F.checkpoint(window,'archive',null), ORIGINAL.bank)
  for (const mode of ['legacy','aligned']) {
    for (const epoch of [0,1,2,5,10,20,30,50,75,100]) {
      const bank = F.checkpoint(window,mode,epoch)
      assert.equal(bank.real, ORIGINAL.bank.real)
      assert.equal(bank.fake, TRAINING[mode][epoch].samples)
      assert.equal(bank.scoreReal.length, 128)
      assert.equal(bank.scoreFake.length, 32)
      const cards = F.round(bank, () => 0.31)
      assert.equal(cards.filter(c=>c.real).length,8)
      assert.equal(cards.filter(c=>!c.real).length,8)
      assert.ok(cards.every(c=>c.data.length===784 && c.score>=0 && c.score<=1))
    }
  }
  const scores = JOURNEY.scores.aligned[100].real
  for (const [i, value] of scores.entries()) assert.ok(Math.abs(ALIGNED.bank.scoreReal[i]-value) < 1e-5)
})

test('joint false positives and joint false negatives stay distinct', () => {
  const cards = Array.from({length:16}, (_,i) => ({real:i<8,score:i>0 && i<=8 ? .5 : .49}))
  const choice = new Set([1,2,3,4,5,6,7,8])
  assert.deepEqual(F.breakdown(cards,choice), {human:14,machine:14,shared:[8],sharedReal:[0],acceptedFake:1})
  assert.throws(()=>F.breakdown(cards, new Set([1,2,3,4,5,6,7,-1])))
})

test('all ten digit prompts at all eight seeds match the PyTorch reference within quantization error', () => {
  const ask = F.conditional(CONDITION)
  const archive = F.decode(COMPARE.conditional[30])
  let error = 0
  for (let label=0; label<10; ++label) {
    const reference = F.decode(CONDITION.references[label])
    for (let i=0; i<8; ++i) {
      const expected = frame(reference,i)
      const mae = M.mad(ask(label,i),expected)
      assert.ok(mae < .25)
      error += mae
      if (label===i) assert.deepEqual(expected,frame(archive,i))
    }
  }
  assert.ok(error/80 < .12)
  assert.throws(()=>ask(10,7))
  assert.throws(()=>ask(7,-1))
})

test('48 diffusion steps, VAE endpoints and DCGAN maps line up with the recorded 30th epoch', () => {
  assert.equal(EVIDENCE.denoise.length,49)
  assert.equal(EVIDENCE.denoise[48], COMPARE.diffusion[30])
  for (const image of EVIDENCE.denoise) assert.equal(F.decode(image).length,8*784)
  assert.equal(EVIDENCE.maps.length,2)
  for (const image of EVIDENCE.maps) assert.equal(F.decode(image).length,8*784)
  const vae = F.decode(COMPARE.vae[30])
  for (let i=0; i<8; ++i) {
    const path = F.decode(EVIDENCE.paths[i])
    assert.equal(path.length,9*784)
    assert.ok(M.mad(frame(path,0),frame(vae,i))<.01)
    assert.ok(M.mad(frame(path,8),frame(vae,(i+1)%8))<.01)
  }
})

function mnist(name,offset) {
  const file = path.join(__dirname,'../data/MNIST/raw/',name+'-ubyte.gz')
  return gunzipSync(fs.readFileSync(file)).subarray(offset)
}

// Independent brute-force audit of the precomputed matrix-search results.
function nearest(query,bytes,n) {
  let best = Infinity, index
  for (let j=0; j<n; ++j) {
    let sum = 0
    for (let i=0; i<784; ++i) {
      const d = query[i]-bytes[784*j+i]
      sum += d*d
      if (sum>=best) break
    }
    if (sum<best) { best=sum; index=j }
  }
  return {index, rms:Math.sqrt(best/784)}
}

test('the 3 to 8 probe retrieves the exact nearest MNIST image, label and index for each generator', () => {
  const images = mnist('train-images-idx3',16), labels = mnist('train-labels-idx1',8)
  for (const [k,record] of [ORIGINAL,ALIGNED].entries()) {
    const model = F.generator(record), find = F.neighbours(NEAREST[k])
    assert.equal(F.decode(NEAREST[k].refs).length,101*100*2)
    assert.equal(NEAREST[k].count, k===0 ? 60000 : 4096)
    for (const step of [0,58,69,100]) {
      const a = find(3,8,step)
      const img = M.ink(model.blend(3,8,step/100),k===0)
      assert.equal(a.id, nearest(img,images,a.count).index)
      assert.equal(a.label, labels[a.id])
      assert.deepEqual(a.data, Uint8Array.from(frame(images,a.id)))
    }
  }
})

test('recompute all five quality and diversity measurements from the raw 10,000-image test split', () => {
  const images = mnist('t10k-images-idx3',16)
  assert.equal(images.length,10000*784)
  for (const key of ['aligned','dcgan','vae','conditional','diffusion']) {
    const cost = EVIDENCE.cost[key]
    assert.ok([cost.cpu,cost.wall,cost.params,cost.ms].every(x=>x>0))
    const samples = F.decode(key==='aligned' ? TRAINING.aligned[30].samples : COMPARE[key][30])
    let similarity=0, diversity=0
    for (let i=0; i<8; ++i) {
      similarity += nearest(frame(samples,i),images,10000).rms
      for (let j=0;j<i;++j) diversity+=M.mad(frame(samples,i),frame(samples,j))
    }
    assert.ok(Math.abs(similarity/8-cost.rms)<.00051)
    assert.ok(Math.abs(diversity/28-cost.variety)<.00051)
  }
})

test('stroke measurements respond to known widths and slants', () => {
  const draw = (width,slope) => {
    const data = new Uint8Array(784)
    for (let y=5; y<=22; ++y) for (let x=0; x<width; ++x) data[y*28 + 13+(14-y)*slope+x]=255
    return M.shape(data)
  }
  assert.ok(draw(4,0).width>draw(1,0).width)
  assert.equal(draw(4,0).slant,0)
  assert.equal(draw(1,1).slant,45)
  assert.equal(draw(1,-1).slant,-45)
})
