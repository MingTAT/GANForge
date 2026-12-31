'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const local = file => path.join(__dirname, file);
const docs = '../docs/';
const source = local(docs+'metrics.js');
const Metrics = require(source);
const Forge = require(local(docs + 'engine.js'));
const fixtures = vm.createContext({window: {}});
for (const name of ['archive', 'new', 'timeline']) {
  vm.runInContext(fs.readFileSync(local(docs + name + '.js'), 'utf8'), fixtures);
}
const { ORIGINAL, ALIGNED, TRAINING } = fixtures.window;

test('the classic script exposes Metrics and leaves raw intensities untouched', () => {
  const ctx = vm.createContext({});
  vm.runInContext(fs.readFileSync(source, 'utf8'), ctx);
  assert.equal(vm.runInContext('typeof Metrics.holes', ctx), 'function');
  const input = Uint8Array.of(0, 127, 128, 191, 192, 255);
  assert.deepEqual([...Metrics.ink(input, true)], [0, 0, 1, 127, 129, 255]);
  assert.deepEqual([...Metrics.mask(input)], [0, 0, 255, 255, 255, 255]);
  const copy = Metrics.ink(input, false);
  copy.fill(0);
  assert.deepEqual([...input], [0, 127, 128, 191, 192, 255]);
  assert.throws(() => Metrics.holes(input), RangeError);
  assert.throws(() => Metrics.mask(input, NaN), RangeError);
  assert.throws(() => Metrics.mad([], []), RangeError);
  assert.throws(() => Metrics.mad([1], [1, 2]), RangeError);
});

test('only 4-connected interior regions of at least eight pixels count', () => {
  const a = new Uint8Array(784).fill(255);
  const dark = (x, y, n) => a.fill(0, y * 28 + x, y * 28 + x + n);
  dark(0, 0, 8); // Touches the edge and only diagonally touches row one.
  dark(8, 1, 8);
  dark(6, 8, 7); // Too small.
  dark(10, 20, 4);
  dark(10, 21, 4);
  const holes = Metrics.holes(a);
  assert.deepEqual(holes.map(({x, y, size}) => [x, y, size]), [[11.5, 1, 8], [11.5, 20.5, 8]]);
  assert.deepEqual(holes[0].pixels, [36, 37, 38, 39, 40, 41, 42, 43]);
  dark(8, 0, 1);
  assert.equal(Metrics.holes(a).length, 1);
});

test('101 measured 3→8 frames close at 58% and 69% for threshold 128', () => {
  const generator = Forge.generator(ORIGINAL);
  for (let t = 0; t <= 100; t++) {
    const gray = Metrics.ink(generator.blend(3, 8, t / 100), true);
    const found = Metrics.holes(gray);
    assert.equal(found.length, Number(t >= 58) + Number(t >= 69), 'frame ' + t);
    // Closure is a property of the thresholded image, not a digit prediction.
    assert.equal(Metrics.holes(gray, 96).length, Number(t >= 48) + Number(t >= 66));
    if (t === 69) assert.deepEqual(found.map(h => h.size), [25, 20]);
    if (t === 100) assert.deepEqual(found.map(h => h.size), [9, 14]);
  }
});

test('both challenge banks show only black and white and retain the original classifier scores', () => {
  for (const record of [ORIGINAL, ALIGNED]) {
    const { bank } = record;
    let correct = 0;
    for (const real of [true, false]) {
      const scores = real ? bank.scoreReal : bank.scoreFake;
      const data = Forge.decode(real ? bank.real : bank.fake);
      assert.equal(data.length, 128 * 784);
      for (let i = 0; i < 128; i++) {
        const bytes = data.subarray(i * 784, (i + 1) * 784);
        const mask = Metrics.mask(Metrics.ink(bytes, record === ORIGINAL && !real));
        assert.deepEqual(new Set(mask), new Set([0, 255]));
        if ((scores[i] >= 0.5) === real) correct++;
      }
    }
    assert.equal(correct, 247);
  }
  assert.equal(ORIGINAL.bank.scoreReal[39], 0.0000117);
  assert.equal(ORIGINAL.bank.scoreFake[66], 0.9226695);
});

test('aligned inputs 03 and 04 converge from a 10.61 to 2.37 mean absolute pixel gap', () => {
  const gap = t => {
    const frame = TRAINING.aligned[t];
    return Metrics.mad(Forge.fixed(frame, 2), Forge.fixed(frame, 3)).toFixed(2);
  };
  assert.deepEqual([0, 1, 5, 10, 30].map(gap), ['10.61', '10.37', '9.27', '5.98', '2.37']);
});
