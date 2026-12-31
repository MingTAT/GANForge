"""Emit a single browser script with the original 2023 discriminator, without unpickling.

Run with Python 3.9+ and no package dependencies:
    python tools/export_critic.py discriminator.pth docs/critic.js
"""
import argparse
import base64
import hashlib
import io
from pathlib import Path
import zipfile

# This exporter only accepts the specific reviewed original checkpoint. Its six
# tensors are contiguous row-major FloatStorage objects, all at offset zero.
EXPECTED = 'c42609bb805bcd43f4227ba4f2ddbad2eb51aa86f6a48d90cf1229155698b4bc'
LENGTHS = [784*512, 512, 512*256, 256, 256, 1]

def payload(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EXPECTED:
        raise ValueError('Expected the unmodified GANForge 2023 discriminator.pth')
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        parts = []
        for i, length in enumerate(LENGTHS):
            block = z.read('discriminator/data/' + str(i))
            if len(block) != 4 * length:
                raise ValueError('Unexpected tensor size')
            parts.append(block)
    return base64.b64encode(b''.join(parts)).decode('ascii')

JS = r"""// 2023 discriminator. Generated from discriminator.pth by export_critic.py.
const Critic = (() => {
  'use strict'
  // Nothing is decoded until a visitor actually queries the model.
  let model
  function weights() {
    if (model) return model
    const binary = atob('_PAYLOAD_')
    const count = 401408 + 512 + 131072 + 256 + 256 + 1
    if (binary.length !== count * 4) throw new Error('Damaged discriminator weights')
    const raw = new Uint8Array(binary.length)
    for (let i = 0; i < binary.length; ++i) raw[i] = binary.charCodeAt(i)
    const floats = new Float32Array(raw.buffer)
    if (new Uint8Array(new Uint32Array([1]).buffer)[0] !== 1) {
      const bytes = new DataView(raw.buffer)
      for (let i = 0; i < count; ++i) floats[i] = bytes.getFloat32(i*4, true)
    }
    let offset = 0
    function take(size) {
      const result = floats.subarray(offset, offset + size)
      offset += size
      return result
    }
    model = [take(784*512), take(512), take(512*256), take(256), take(256), take(1)]
    return model
  }

  function input(pixels) {
    if (!(pixels instanceof Uint8Array || pixels instanceof Uint8ClampedArray) ||
        pixels.length !== 784) throw new TypeError('Use a 28 × 28 grayscale byte array')
    const x = new Float32Array(784)
    // Match gan.py's ToTensor on real MNIST, before any display transform.
    for (let i = 0; i < 784; ++i) x[i] = pixels[i] / 255
    return x
  }

  function hidden(x, w, b) {
    const y = new Float32Array(b.length)
    for (let i = 0, k = 0; i < y.length; ++i) {
      let z = b[i]
      for (let j = 0; j < x.length; ++j) z += x[j] * w[k++]
      y[i] = z < 0 ? 0.2 * z : z
    }
    return y
  }
  function forward(x) {
    const [w1,b1,w2,b2,w3,b3] = weights()
    const h1 = hidden(x, w1, b1)
    const h2 = hidden(h1, w2, b2)
    let z = b3[0]
    for (let j = 0; j < h2.length; ++j) z += h2[j] * w3[j]
    return z
  }
  function logit(pixels) { return forward(input(pixels)) }
  function score(pixels) { return 1 / (1 + Math.exp(-logit(pixels))) }

  // Each of the 7 x 7 cells measures the effect of erasing a single 4 x 4
  // block. Positive means the visible block made the real-image score higher.
  // Using logits preserves information when sigmoid scores are near 0 or 1.
  function occlusion(pixels) {
    const x = input(pixels), baseline = forward(x)
    const result = new Float32Array(49)
    for (let cell = 0; cell < 49; ++cell) {
      const start = Math.floor(cell / 7) * 4 * 28 + (cell % 7) * 4
      const masked = x.slice()
      let ink = false
      for (let row = 0; row < 4; ++row) {
        for (let col = 0; col < 4; ++col) {
          const index = start + row * 28 + col
          if (masked[index] !== 0) ink = true
          masked[index] = 0
        }
      }
      if (ink) result[cell] = baseline - forward(masked)
    }
    return result
  }
  return Object.freeze({score, logit, occlusion})
})()
if (typeof module !== 'undefined' && module.exports) module.exports = Critic
"""

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    text = JS.replace('_PAYLOAD_', payload(args.weights))
    args.output.write_bytes(text.encode('utf-8'))
