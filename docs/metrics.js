// Measurements on a single 28 × 28 image. The model outputs are never mutated.
const Metrics = (() => {
  'use strict';
  const side = 28;

  // Apply the old model's display transform to its generated samples only.
  // Test images and the retrained generator already have a black background.
  function ink(bytes, old = false) {
    return old ? Uint8Array.from(bytes, v => Math.max(0, 2 * v - 255))
               : Uint8Array.from(bytes);
  }

  function mask(ink, threshold = 128) {
    if (!Number.isFinite(threshold) || threshold < 0 || threshold > 255) {
      throw new RangeError('Expected a threshold from 0 to 255');
    }
    return Uint8Array.from(ink, v => v >= threshold ? 255 : 0);
  }

  function holes(ink, threshold = 128) {
    if (ink.length !== side * side) throw new RangeError('Expected a 28 × 28 image');
    // The temporary mask doubles as the visited map. A dark pixel is marked
    // when enqueued, so no pixel can enter two connected components.
    const visited = mask(ink, threshold);
    const enclosed = [];
    for (let start = 0; start < visited.length; start++) {
      if (visited[start]) continue;
      const pixels = [];
      const add = i => {
        if (visited[i]) return;
        visited[i] = 1;
        pixels.push(i);
      };
      add(start);
      let edge = false, sumX = 0, sumY = 0;
      for (let k = 0; k < pixels.length; k++) {
        const i = pixels[k], x = i % side, y = Math.floor(i / side);
        sumX += x;
        sumY += y;
        if (!x || !y || x === side - 1 || y === side - 1) edge = true;
        if (x > 0) add(i - 1);
        if (x < side - 1) add(i + 1);
        if (y > 0) add(i - side);
        if (y < side - 1) add(i + side);
      }
      const size = pixels.length;
      // Centroids use zero-based pixel coordinates. Add 0.5 to draw a point
      // in pixel-center coordinates on a canvas with edges at 0 and 28.
      if (!edge && size >= 8) {
        enclosed.push({ x: sumX / size, y: sumY / size, size, pixels });
      }
    }
    return enclosed.sort((a, b) => a.y - b.y || a.x - b.x);
  }

  function mad(a, b) {
    if (!a.length || a.length !== b.length) throw new RangeError('Expected equal nonempty images');
    let total = 0;
    for (let i = 0; i < a.length; i++) total += Math.abs(a[i] - b[i]);
    return total / a.length;
  }

  // Width is the area/perimeter estimate 2A/P. Slant fits x against y as
  // an ink-weighted regression; positive angles lean right at the top.
  function shape(image) {
    if (image.length !== 784) throw new RangeError('Expected 784 pixels');
    const bits = mask(image);
    let n=0, perimeter=0, sumX=0, sumY=0, xy=0, yy=0;
    for (let i=0;i<784;i++) if(bits[i]){
      const x=i%28,y=Math.floor(i/28);
      n++; sumX+=x; sumY+=y; xy+=x*y; yy+=y*y;
      if(!x||!bits[i-1])perimeter++;
      if(x===27||!bits[i+1])perimeter++;
      if(!bits[i-28])perimeter++;
      if(!bits[i+28])perimeter++;
    }
    const denom=n*yy-sumY*sumY;
    return {width:perimeter?2*n/perimeter:0,
            slant:denom?Math.atan((sumX*sumY-n*xy)/denom)*180/Math.PI:null,
            area:n};
  }
  function rms(a,b){
    if(!a.length||a.length!==b.length)throw new RangeError('Expected equal nonempty images');
    let s=0;
    for(let i=0;i<a.length;i++)s+=(a[i]-b[i])**2;
    return Math.sqrt(s/a.length);
  }
  return Object.freeze({ ink, mask, holes, mad, shape, rms });
})();
if (typeof module !== 'undefined' && module.exports) module.exports = Metrics;
