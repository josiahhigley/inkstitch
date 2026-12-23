// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// What the fabrics look like.  One tile of brightness for each kind of fabric (0.5 is the color of the fabric itself), which
// is used below the stitches and on the cards.  All patterns repeat without a seam.

import {rgb} from './util.js';

export const TILE_SIZE = 512;
export const TILE_MM = 16;
const TAU = Math.PI * 2;

// Random numbers which are the same every time
function noiseTable(seed, size) {
  const table = new Float32Array(size * size);
  let state = seed * 7919 + 17;
  for (let index = 0; index < table.length; index++) {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    table[index] = state / 0x7fffffff;
  }
  return table;
}

function smoothNoise(seed, cells) {
  const table = noiseTable(seed, cells);
  const smooth = (t) => t * t * (3 - 2 * t);
  return (u, v) => {
    const x = (((u * cells) % cells) + cells) % cells;
    const y = (((v * cells) % cells) + cells) % cells;
    const left = Math.floor(x);
    const top = Math.floor(y);
    const [fx, fy] = [smooth(x - left), smooth(y - top)];
    const right = (left + 1) % cells;
    const bottom = (top + 1) % cells;
    return (table[top * cells + left] * (1 - fx) + table[top * cells + right] * fx) * (1 - fy) +
      (table[bottom * cells + left] * (1 - fx) + table[bottom * cells + right] * fx) * fy;
  };
}

function plainWeave(threads, irregular, contrast) {
  const slub = smoothNoise(3, 32);
  const cloud = smoothNoise(5, 6);
  return (u, v) => {
    const x = u * threads;
    const y = v * threads;
    const over = (Math.floor(x) + Math.floor(y)) % 2 === 0;
    const [fx, fy] = [x % 1 - 0.5, y % 1 - 0.5];
    // the thread on top is bright in the middle and disappears below its neighbors
    const across = over ? fy : fx;
    const along = over ? fx : fy;
    const height = Math.cos(across * Math.PI) * (0.6 + 0.4 * Math.cos(along * Math.PI));
    const uneven = over ? slub(u, Math.floor(y) / threads) : slub(Math.floor(x) / threads, v);
    return 0.5 + (height - 0.62) * contrast + (uneven - 0.5) * irregular + (cloud(u, v) - 0.5) * 0.05;
  };
}

function knit(columns, rows, contrast, fuzz) {
  const cloud = smoothNoise(8, 8);
  const fibers = smoothNoise(9, 128);
  return (u, v) => {
    const x = u * columns;
    const side = Math.abs((x % 1) - 0.5) * 2;
    // every stitch looks like a V
    const y = (v * rows + side * 0.75) % 1;
    const loop = Math.sin(y * Math.PI) * 0.7 + 0.3;
    const rib = Math.sin(side * Math.PI) * 0.75 + 0.25;
    return 0.5 + (loop * rib - 0.52) * contrast + (cloud(u, v) - 0.5) * 0.06 + (fibers(u, v) - 0.5) * fuzz;
  };
}

function ribs(columns, contrast, fuzz) {
  const fibers = smoothNoise(12, 128);
  return (u, v) => {
    const x = (u * columns) % 1;
    const rib = Math.sin(x * Math.PI);
    const loops = Math.sin(v * columns * 2.0 * TAU + Math.abs(x - 0.5) * 6) * 0.12;
    return 0.5 + (rib + loops - 0.6) * contrast + (fibers(u, v) - 0.5) * fuzz;
  };
}

function loops() {
  // terry: thousands of small loops which point in all directions
  const size = 256;
  const map = new Float32Array(size * size).fill(0.2);
  const random = noiseTable(21, 64);
  let index = 0;
  for (let count = 0; count < 1300; count++) {
    const [cx, cy, turn, tone] = [random[index++] * size, random[index++] * size, random[index++] * TAU, random[index++]];
    if (index > 4000) index = count % 7;
    for (let y = -7; y <= 7; y++) {
      for (let x = -7; x <= 7; x++) {
        const along = x * Math.cos(turn) + y * Math.sin(turn);
        const across = -x * Math.sin(turn) + y * Math.cos(turn);
        const distance = Math.abs(Math.hypot(along / 1.6, across) - 2.6);
        if (distance < 1.5) {
          const at = ((Math.floor(cy + y) + size) % size) * size + (Math.floor(cx + x) + size) % size;
          map[at] = 0.42 + tone * 0.18 + (1 - distance / 1.5) * 0.12 - y * 0.012;
        }
      }
    }
  }
  return (u, v) => map[Math.floor(v * size) % size * size + Math.floor(u * size) % size];
}

function twill() {
  const threads = 33;
  const slub = smoothNoise(31, 64);
  const wash = smoothNoise(33, 5);
  return (u, v) => {
    const x = u * threads;
    const y = v * threads;
    const step = (Math.floor(x) + Math.floor(y)) % 3;
    const ridge = Math.cos(((x + y) / 3 % 1 - 0.5) * TAU) * 0.5 + 0.5;
    const thread = Math.cos((x % 1 - 0.5) * Math.PI);
    // the white threads of denim are visible between the blue ones
    const white = step === 0 ? 0.2 * Math.cos((y % 1 - 0.5) * Math.PI) : 0;
    return 0.4 + ridge * 0.1 + thread * 0.08 + white + (slub(Math.floor(x) / threads, v) - 0.5) * 0.12 + (wash(u, v) - 0.5) * 0.08;
  };
}

function plush() {
  const pile = smoothNoise(41, 96);
  const fine = smoothNoise(42, 200);
  return (u, v) => {
    // raised dots
    const row = Math.floor(v * 4);
    const x = ((u * 4 + (row % 2) * 0.5) % 1) - 0.5;
    const y = ((v * 4) % 1) - 0.5;
    const distance = Math.hypot(x, y) / 0.33;
    const dot = distance < 1 ? Math.sqrt(1 - distance * distance) : 0;
    const light = distance < 1 ? (-x - y) * 0.26 : 0;
    return 0.45 + dot * 0.05 + light + (pile(u, v) - 0.5) * 0.14 + (fine(u, v) - 0.5) * 0.1;
  };
}

function felt() {
  const layers = [smoothNoise(51, 40), smoothNoise(52, 90), smoothNoise(53, 180)];
  return (u, v) => 0.5 + (layers[0](u, v) - 0.5) * 0.13 + (layers[1](u * 2, v) - 0.5) * 0.13 + (layers[2](u, v * 2) - 0.5) * 0.12;
}

function mesh() {
  return (u, v) => {
    const y = v * 14;
    const x = u * 12 + (Math.floor(y) % 2) * 0.5;
    const distance = Math.hypot((x % 1) - 0.5, (y % 1) - 0.5);
    const hole = distance < 0.2 ? 0.17 * (1 - distance / 0.2) + 0.05 : 0;
    return 0.53 - hole + Math.sin(u * 96 * TAU) * 0.02;
  };
}

function sheen() {
  const folds = smoothNoise(61, 3);
  const fine = smoothNoise(62, 256);
  return (u, v) => 0.5 + (folds(u, v) - 0.5) * 0.14 + Math.sin(v * 128 * TAU) * 0.012 + (fine(u, v) - 0.5) * 0.05;
}

// Film has no threads, only a little dullness
function smooth() {
  const fine = smoothNoise(71, 192);
  return (u, v) => 0.5 + (fine(u, v) - 0.5) * 0.035;
}

const PATTERNS = {
  cotton: () => plainWeave(40, 0.1, 0.2),
  tshirt: () => knit(20, 24, 0.24, 0.03),
  sweatshirt: () => knit(14, 18, 0.2, 0.12),
  towel: loops,
  denim: twill,
  baby: () => ribs(24, 0.16, 0.04),
  performance: mesh,
  minky: plush,
  felt,
  linen: () => plainWeave(26, 0.3, 0.26),
  cap: () => ribs(9, 0.24, 0.14),
  silk: sheen,
  film: smooth,
};

const tiles = new Map();

export function fabricTile(id) {
  if (!tiles.has(id)) {
    const pattern = (PATTERNS[id] || PATTERNS.cotton)();
    const pixels = new Uint8ClampedArray(TILE_SIZE * TILE_SIZE);
    for (let y = 0; y < TILE_SIZE; y++) {
      for (let x = 0; x < TILE_SIZE; x++) pixels[y * TILE_SIZE + x] = pattern(x / TILE_SIZE, y / TILE_SIZE) * 255;
    }
    tiles.set(id, pixels);
  }
  return tiles.get(id);
}

// Dark fabrics need more light in the pattern to look like fabric
export const patternStrength = (color) => {
  const [r, g, b] = rgb(color);
  return 0.55 + 0.5 * (1 - (r * 0.3 + g * 0.59 + b * 0.11) / 255);
};

export function paintFabric(canvas, id, color, tileSize = 180) {
  const tile = fabricTile(id);
  const context = canvas.getContext('2d');
  const image = context.createImageData(canvas.width, canvas.height);
  const [r, g, b] = rgb(color);
  const strength = patternStrength(color);
  const step = TILE_SIZE / tileSize;
  for (let y = 0; y < canvas.height; y++) {
    for (let x = 0; x < canvas.width; x++) {
      // the average of a few points, so that small cards don't look noisy
      let sum = 0;
      for (let part = 0; part < 4; part++) {
        const tx = Math.floor((x + (part & 1) * 0.5) * step) % TILE_SIZE;
        const ty = Math.floor((y + (part >> 1) * 0.5) * step) % TILE_SIZE;
        sum += tile[ty * TILE_SIZE + tx];
      }
      const light = (sum / 1020 - 0.5) * 2 * strength;
      const at = (y * canvas.width + x) * 4;
      image.data[at] = r + (light > 0 ? 255 - r + 40 : r) * light;
      image.data[at + 1] = g + (light > 0 ? 255 - g + 40 : g) * light;
      image.data[at + 2] = b + (light > 0 ? 255 - b + 40 : b) * light;
      image.data[at + 3] = 255;
    }
  }
  context.putImageData(image, 0, 0);
}

const swatches = new Map();

// A small picture of the fabric for CSS backgrounds
export function fabricImage(id, color, size = 96) {
  const key = `${id} ${color} ${size}`;
  if (!swatches.has(key)) {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = size;
    paintFabric(canvas, id, color, size);
    swatches.set(key, `url(${canvas.toDataURL('image/png')})`);
    if (swatches.size > 200) swatches.delete(swatches.keys().next().value);
  }
  return swatches.get(key);
}
