// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// The stitches of a project as they are drawn.  New stitches need seconds, so until they arrive everything the user does is
// shown with the stitches which are already there: they are moved, turned, stretched, recolored, copied and hidden.

import {STRIDE} from './renderer.js';
import {chosenThread, colorDistance, plainColor, rgb} from './util.js';

const NOTHING = {blocks: [], items: {}, checks: [], stats: null};
const NO_BLOCK = 65535;

// What the size of an item is measured by
export function sizeOf(item, info) {
  return item.type === 'text' ? item.settings.height || 20 : item.width || info?.natural_width || info?.width || 100;
}

function matrixOf(item, scale) {
  const angle = (item.rotation || 0) * Math.PI / 180;
  const [cos, sin] = [Math.cos(angle) * scale, Math.sin(angle) * scale];
  const flip = item.mirrored ? -1 : 1;
  return [cos * flip, sin * flip, -sin, cos, item.x, item.y];
}

function invert([a, b, c, d, x, y]) {
  const area = a * d - b * c || 1e-9;
  return [d / area, -b / area, -c / area, a / area, (c * y - d * x) / area, (b * x - a * y) / area];
}

function multiply(m, n) {
  return [m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1], m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3],
    m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5]];
}

export const apply = (m, x, y) => [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];

// The thread for every original color of an item: null if it isn't stitched
export function itemThreads(item, info, used) {
  const threads = new Map();
  for (const source of info?.colors || []) {
    const chosen = chosenThread(item, source);
    // the engine knows it, but only for what is stitched
    const own = info.threads?.[source] || plainColor(source);
    if (chosen === null) threads.set(source, null);
    else if (chosen) threads.set(source, chosen.toLowerCase());
    else if (used.has(own) || !used.size) threads.set(source, own);
    else {
      // it shares the thread of a similar color
      threads.set(source, [...used].reduce((best, color) => (colorDistance(color, own) < colorDistance(best, own) ? color : best)));
    }
  }
  return threads;
}

export class Scene {
  constructor() {
    this.preview = NOTHING;
    this.project = {items: []};
    // the last stitches of every item, also of deleted ones: undo shows them at once
    this.known = new Map();
    this.hints = new Map();
    this.version = 0;
    this.count = 0;
    this.blockStarts = [0];
    this.buffer = new ArrayBuffer(0);
    this.signature = '';
    this.indexes = new Map();
  }

  load(preview, project) {
    this.preview = preview;
    this.project = project;
    const items = new Map(project.items.map((item) => [item.id, {item, info: preview.items[item.id], runs: [], used: new Set()}]));
    for (const block of preview.blocks) {
      for (const run of block.runs) {
        const entry = items.get(run.item);
        if (entry) {
          entry.runs.push({color: block.color, points: run.points});
          entry.used.add(block.color);
        }
      }
    }
    for (const [id, entry] of items) {
      const old = this.known.get(id);
      if (entry.runs.length) {
        entry.bounds = this.measure(entry);
        entry.threads = itemThreads(entry.item, entry.info, entry.used);
        this.known.set(id, entry);
      } else if (entry.info && !entry.item.hidden && old) {
        // nothing is left of it, for example an empty text or all colors are hidden
        const allHidden = entry.info.colors.length && entry.info.colors.every((source) => chosenThread(entry.item, source) === null);
        if (!allHidden) this.known.delete(id);
      }
    }
    this.signature = '';
  }

  measure({item, info, runs}) {
    const back = invert(matrixOf(item, 1));
    let [left, top, right, bottom] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const {points} of runs) {
      for (let index = 0; index < points.length; index += 2) {
        const [x, y] = apply(back, points[index], points[index + 1]);
        if (x < left) left = x;
        if (x > right) right = x;
        if (y < top) top = y;
        if (y > bottom) bottom = y;
      }
    }
    return {left, top, right, bottom, size: sizeOf(item, info)};
  }

  // Use the stitches of one item for its copy
  alias(id, source) {
    const known = this.known.get(source);
    if (known) this.known.set(id, known);
    else if (this.hints.has(source)) this.hints.set(id, this.hints.get(source));
  }

  // The colors which changed since the stitches were made: old thread → new thread or null
  recolored(item) {
    const known = this.known.get(item.id);
    const changes = new Map();
    if (!known?.threads) return changes;
    const wanted = new Map();
    for (const [source, thread] of known.threads) {
      if (thread === null) continue;
      const before = chosenThread(known.item, source);
      const now = chosenThread(item, source);
      const next = now === before ? thread : now === null ? null : now || plainColor(source);
      if (!wanted.has(thread)) wanted.set(thread, new Set());
      wanted.get(thread).add(next);
    }
    for (const [thread, next] of wanted) {
      const [only] = next;
      if (next.size === 1 && only !== thread) changes.set(thread, only);
    }
    return changes;
  }

  // Bring the drawing up to date with the project
  sync(project) {
    const shown = new Set(this.preview.blocks.flatMap((block) => block.runs.map((run) => run.item)));
    const extras = project.items.filter((item) => !shown.has(item.id) && this.known.has(item.id));
    const changes = new Map(project.items.map((item) => [item.id, this.recolored(item)]));
    const signature = JSON.stringify([extras.map((item) => item.id), [...changes].map(([id, colors]) => [id, ...colors]).filter((entry) => entry.length > 1)]);
    this.changes = changes;
    if (signature !== this.signature) {
      this.signature = signature;
      this.build(extras, changes);
    }
  }

  build(extras, changes) {
    const {blocks} = this.preview;
    let count = 0;
    for (const block of blocks) for (const run of block.runs) count += run.points.length / 2 - 1;
    for (const item of extras) for (const run of this.known.get(item.id).runs) count += run.points.length / 2 - 1;
    this.buffer = new ArrayBuffer(count * STRIDE);
    const [floats, bytes, words] = [new Float32Array(this.buffer), new Uint8Array(this.buffer), new Uint16Array(this.buffer)];
    this.indexes = new Map();
    this.blockStarts = [];
    let at = 0;

    const add = (points, color, item, block) => {
      const colors = changes.get(item);
      const wanted = colors?.has(color) ? colors.get(color) : color;
      const [r, g, b] = rgb(wanted || color);
      if (item && !this.indexes.has(item)) this.indexes.set(item, this.indexes.size + 1);
      const index = item ? this.indexes.get(item) : 0;
      for (let point = 0; point + 3 < points.length; point += 2, at++) {
        const float = at * 6;
        floats[float] = points[point];
        floats[float + 1] = points[point + 1];
        floats[float + 2] = points[point + 2];
        floats[float + 3] = points[point + 3];
        const byte = at * STRIDE + 16;
        bytes[byte] = r;
        bytes[byte + 1] = g;
        bytes[byte + 2] = b;
        bytes[byte + 3] = wanted === null ? 0 : 255;
        words[at * 12 + 10] = index;
        words[at * 12 + 11] = block;
      }
    };
    blocks.forEach((block, index) => {
      this.blockStarts.push(at);
      for (const run of block.runs) add(run.points, block.color, run.item, index);
    });
    this.blockStarts.push(at);
    this.plannedCount = at;
    for (const item of extras) for (const run of this.known.get(item.id).runs) add(run.points, run.color, item.id, NO_BLOCK);
    this.count = at;
    this.version++;
  }

  matrix(item) {
    const known = this.known.get(item.id);
    if (!known) return [1, 0, 0, 1, 0, 0];
    const scale = sizeOf(item, known.info) / known.bounds.size;
    return multiply(matrixOf(item, scale), invert(matrixOf(known.item, 1)));
  }

  matrices(project, visible = true) {
    const result = new Float32Array((this.indexes.size + 1) * 8);
    result.set([1, 0, 0, 1, 0, 0, visible ? 1 : 0, 0]);
    for (const item of project.items) {
      const index = this.indexes.get(item.id);
      if (index !== undefined) result.set([...this.matrix(item), item.hidden ? 0 : 1, 0], index * 8);
    }
    return result;
  }

  // The rectangle around the stitches of an item.  left, top, right, bottom are relative to its center, before rotation.
  box(item) {
    const known = this.known.get(item.id);
    let bounds;
    if (known) {
      const factor = sizeOf(item, known.info) / known.bounds.size;
      bounds = Object.fromEntries(['left', 'top', 'right', 'bottom'].map((side) => [side, known.bounds[side] * factor]));
    } else {
      const hint = this.preview.items[item.id] || this.hints.get(item.id);
      const width = item.type === 'text' ? hint?.width || 40 : item.width || hint?.width || 60;
      const height = hint?.width ? width * hint.height / hint.width : item.type === 'text' ? item.settings.height || 20 : width;
      bounds = {left: -width / 2, right: width / 2, top: -height / 2, bottom: height / 2};
    }
    if (item.mirrored) bounds = {...bounds, left: -bounds.right, right: -bounds.left};
    const angle = (item.rotation || 0) * Math.PI / 180;
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    const world = (x, y) => [item.x + cos * x - sin * y, item.y + sin * x + cos * y];
    const corners = [world(bounds.left, bounds.top), world(bounds.right, bounds.top), world(bounds.right, bounds.bottom), world(bounds.left, bounds.bottom)];
    return {...bounds, item, angle, corners, width: bounds.right - bounds.left, height: bounds.bottom - bounds.top,
      center: world((bounds.left + bounds.right) / 2, (bounds.top + bounds.bottom) / 2), known: Boolean(known), part: known?.info.part};
  }

  // The width and height which somebody sees, also of something which lies on its side
  size(items) {
    if (items.length !== 1) return this.around(items);
    const {width, height} = this.box(items[0]);
    return items[0].rotation % 180 === 90 ? {width: height, height: width} : {width, height};
  }

  // The upright rectangle around the stitches of an item.  The corners of its box stick out of it when it is turned.
  extent(item) {
    const known = this.known.get(item.id);
    if (!known || (item.rotation || 0) % 90 === 0) {
      const [xs, ys] = [0, 1].map((axis) => this.box(item).corners.map((corner) => corner[axis]));
      return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    }
    const {x, y, rotation, mirrored} = item;
    const key = [rotation, mirrored, sizeOf(item, known.info)].join();
    known.extents ??= new Map();
    if (!known.extents.has(key)) {
      const matrix = this.matrix({...item, x: 0, y: 0});
      let [left, top, right, bottom] = [Infinity, Infinity, -Infinity, -Infinity];
      for (const {points} of known.runs) {
        for (let index = 0; index < points.length; index += 2) {
          const [px, py] = apply(matrix, points[index], points[index + 1]);
          [left, top, right, bottom] = [Math.min(left, px), Math.min(top, py), Math.max(right, px), Math.max(bottom, py)];
        }
      }
      // copies share the stitches, but not the angle, and there are many angles while something is turned
      if (known.extents.size > 20) known.extents.clear();
      known.extents.set(key, [left, top, right, bottom]);
    }
    const [left, top, right, bottom] = known.extents.get(key);
    return [left + x, top + y, right + x, bottom + y];
  }

  // The upright rectangle around several items
  around(items) {
    if (!items.length) return null;
    const extents = items.map((item) => this.extent(item));
    const [left, top] = [0, 1].map((side) => Math.min(...extents.map((extent) => extent[side])));
    const [right, bottom] = [2, 3].map((side) => Math.max(...extents.map((extent) => extent[side])));
    return {left, top, right, bottom, width: right - left, height: bottom - top, center: [(left + right) / 2, (top + bottom) / 2]};
  }

  // The item below the pointer: stitches first, then the empty space between them
  find(project, x, y, tolerance) {
    let fallback = null;
    for (const item of [...project.items].reverse()) {
      if (item.hidden) continue;
      const box = this.box(item);
      const [cos, sin] = [Math.cos(box.angle), Math.sin(box.angle)];
      const [dx, dy] = [x - item.x, y - item.y];
      const [u, v] = [cos * dx + sin * dy, -sin * dx + cos * dy];
      if (u < box.left - tolerance || u > box.right + tolerance || v < box.top - tolerance || v > box.bottom + tolerance) continue;
      if (!box.known || this.touches(item, x, y, Math.max(tolerance, 0.6))) return item;
      fallback = fallback || item;
    }
    return fallback;
  }

  touches(item, x, y, tolerance) {
    const matrix = this.matrix(item);
    const [px, py] = apply(invert(matrix), x, y);
    const reach = tolerance / (Math.hypot(matrix[0], matrix[1]) || 1);
    for (const {points} of this.known.get(item.id).runs) {
      for (let index = 0; index + 3 < points.length; index += 2) {
        const [x0, y0, x1, y1] = [points[index], points[index + 1], points[index + 2], points[index + 3]];
        if ((px < x0 - reach && px < x1 - reach) || (px > x0 + reach && px > x1 + reach) ||
            (py < y0 - reach && py < y1 - reach) || (py > y0 + reach && py > y1 + reach)) continue;
        const [dx, dy] = [x1 - x0, y1 - y0];
        const t = Math.max(0, Math.min(1, ((px - x0) * dx + (py - y0) * dy) / (dx * dx + dy * dy || 1)));
        if (Math.hypot(px - x0 - t * dx, py - y0 - t * dy) <= reach) return true;
      }
    }
    return false;
  }

  // A small picture of one item for the list
  paint(canvas, id) {
    const known = this.known.get(id);
    const context = canvas.getContext('2d');
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, canvas.width, canvas.height);
    if (!known) return false;
    const {item, runs} = known;
    const turned = {...item, id};
    let [left, top, right, bottom] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const [x, y] of this.box(turned).corners) [left, top, right, bottom] = [Math.min(left, x), Math.min(top, y), Math.max(right, x), Math.max(bottom, y)];
    const scale = 0.86 * Math.min(canvas.width / Math.max(right - left, 1), canvas.height / Math.max(bottom - top, 1));
    context.setTransform(scale, 0, 0, scale, canvas.width / 2 - (left + right) / 2 * scale, canvas.height / 2 - (top + bottom) / 2 * scale);
    context.lineWidth = Math.max(0.42, 0.9 / scale);
    context.lineCap = 'round';
    for (const {color, points} of runs) {
      const path = new Path2D();
      path.moveTo(points[0], points[1]);
      for (let index = 2; index < points.length; index += 2) path.lineTo(points[index], points[index + 1]);
      context.strokeStyle = color;
      context.stroke(path);
    }
    return true;
  }
}
