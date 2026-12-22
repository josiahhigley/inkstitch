// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Draws the fabric, the hoop and up to a few hundred thousand stitches.  Every stitch is one instance of a rectangle and the
// fragment shader makes a round, shiny thread out of it.  Moving an item only changes its matrix.

import {fabricTile, patternStrength, TILE_MM, TILE_SIZE} from './fabric.js';
import {clamp, rgb} from './util.js';

export const THREAD_WIDTH = 0.4;
// bytes for each stitch: x0 y0 x1 y1 (float), r g b visible (byte), item, block (uint16)
export const STRIDE = 24;
export const HOOP_GAP = 7;
export const HOOP_RING = 7.5;
export const HOOP_EDGE = HOOP_GAP + HOOP_RING;

const STITCH_VERTEX = `#version 300 es
precision highp float;
precision highp int;
layout(location = 0) in vec4 line;
layout(location = 1) in vec4 color;
layout(location = 2) in uvec2 ids;
uniform highp sampler2D items;
uniform vec2 center;
uniform vec2 scale;
uniform float pixel;
uniform float radius;
uniform int lastStitch;
uniform float lastPart;
uniform int highlight;
out vec2 place;
flat out float reach;
flat out vec2 direction;
flat out vec4 thread;
flat out float seed;
void main() {
  vec4 matrix = texelFetch(items, ivec2(0, int(ids.x)), 0);
  vec4 offset = texelFetch(items, ivec2(1, int(ids.x)), 0);
  if (color.a < 0.5 || offset.z < 0.01) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  vec2 from = mat2(matrix.xy, matrix.zw) * line.xy + offset.xy;
  vec2 to = mat2(matrix.xy, matrix.zw) * line.zw + offset.xy;
  if (gl_InstanceID == lastStitch) to = mix(from, to, lastPart);
  vec2 way = to - from;
  reach = length(way);
  direction = reach > 0.0001 ? way / reach : vec2(1.0, 0.0);
  float edge = max(radius, pixel * 0.55) + max(pixel, 0.07);
  vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
  place = vec2(mix(-edge, reach + edge, corner.x), mix(-edge, edge, corner.y));
  vec2 point = from + direction * place.x + vec2(-direction.y, direction.x) * place.y;
  gl_Position = vec4((point - center) * scale, 0.0, 1.0);
  thread = vec4(color.rgb, offset.z * (highlight < 0 || int(ids.y) == highlight ? 1.0 : 0.16));
  seed = fract(float(gl_InstanceID) * 0.61803);
}`;

const STITCH_FRAGMENT = `#version 300 es
precision highp float;
in vec2 place;
flat in float reach;
flat in vec2 direction;
flat in vec4 thread;
flat in float seed;
uniform float pixel;
uniform float radius;
out vec4 result;
const vec3 LIGHT = normalize(vec3(-0.45, -0.75, 0.75));
const vec3 HALF_WAY = normalize(LIGHT + vec3(0.0, 0.0, 1.0));
void main() {
  float beyond = max(max(-place.x, place.x - reach), 0.0);
  float distance = length(vec2(beyond, place.y));
  float size = max(radius, pixel * 0.55);
  float cover = clamp((size - distance) / pixel + 0.5, 0.0, 1.0) * min(1.0, radius / size);
  // how much of the shape of the thread can be seen at this zoom
  float close = smoothstep(1.1, 3.2, radius / pixel);
  float across = clamp(place.y / size, -1.0, 1.0);
  float along = clamp(place.x / max(reach, 0.001), 0.0, 1.0);

  // The thread comes out of the fabric and goes back in, so it shines in the middle
  float bend = (0.5 - along) * 0.75;
  vec3 tangent = normalize(vec3(direction, bend));
  vec3 side = vec3(-direction.y, direction.x, 0.0);
  float up = sqrt(max(0.0, 1.0 - across * across));
  // Rows cover one side of the row before.  Which one depends on the way they are sewn, so both sides are nearly as bright:
  // the parts of an area would look like different colors.
  float diffuse = 0.2 + 0.56 * up + 0.16 * across * dot(side, LIGHT);
  float glance = dot(tangent, HALF_WAY);
  float shine = pow(max(0.0, 1.0 - glance * glance), 14.0);
  float ridge = pow(up, 3.0);

  // two plies which are twisted around each other
  float twist = fract(place.x / 0.62 + across * 0.34 + seed);
  float ply = smoothstep(0.0, 0.16, twist) * smoothstep(1.0, 0.84, twist);
  float fibers = sin((place.x * 16.0 + across * 5.0 + seed * 40.0)) * 0.5 + 0.5;
  float detail = smoothstep(4.0, 10.0, radius / pixel);

  float nearHole = 1.0 - 0.3 * exp(-min(place.x + radius, reach + radius - place.x) / 0.16) * close;
  float body = mix(0.80, 0.42 + 0.60 * diffuse, close);
  body *= mix(1.0, 0.86 + 0.14 * ply, detail) * mix(1.0, 0.96 + 0.08 * fibers, detail) * nearHole;
  float gloss = shine * mix(0.17, 0.42 * ridge * mix(1.0, 0.75 + 0.25 * ply, detail), close);
  vec3 color = thread.rgb * body + (thread.rgb * 0.75 + 0.25) * gloss * (0.55 + 0.45 * thread.rgb) + 0.028;

  // a little shadow on what lies below
  float shadow = 0.34 * close * (1.0 - smoothstep(size, size + 0.07, distance));
  float alpha = cover + shadow * (1.0 - cover);
  if (alpha * thread.a < 0.004) discard;
  result = vec4(color * cover, alpha) * thread.a;
}`;

const TABLE_VERTEX = `#version 300 es
void main() {
  gl_Position = vec4(vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0, 0.0, 1.0);
}`;

const TABLE_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D tile;
uniform vec2 center;
uniform vec2 viewport;
uniform float pixel;
uniform vec2 field;
uniform vec3 fabric;
uniform float strength;
uniform vec3 desk;
uniform vec3 plastic;
uniform float shade;
uniform float showHoop;
out vec4 result;
float box(vec2 point, vec2 size, float corner) {
  vec2 q = abs(point) - size + corner;
  return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - corner;
}
void main() {
  vec2 point = (gl_FragCoord.xy - viewport * 0.5) * vec2(pixel, -pixel) + center;
  float light = (texture(tile, point / ${TILE_MM.toFixed(1)}).r - 0.5) * 2.0 * strength;
  vec3 cloth = clamp(fabric + (light > 0.0 ? 1.157 - fabric : fabric) * light, 0.0, 1.0);
  if (showHoop < 0.5) {
    result = vec4(cloth, 1.0);
    return;
  }
  vec2 window = field * 0.5 + ${HOOP_GAP.toFixed(1)};
  float inner = box(point, window, 17.0);
  float outer = inner - ${HOOP_RING.toFixed(1)};
  // the tab which holds the hoop on the machine, and the screw
  float tab = box(point - vec2(-window.x - ${(HOOP_RING + 3).toFixed(1)}, 0.0), vec2(6.0, 19.0), 3.0);
  float screw = box(point - vec2(window.x * 0.62, window.y + ${(HOOP_RING + 0.5).toFixed(1)}), vec2(8.0, 3.2), 1.6);
  float body = min(outer, min(tab, screw));

  float fall = box(point - vec2(1.5, 4.0), window + ${HOOP_RING.toFixed(1)}, 24.0);
  vec3 color = desk * (1.0 - shade * (1.0 - smoothstep(-6.0, 11.0, fall)));

  // round plastic with light from above
  float across = clamp((inner - ${(HOOP_RING / 2).toFixed(2)}) / ${(HOOP_RING / 2).toFixed(2)}, -1.0, 1.0);
  vec2 q = abs(point) - window + 17.0;
  vec2 outward = max(q.x, q.y) < 0.0 ? (q.x > q.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(max(q, 0.0001));
  outward *= sign(point);
  float slope = across * abs(across) * abs(across);
  float lit = dot(outward, normalize(vec2(-0.5, -0.86))) * slope;
  vec3 ring = plastic * (1.0 + 0.10 * lit - 0.07 * abs(slope));
  if (outer > 0.0) ring = plastic * (0.95 - 0.10 * smoothstep(-1.6, 0.0, min(tab, screw)));
  // the gap between the two rings of the hoop
  ring *= 1.0 - 0.20 * (1.0 - smoothstep(0.12, 0.35 + pixel, abs(inner - 2.3)));
  color = mix(color, ring, clamp(0.5 - body / pixel, 0.0, 1.0));

  // the fabric lies deeper than the ring
  vec2 toLight = vec2(1.1, 2.4);
  float depth = box(point - toLight, window, 17.0);
  cloth *= 1.0 - 0.24 * smoothstep(-4.0, 1.0, depth) - 0.12 * smoothstep(-1.6, 0.0, inner);
  color = mix(color, cloth, clamp(0.5 - inner / pixel, 0.0, 1.0));
  result = vec4(color, 1.0);
}`;

const COPY_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D picture;
uniform vec2 viewport;
out vec4 result;
void main() { result = texture(picture, gl_FragCoord.xy / viewport); }`;

function program(gl, vertex, fragment) {
  const linked = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(linked, shader);
  }
  gl.linkProgram(linked);
  if (!gl.getProgramParameter(linked, gl.LINK_STATUS) && !gl.isContextLost()) throw new Error(gl.getProgramInfoLog(linked));
  const uniforms = {};
  const count = gl.getProgramParameter(linked, gl.ACTIVE_UNIFORMS) || 0;
  for (let index = 0; index < count; index++) {
    const {name} = gl.getActiveUniform(linked, index);
    uniforms[name] = gl.getUniformLocation(linked, name);
  }
  return {linked, uniforms};
}

const unit = (hex) => rgb(hex).map((value) => value / 255);

export class WebGLRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl2', {alpha: false, antialias: false, depth: false, stencil: false, powerPreference: 'high-performance'});
    if (!this.gl) throw new Error('no WebGL 2');
    this.count = 0;
    this.setup();
    canvas.addEventListener('webglcontextlost', (event) => event.preventDefault());
    canvas.addEventListener('webglcontextrestored', () => {
      this.setup();
      if (this.segments) this.setSegments(this.segments, this.count);
      if (this.matrices) this.setItems(this.matrices);
      this.onrestored?.();
    });
  }

  setup() {
    const {gl} = this;
    this.stitches = program(gl, STITCH_VERTEX, STITCH_FRAGMENT);
    this.table = program(gl, TABLE_VERTEX, TABLE_FRAGMENT);
    this.copy = program(gl, TABLE_VERTEX, COPY_FRAGMENT);
    this.empty = gl.createVertexArray();
    this.array = gl.createVertexArray();
    this.buffer = gl.createBuffer();
    gl.bindVertexArray(this.array);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, STRIDE, 0);
    gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, STRIDE, 16);
    gl.vertexAttribIPointer(2, 2, gl.UNSIGNED_SHORT, STRIDE, 20);
    for (const location of [0, 1, 2]) {
      gl.enableVertexAttribArray(location);
      gl.vertexAttribDivisor(location, 1);
    }
    gl.bindVertexArray(null);
    this.items = this.texture(gl.NEAREST);
    this.tile = null;
    this.tileId = '';
    this.big = null;
  }

  texture(filter) {
    const {gl} = this;
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return texture;
  }

  setSegments(bytes, count) {
    const {gl} = this;
    this.segments = bytes;
    this.count = count;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(bytes, 0, count * STRIDE), gl.DYNAMIC_DRAW);
  }

  // eight numbers for each item: a b c d, x y opacity 0
  setItems(matrices) {
    const {gl} = this;
    this.matrices = matrices;
    gl.bindTexture(gl.TEXTURE_2D, this.items);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 2, matrices.length / 8, 0, gl.RGBA, gl.FLOAT, matrices);
  }

  setTile(id) {
    if (this.tileId === id) return;
    const {gl} = this;
    this.tileId = id;
    this.tile = this.tile || this.texture(gl.LINEAR);
    gl.bindTexture(gl.TEXTURE_2D, this.tile);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, TILE_SIZE, TILE_SIZE, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(fabricTile(id).buffer));
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    const smooth = gl.getExtension('EXT_texture_filter_anisotropic');
    if (smooth) gl.texParameterf(gl.TEXTURE_2D, smooth.TEXTURE_MAX_ANISOTROPY_EXT, 4);
  }

  // Draw into a texture with twice the size, so the threads are smooth on displays which aren't retina
  target(width, height) {
    const {gl} = this;
    if (!this.big || this.big.width !== width || this.big.height !== height) {
      if (this.big) {
        gl.deleteTexture(this.big.texture);
        gl.deleteFramebuffer(this.big.frame);
      }
      const texture = this.texture(gl.LINEAR);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      const frame = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, frame);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      this.big = {texture, frame, width, height};
    }
    return this.big;
  }

  draw({view, hoop, fabric, colors, count = this.count, part = 1, highlight = -1, fine = false}) {
    const {gl, canvas} = this;
    if (gl.isContextLost()) return;
    const factor = fine ? 2 : 1;
    const [width, height] = [canvas.width * factor, canvas.height * factor];
    const pixel = 1 / (view.zoom * view.ratio * factor);
    this.setTile(fabric.id);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fine ? this.target(width, height).frame : null);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.BLEND);

    const table = this.table.uniforms;
    gl.useProgram(this.table.linked);
    gl.bindVertexArray(this.empty);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.tile);
    gl.uniform1i(table.tile, 0);
    gl.uniform2f(table.center, view.x, view.y);
    gl.uniform2f(table.viewport, width, height);
    gl.uniform1f(table.pixel, pixel);
    gl.uniform2f(table.field, hoop?.width || 1, hoop?.height || 1);
    gl.uniform3fv(table.fabric, unit(fabric.color));
    gl.uniform1f(table.strength, patternStrength(fabric.color));
    gl.uniform3fv(table.desk, unit(colors.desk));
    gl.uniform3fv(table.plastic, unit(colors.hoop));
    gl.uniform1f(table.shade, colors.shade);
    gl.uniform1f(table.showHoop, hoop ? 1 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    if (count > 0 && this.count) {
      const stitches = this.stitches.uniforms;
      gl.useProgram(this.stitches.linked);
      gl.bindVertexArray(this.array);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindTexture(gl.TEXTURE_2D, this.items);
      gl.uniform1i(stitches.items, 0);
      gl.uniform2f(stitches.center, view.x, view.y);
      gl.uniform2f(stitches.scale, 2 / (width * pixel), -2 / (height * pixel));
      gl.uniform1f(stitches.pixel, pixel);
      gl.uniform1f(stitches.radius, THREAD_WIDTH / 2);
      const drawn = Math.min(Math.ceil(count), this.count);
      gl.uniform1i(stitches.lastStitch, part < 1 ? drawn - 1 : -1);
      gl.uniform1f(stitches.lastPart, part);
      gl.uniform1i(stitches.highlight, highlight);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, drawn);
    }
    if (fine) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.disable(gl.BLEND);
      gl.useProgram(this.copy.linked);
      gl.bindVertexArray(this.empty);
      gl.bindTexture(gl.TEXTURE_2D, this.big.texture);
      gl.uniform1i(this.copy.uniforms.picture, 0);
      gl.uniform2f(this.copy.uniforms.viewport, canvas.width, canvas.height);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }

  // only for measuring: wait until everything is drawn
  finish() {
    const {gl} = this;
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4));
  }

  free() {
    this.gl.getExtension('WEBGL_lose_context')?.loseContext();
  }
}

// The same picture with simpler threads, for computers where WebGL doesn't work
export class CanvasRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext('2d', {alpha: false});
    this.count = 0;
    this.patterns = new Map();
  }

  setSegments(bytes, count) {
    this.floats = new Float32Array(bytes);
    this.bytes = new Uint8Array(bytes);
    this.words = new Uint16Array(bytes);
    this.count = count;
  }

  setItems(matrices) {
    this.matrices = matrices;
  }

  // The tile is averaged for small sizes, otherwise the weave turns into a plaid
  fabric(id, color, scale) {
    const step = 2 ** clamp(Math.round(Math.log2(TILE_SIZE / (TILE_MM * scale))), 0, 6);
    const size = TILE_SIZE / step;
    const key = `${id} ${color} ${size}`;
    if (!this.patterns.has(key)) {
      const tile = document.createElement('canvas');
      tile.width = tile.height = size;
      const full = fabricTile(id);
      const pixels = new Float32Array(size * size);
      for (let index = 0; index < full.length; index++) {
        const [x, y] = [index % TILE_SIZE, Math.floor(index / TILE_SIZE)];
        pixels[Math.floor(y / step) * size + Math.floor(x / step)] += full[index] / (step * step);
      }
      const context = tile.getContext('2d');
      const image = context.createImageData(size, size);
      const base = rgb(color);
      const strength = patternStrength(color);
      for (let index = 0; index < pixels.length; index++) {
        const light = (pixels[index] / 255 - 0.5) * 2 * strength;
        for (let channel = 0; channel < 3; channel++) {
          image.data[index * 4 + channel] = base[channel] + (light > 0 ? 295 - base[channel] : base[channel]) * light;
        }
        image.data[index * 4 + 3] = 255;
      }
      context.putImageData(image, 0, 0);
      const pattern = this.context.createPattern(tile, 'repeat');
      pattern.setTransform(new DOMMatrix().scale(TILE_MM / size));
      this.patterns.set(key, pattern);
    }
    return this.patterns.get(key);
  }

  draw({view, hoop, fabric, colors, count = this.count, part = 1, highlight = -1}) {
    const {context, canvas} = this;
    const scale = view.zoom * view.ratio;
    const [left, top] = [canvas.width / 2 - view.x * scale, canvas.height / 2 - view.y * scale];
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.fillStyle = hoop ? colors.desk : fabric.color;
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.setTransform(scale, 0, 0, scale, left, top);
    const pattern = this.fabric(fabric.id, fabric.color, scale);
    if (hoop) {
      const frame = (extra, corner) => {
        context.beginPath();
        context.roundRect(-hoop.width / 2 - extra, -hoop.height / 2 - extra, hoop.width + 2 * extra, hoop.height + 2 * extra, corner);
      };
      frame(HOOP_EDGE, 24);
      context.save();
      context.shadowColor = `rgba(0, 0, 0, ${colors.shade})`;
      context.shadowBlur = 12 * scale;
      context.shadowOffsetY = 4 * scale;
      context.fillStyle = colors.hoop;
      context.fill();
      context.restore();
      frame(HOOP_GAP, 17);
      context.fillStyle = pattern;
      context.fill();
      context.strokeStyle = 'rgba(0, 0, 0, 0.16)';
      context.lineWidth = 0.8;
      context.stroke();
    } else {
      context.fillStyle = pattern;
      context.fillRect(view.x - canvas.width / scale, view.y - canvas.height / scale, 2 * canvas.width / scale, 2 * canvas.height / scale);
    }
    this.drawStitches(Math.min(Math.ceil(count), this.count), part, highlight, 1 / scale, view);
  }

  drawStitches(count, part, highlight, pixel, view) {
    const {context, floats, bytes, words, matrices, canvas} = this;
    context.lineCap = 'round';
    // From far away the edges of the threads can't be seen, only their color
    const near = clamp((THREAD_WIDTH / pixel - 1.5) / 2.5, 0, 1);
    const [halfWidth, halfHeight] = [canvas.width * pixel / 2 + 1, canvas.height * pixel / 2 + 1];
    let start = 0;
    while (start < count) {
      const [r, g, b, visible] = bytes.subarray(start * STRIDE + 16, start * STRIDE + 20);
      const [item, block] = [words[start * 12 + 10], words[start * 12 + 11]];
      const matrix = matrices.subarray(item * 8, item * 8 + 8);
      const path = new Path2D();
      let end = start;
      while (end < count && end - start < 1500 && words[end * 12 + 10] === item && words[end * 12 + 11] === block) {
        const at = end * 6;
        const [x0, y0] = [matrix[0] * floats[at] + matrix[2] * floats[at + 1] + matrix[4], matrix[1] * floats[at] + matrix[3] * floats[at + 1] + matrix[5]];
        let x1 = matrix[0] * floats[at + 2] + matrix[2] * floats[at + 3] + matrix[4];
        let y1 = matrix[1] * floats[at + 2] + matrix[3] * floats[at + 3] + matrix[5];
        if (end === count - 1 && part < 1) [x1, y1] = [x0 + (x1 - x0) * part, y0 + (y1 - y0) * part];
        end++;
        if (Math.max(x0, x1) < view.x - halfWidth || Math.min(x0, x1) > view.x + halfWidth ||
            Math.max(y0, y1) < view.y - halfHeight || Math.min(y0, y1) > view.y + halfHeight) continue;
        path.moveTo(x0, y0);
        path.lineTo(x1, y1);
      }
      start = end;
      if (!visible || matrix[6] < 0.01) continue;
      context.globalAlpha = highlight < 0 || block === highlight ? matrix[6] : 0.16;
      const shade = (factor, add) => `rgb(${r * factor + add}, ${g * factor + add}, ${b * factor + add})`;
      context.strokeStyle = shade(0.93 - 0.21 * near, 8 - 4 * near);
      context.lineWidth = Math.max(THREAD_WIDTH, pixel);
      context.stroke(path);
      if (THREAD_WIDTH > 2 * pixel) {
        context.strokeStyle = shade(0.93, 18);
        context.lineWidth = THREAD_WIDTH * 0.45;
        context.stroke(path);
      }
    }
    context.globalAlpha = 1;
  }

  finish() {
    this.context.getImageData(0, 0, 1, 1);
  }

  free() {}
}

export function createRenderer(canvas) {
  try {
    if (!new URLSearchParams(location.search).has('canvas')) return new WebGLRenderer(canvas);
  } catch (error) {
    console.warn('Stitches are drawn without WebGL:', error.message);
  }
  if (canvas.getContext('2d')) return new CanvasRenderer(canvas);
  // a canvas which had WebGL can't do anything else
  const fresh = canvas.cloneNode();
  canvas.replaceWith(fresh);
  return new CanvasRenderer(fresh);
}
