// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Watch the machine: shows the stitches one after another

import {apply} from './scene.js';
import {BOTTOM} from './stage.js';
import {clamp} from './util.js';

// stitches per second of the machine at full speed
const MACHINE_SPEED = 650 / 60;
export const SPEEDS = [[1, 'Like the machine'], [10, '10 × faster'], [30, '30 × faster'], [100, '100 × faster']];

export class Player {
  constructor(stage, onchange) {
    this.stage = stage;
    this.onchange = onchange;
    this.active = false;
    this.playing = false;
    this.position = 0;
    this.speed = 30;
  }

  open(session) {
    this.session = session;
    this.active = true;
    this.position = 0;
    // a big design takes about half a minute, a small one is shown calmly
    this.speed = this.total / (30 * MACHINE_SPEED) > 40 ? 100 : this.total / (10 * MACHINE_SPEED) > 25 ? 30 : 10;
    this.stage.player = this;
    this.stage.coverBottom(BOTTOM + 58);
    this.play();
  }

  close() {
    this.pause();
    this.active = false;
    this.stage.player = null;
    this.stage.coverBottom(BOTTOM);
    this.stage.draw();
    this.onchange();
  }

  get total() {
    return this.session?.scene.plannedCount || 0;
  }

  get block() {
    const {blockStarts} = this.session.scene;
    let index = 0;
    while (index < blockStarts.length - 2 && this.position >= blockStarts[index + 1]) index++;
    return index;
  }

  // The number of the stitch, counted like everywhere else.  What is drawn are the lines from one stitch to the next, a few less.
  get stitch() {
    const {scene: {blockStarts}, preview: {blocks}} = this.session;
    const {block} = this;
    const before = blocks.slice(0, block).reduce((sum, {stitches}) => sum + stitches, 0);
    const lines = blockStarts[block + 1] - blockStarts[block];
    return Math.round(before + blocks[block].stitches * (this.position - blockStarts[block]) / Math.max(lines, 1));
  }

  play() {
    if (this.position >= this.total) this.position = 0;
    this.playing = true;
    let last = performance.now();
    const step = (now) => {
      if (!this.playing) return;
      this.position = Math.min(this.total, this.position + (now - last) / 1000 * MACHINE_SPEED * this.speed);
      last = now;
      if (this.position >= this.total) this.playing = false;
      else requestAnimationFrame(step);
      this.stage.draw();
      this.onchange();
    };
    requestAnimationFrame(step);
    this.onchange();
  }

  pause() {
    this.playing = false;
    this.stage.draw();
    this.onchange();
  }

  seek(position) {
    this.position = clamp(position, 0, this.total);
    this.stage.draw();
    this.onchange();
  }

  // To the beginning of the next or this thread
  jump(direction) {
    const {blockStarts} = this.session.scene;
    const {block} = this;
    if (direction > 0) this.seek(blockStarts[block + 1]);
    else this.seek(blockStarts[this.position - blockStarts[block] > 12 ? block : Math.max(0, block - 1)]);
  }

  // Where the needle is, in mm
  needle() {
    const {scene, project} = this.session;
    const index = Math.min(Math.ceil(this.position), this.total) - 1;
    if (index < 0 || this.position >= this.total) return null;
    const floats = new Float32Array(scene.buffer, index * 24, 4);
    const [, item] = new Uint16Array(scene.buffer, index * 24 + 18, 2);
    const part = this.position - index;
    const matrix = scene.matrices(project).subarray(item * 8, item * 8 + 6);
    return apply(matrix, floats[0] + (floats[2] - floats[0]) * part, floats[1] + (floats[3] - floats[1]) * part);
  }
}
