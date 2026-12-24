// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// What the panel tells about threads: the steps at the machine, which colors of which items they come from, and how stiff
// the result will be.

import {app, threadOf} from './state.js';
import {capital, colorDistance, listed, noteOf} from './util.js';

// The steps of an applique from Brother's software have names of their own, even if something else has the same color,
// and nobody can look for a thread with such a name
export const isThread = (name) => app.info.threads.some((thread) => thread.name === name);
// The machine has no name for every color: skin can be “Amber Red” for it, but nobody should look for a red thread
export const threadName = (block) => capital(block.looks || '') || block.machine_name;
const sameThread = (block, other) => block.color === other.color && block.machine_name === other.machine_name;

export function threadSteps(session) {
  const {preview, scene, project} = session;
  if (!preview) return [];
  const present = new Map(project.items.filter((item) => !item.hidden).map((item) => [item.id, item]));
  const steps = preview.blocks.flatMap((block, index) => {
    const uses = [];
    let applique = false;
    for (const id of new Set(block.runs.map((run) => run.item))) {
      if (!present.has(id)) continue;
      const step = appliqueStep(preview, id, index);
      if (step) {
        uses.push({item: id, source: step.color});
        applique = true;
        continue;
      }
      for (const [source, thread] of scene.known.get(id)?.threads || []) if (thread === block.color) uses.push({item: id, source});
    }
    const changed = uses.map(({item}) => scene.changes?.get(item)?.get(block.color));
    const color = changed.length && changed.every((entry) => entry !== undefined && entry === changed[0]) ? changed[0] : block.color;
    // null: it isn't stitched any more
    if (!uses.length || color === null) return [];
    // A row with the step of a tag is about this step.  A motif on the tag only has the same thread, and it can get another one.
    const main = applique ? uses.filter(({item}) => appliqueStep(preview, item, index)) : uses;
    const first = preview.blocks.findIndex((other) => sameThread(other, block));
    return {
      index, block, uses, main, applique, color, hint: block.hint, sameAs: first < index ? first : undefined,
      name: (color !== block.color && threadOf(color)?.name) || block.machine_name,
      // looks: what it is called instead, see threadName
      shade: color === block.color ? block.shade || '' : '',
      looks: color === block.color ? capital(block.looks || '') : '',
      notes: notesAbout(uses, main, present, preview),
      stitches: block.stitches, minutes: block.minutes, length: block.thread_length,
    };
  });
  return steps;
}

// What somebody has written about the things in a row, each note once.  about: which of them it is for if it isn't for the whole row, because
// the wrong fabric on a tag ruins it.  service.notes_of does the same for the sheet.
function notesAbout(uses, main, items, preview) {
  const owners = new Map();
  // Copies take turns, so that the way is short.  The notes have the same order at every stop.
  for (const {item, source} of [...uses].sort((a, b) => byPlace(items.get(a.item), items.get(b.item)))) {
    const text = noteOf(items.get(item), source);
    if (text) owners.set(text, (owners.get(text) || new Set()).add(items.get(item)));
  }
  const row = uses.map(({item}) => items.get(item));
  return [...owners].map(([text, some]) => ({text, about: main.every(({item}) => some.has(items.get(item))) ? '' : calledIn(preview, [...some], row)}));
}

const byPlace = (one, other) => one.y - other.y || one.x - other.x;
const together = (preview, {id}) => preview.items[id].called_together;

// Each of them with its place, but only one name for all copies in this row
export function calledIn(preview, items, row) {
  const names = [...items].sort(byPlace).map((item) => {
    const copies = new Set(row.filter((other) => together(preview, other) === together(preview, item)));
    return copies.size > 1 && [...copies].every((copy) => items.includes(copy)) ? together(preview, item) : preview.items[item.id].called;
  });
  return listed([...new Set(names)]);
}

export const isCalledLike = (preview, one, other) => together(preview, one) === together(preview, other);

// Which step of an applique is stitched in this block.  The machine stops between them, so there is only one.
function appliqueStep(preview, id, index) {
  const {steps} = preview.items[id] || {};
  return steps?.length ? steps[stepBlocks(preview, id).indexOf(index)] : undefined;
}

// The numbers of the blocks which have stitches of an item
export const stepBlocks = (preview, id) => preview.blocks.flatMap((block, index) => (block.runs.some((run) => run.item === id) ? index : []));

export function hiddenColors(project) {
  return project.items.flatMap((item) => Object.entries(item.colors || {}).filter(([, thread]) => thread === null)
    .map(([source]) => ({item: item.id, source})));
}

// All places where the thread of a step is used, also in other steps
export function usesOf(steps, step, only = null) {
  const uses = steps.filter((other) => sameThread(other.block, step.block)).flatMap((other) => other.uses);
  const unique = new Map(uses.map((use) => [`${use.item} ${use.source}`, use]));
  return [...unique.values()].filter((use) => !only || only.has(use.item));
}

// Each step of an applique has a thread of its own, even if some of them are the same.  So nothing else changes with it, and it doesn't
// change with anything else.
export const ownUses = (steps, step) => (step.applique ? step.uses : usesOf(steps.filter((other) => !other.applique), step));

export function nearestThread(threads, color) {
  return threads.reduce((best, thread) => (colorDistance(thread.color, color) < colorDistance(best.color, color) ? thread : best));
}

const CELL = 2;
const stiffnessCache = new WeakMap();

// Millimeters of thread per mm² where there are stitches.  One layer of fill with underlay is about 6.5.
export function stiffness(preview) {
  if (!preview?.stats?.stitches) return null;
  if (stiffnessCache.has(preview)) return stiffnessCache.get(preview);
  const [left, top, right, bottom] = preview.stats.bounds;
  const columns = Math.ceil((right - left) / CELL) + 1;
  const rows = Math.ceil((bottom - top) / CELL) + 1;
  const cells = new Float32Array(columns * rows);
  for (const {runs} of preview.blocks) {
    for (const {points} of runs) {
      for (let index = 0; index + 3 < points.length; index += 2) {
        const [dx, dy] = [points[index + 2] - points[index], points[index + 3] - points[index + 1]];
        const length = Math.hypot(dx, dy) / 2;
        for (const part of [0.25, 0.75]) {
          const column = Math.floor((points[index] + dx * part - left) / CELL);
          cells[Math.floor((points[index + 1] + dy * part - top) / CELL) * columns + column] += length;
        }
      }
    }
  }
  let [sum, covered] = [0, 0];
  for (const thread of cells) {
    if (thread > CELL * CELL * 0.8) {
      sum += thread;
      covered++;
    }
  }
  const density = covered ? sum / covered / (CELL * CELL) : 0;
  const area = covered * CELL * CELL / 100;
  // the server knows it better, because it looks at the fabric, too
  const known = ['soft', 'medium', 'stiff'].indexOf(preview.stats.stiffness);
  const level = known >= 0 ? known : density < 4.2 || area < 6 ? 0 : density < 8.5 ? 1 : 2;
  const result = {density, area, level, word: ['Soft', 'Medium', 'Stiff'][level],
    text: ['Stays soft and flexible', 'You will feel it, still comfortable', 'Feels like a patch'][level]};
  stiffnessCache.set(preview, result);
  return result;
}
