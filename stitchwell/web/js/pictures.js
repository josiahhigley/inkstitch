// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// What is known about uploaded pictures.  The converter leaves out the empty margin of a picture, so a design has the size and the
// proportions of what is inside, not the ones of the file.

import {api} from './api.js';
import {app} from './state.js';

export const WHOLE = [0, 0, 1, 1];

const files = new Map();

export function rememberFiles(received) {
  for (const file of received) files.set(file.id, file);
}

// null: it isn't known yet, the page is drawn again when it is
export function fileOf(id) {
  if (!files.has(id)) {
    files.set(id, null);
    api.file(id).then((file) => {
      files.set(id, file);
      app.stage?.draw();
      app.update();
    }).catch(() => {});
  }
  return files.get(id);
}

// The part of the picture which becomes the design (0...1), and its size in pixels.  It is only an estimate: photos may lose more.
export function motifOf(file, {crop, background} = {}) {
  const used = crop || WHOLE;
  const content = background === 'keep' ? WHOLE : file.content || WHOLE;
  let part = [Math.max(used[0], content[0]), Math.max(used[1], content[1]), Math.min(used[2], content[2]), Math.min(used[3], content[3])];
  if (part[2] <= part[0] || part[3] <= part[1]) part = used;
  return {part, width: (part[2] - part[0]) * file.width, height: (part[3] - part[1]) * file.height};
}

// Where the picture lies in the hoop, so that its motif is where the stitches are.  part: what lies at center, width: of this part in mm.
// The converter tells it with the stitches, everything else is only an estimate.
// It doesn't matter whether the converter counts the empty margin as a part of the design.
export function placeOf(item, file, box) {
  if (box.part) return {part: box.part, center: box.center, width: box.width};
  const crop = item.settings.crop || WHOLE;
  if (box.known && box.width < 0.94 * item.width) return {part: crop, center: [item.x, item.y], width: item.width};
  const {part, width, height} = motifOf(file, item.settings);
  if (Math.abs(Math.log(box.height * width / (box.width * height))) < 0.1) return {part, center: box.center, width: box.width};
  // the background of a photo is gone, and nobody knows where the rest was: the picture is at least as large as the rest
  const proportions = (crop[2] - crop[0]) * file.width / ((crop[3] - crop[1]) * file.height);
  return {part: crop, center: box.center, width: Math.max(box.width, box.height * proportions)};
}
