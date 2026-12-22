// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Where new things go: beside what is in the hoop already, so that nothing is hidden below something else.  All lengths in mm.

import {clamp, round} from './util.js';

const GAP = 4;
const EDGE = 1;

const area = (left, top, right, bottom) => ({left, top, right, bottom, width: right - left, height: bottom - top});
const whole = ({width, height}) => area(EDGE - width / 2, EDGE - height / 2, width / 2 - EDGE, height / 2 - EDGE);

// What is free below, above and beside everything which is there.  around: the rectangle around it, null for an empty hoop
export function freeAreas(hoop, around) {
  const {left, top, right, bottom} = whole(hoop);
  if (!around) return [whole(hoop)];
  return [
    area(left, Math.max(top, around.bottom + GAP), right, bottom), area(left, top, right, Math.min(bottom, around.top - GAP)),
    area(Math.max(left, around.right + GAP), top, right, bottom), area(left, top, Math.min(right, around.left - GAP), bottom),
  ].filter(({width, height}) => width > 0 && height > 0);
}

// How much smaller something has to be for an area.  1: it fits as it is
export const factorFor = ({width, height}, room) => Math.min(1, room.width / width, room.height / height);

// The area where it can stay the largest, the first one of several.  null if there is none
export function bestArea(areas, size) {
  return areas.reduce((best, next) => (!best || factorFor(size, next) > factorFor(size, best) + 0.001 ? next : best), null);
}

// As close to a point as the area allows
export function placeIn(room, {width, height}, [x, y] = [0, 0]) {
  const [across, down] = [Math.max(0, room.width - width) / 2, Math.max(0, room.height - height) / 2];
  const [middle, center] = [(room.left + room.right) / 2, (room.top + room.bottom) / 2];
  return {x: round(clamp(x, middle - across, middle + across), 1), y: round(clamp(y, center - down, center + down), 1)};
}

// Equal places side by side in which the smallest of these sizes stays as large as possible
export function placesFor(sizes, room) {
  let best = null;
  for (let columns = 1; columns <= sizes.length; columns++) {
    const rows = Math.ceil(sizes.length / columns);
    const [width, height] = [(room.width - GAP * (columns - 1)) / columns, (room.height - GAP * (rows - 1)) / rows];
    const smallest = Math.min(...sizes.map((size) => Math.max(size.width, size.height) * factorFor(size, {width, height})));
    if (width > 0 && height > 0 && (!best || smallest > best.smallest + 0.001)) best = {columns, width, height, smallest};
  }
  if (!best) return null;
  const {columns, width, height} = best;
  return sizes.map((_, index) => {
    const row = Math.floor(index / columns);
    // the last row may have less in it, but it is in the middle, too
    const missing = columns - Math.min(columns, sizes.length - row * columns);
    const left = room.left + (index % columns + missing / 2) * (width + GAP);
    const top = room.top + row * (height + GAP);
    return area(left, top, left + width, top + height);
  });
}

// Two parts of an area, first one below the other, then side by side.  share: of the first one
export function split({left, top, right, bottom, width, height}, share) {
  const [down, across] = [top + (height - GAP) * share, left + (width - GAP) * share];
  return [[area(left, top, right, down), area(left, down + GAP, right, bottom)], [area(left, top, across, bottom), area(across + GAP, top, right, bottom)]];
}

// Whether two rectangles share more than a little of the smaller one
export function overlap(first, second) {
  const across = Math.min(first.right, second.right) - Math.max(first.left, second.left);
  const down = Math.min(first.bottom, second.bottom) - Math.max(first.top, second.top);
  return across > 0 && down > 0 && across * down > 0.05 * Math.min(first.width * first.height, second.width * second.height);
}
