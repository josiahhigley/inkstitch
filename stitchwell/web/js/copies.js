// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Several of the same in one hoop: the popover which asks how many, and where all of them go

import {h} from './dom.js';
import {isMadeInSteps, others, whatBelongsTo} from './flow.js';
import {factorForTwo, gapsFor, mostInRows, rowsInTheMiddle} from './place.js';
import {Scene} from './scene.js';
import {itemName, turnItem} from './session.js';
import {sessionCanvas} from './snapshot.js';
import {app, say, unit} from './state.js';
import {Button, closePopover, openPopover, Slider} from './ui.js';
import {copy, inUnit, round} from './util.js';

// The engine keeps the stitches of 40 things (CACHE_SIZE in engine.py).  With more of them, each with a name of its own, it would have to make
// all of them again after every change.
const MOST = 40;
// So many pictures can be compared at a glance.  For more numbers there is a slider.
const FEW = 5;
// Nobody makes something still smaller only to stitch two of it
const MUCH_SMALLER = 0.75;
const LABEL = 'Make several';

// ------------------------------------------------------------------------------------------------------ what is copied

const isNear = (one, other) => Math.abs(one - other) < 0.5;
// The settings of a saved project have another order than the ones which somebody has just chosen
const inOrder = (_, value) => (value && Object.getPrototypeOf(value) === Object.prototype ? Object.fromEntries(Object.entries(value).sort()) : value);
const originOf = ({type, file, settings}) => JSON.stringify([type, file, settings], inOrder);

function isSame(scene, one, other) {
  const [box, otherBox] = [scene.box(one), scene.box(other)];
  return originOf(one) === originOf(other) && isNear(box.width, otherBox.width) && isNear(box.height, otherBox.height);
}

// Letters on a tag need the tag, so this is what somebody wants to have several times.  Two tags at the same place lie on each other.
function tagBelow(editor, item, above = []) {
  const below = above.includes(item) ? null : editor.item(editor.preview?.items[item.id]?.on_applique?.applique);
  return below ? tagBelow(editor, below, [...above, item]) : item;
}

function largestOf(scene, items) {
  const size = (item) => scene.box(item).width * scene.box(item).height;
  return items.reduce((best, item) => (size(item) > size(best) + 1 ? item : best));
}

// The groups of things which stay together: what is selected and all of the same kind.  main: what tells where a group is
function groupsOf(editor, chosen) {
  const {project: {items: all}, scene} = editor;
  const largest = largestOf(scene, chosen.filter(({hidden}) => !hidden));
  const groups = all.filter((item) => !item.hidden && isSame(scene, item, largest)).map((main) => {
    const own = whatBelongsTo(editor, main);
    return {main, items: all.filter((item) => item === main || own.includes(item))};
  });
  const isComplete = chosen.every((item) => groups.filter(({items}) => items.includes(item)).length === 1);
  if (isComplete) return groups;
  const beside = sideBySide(editor, chosen);
  return isMadeInSteps(editor, largest) && hasLeftOvers(scene, groups, chosen, beside[0].items) ? groups : beside;
}

// Whether a tag was deleted, but not what was on it.  Then somebody wants to have the next tag and not everything once more.
function hasLeftOvers(scene, groups, chosen, together) {
  const onTags = groups.flatMap(({items}) => items);
  return groups.filter(({main}) => together.includes(main)).length > 1
    || chosen.some((item) => !onTags.includes(item) && onTags.some((other) => isSame(scene, item, other)));
}

// Things which lie beside each other are one group.  Its copies have the same things at the same places.
function sideBySide({project: {items: all}, scene}, chosen) {
  const first = chosen.find(({hidden}) => !hidden);
  const like = (items, main) => items.map((item) => {
    const wanted = {...item, x: item.x + main.x - first.x, y: item.y + main.y - first.y};
    turnItem(wanted, main.rotation - first.rotation, main.x, main.y);
    return all.find((other) => isSame(scene, other, item) && ['x', 'y', 'rotation'].every((key) => isNear(other[key], wanted[key])));
  });
  const groupsLike = (items) => all.filter((item) => !item.hidden && isSame(scene, item, first))
    .map((main) => ({main, items: main === first ? items : like(items, main)})).filter(({items: found}) => found.every(Boolean));
  // if several copies are selected, the things of each one follow one another
  const groups = groupsLike(chosen.slice(0, chosen.length / chosen.filter((item) => isSame(scene, item, first)).length));
  return chosen.every((item) => groups.some(({items}) => items.includes(item))) ? groups : groupsLike(chosen);
}

// --------------------------------------------------------------------------------------------------------- where they go

class Copies {
  constructor(editor, ids) {
    this.editor = editor;
    this.project = editor.project;
    this.preview = editor.preview;
    const selected = this.project.items.filter((item) => ids.includes(item.id) && !item.hidden).map((item) => tagBelow(editor, item));
    const chosen = new Set(selected.flatMap((item) => [item, ...whatBelongsTo(editor, item)]));
    this.groups = groupsOf(editor, this.project.items.filter((item) => chosen.has(item)));
    // they can be different, for example two tags with their names: then the new ones are copies of both in turn
    this.sources = this.groups.filter(({main}) => chosen.has(main));
    this.rest = others(editor, this.groups.flatMap(({items}) => items.map(({id}) => id)));
    this.now = this.groups.length;
    this.fresh = [];
    this.results = new Map();
    this.pictures = new Map();
    this.most = this.rest.length ? this.now + this.gaps(MOST - this.now).length : this.mostIn(this.project.hoop);
  }

  // How many fit into a hoop with nothing else in it
  mostIn(hoop) {
    return Math.min(MOST, Math.max(...[0, 90].map((angle) => mostInRows(hoop, this.turned(this.groups, angle).cell))));
  }

  // Without stitches nobody knows how large it is
  get isKnown() {
    return this.sources.every(({items}) => items.every(({id, hidden}) => hidden || this.editor.scene.known.has(id)));
  }

  // About so many stitches it will be
  stitches(count) {
    const {scene: {known}} = this.editor;
    const inGroup = ({items}) => items.filter(({hidden}) => !hidden)
      .reduce((sum, {id}) => sum + known.get(id).runs.reduce((points, run) => points + run.points.length / 2, 0), 0);
    return this.preview.stats.stitches + (count - this.now) * Math.max(...this.sources.map(inGroup));
  }

  // The first ones of the new groups
  copies(count) {
    while (this.fresh.length < count) {
      const {main, items} = this.sources[this.fresh.length % this.sources.length];
      const twins = this.editor.copies(items);
      this.fresh.push({main: twins[items.indexOf(main)], items: twins});
    }
    return this.fresh.slice(0, count);
  }

  // Everything in the hoop when there are so many of them
  itemsFor(count) {
    if (!this.results.has(count)) {
      const groups = this.rest.length ? this.inGaps(count) : this.inRows(count);
      const changed = new Map(groups.slice(0, this.now).flat().map((item) => [item.id, item]));
      this.results.set(count, [...this.project.items.map((item) => changed.get(item.id) || item), ...groups.slice(this.now).flat()]);
    }
    return this.results.get(count);
  }

  // What is there stays where it is
  inGaps(count) {
    const missing = count - this.now;
    const places = this.gaps(missing);
    return [...this.groups.map(({items}) => items), ...this.copies(missing).map(({items}, index) => {
      const {center: [x, y]} = this.editor.scene.around(items);
      return movedBy(items, places[index].x - x, places[index].y - y);
    })];
  }

  gaps(count) {
    const {scene} = this.editor;
    const boxes = this.sources.map(({items}) => scene.around(items));
    const [width, height] = ['width', 'height'].map((side) => Math.max(...boxes.map((box) => box[side])));
    const there = [...this.groups.map(({items}) => scene.around(items)), ...this.rest.map((item) => scene.around([item]))];
    return gapsFor(this.project.hoop, {width, height, center: boxes[0].center}, there, count);
  }

  // All of them together in the middle of the hoop.  They are only turned if there is no room for so many without it.
  inRows(count) {
    const groups = [...this.groups, ...this.copies(count - this.now)];
    for (const angle of [0, 90]) {
      const {cell, turned} = this.turned(groups, angle);
      const places = rowsInTheMiddle(this.project.hoop, cell, count);
      if (places) {
        return this.closest(places).map((place, index) => {
          const {items, center: [x, y]} = turned[index];
          return movedBy(items, place.x + cell.x - x, place.y + cell.y - y);
        });
      }
    }
    return null;
  }

  // Turned like the first one which is selected, and then by this angle.  cell: the room which each needs around the center of its main thing
  turned(groups, angle) {
    const {scene} = this.editor;
    const wanted = this.sources[0].main.rotation + angle;
    const turned = groups.map(({main, items: before}) => {
      const {center} = scene.box(main);
      const degrees = shortestTurn(main.rotation, wanted);
      const items = degrees ? before.map((item) => turnedAround(item, degrees, center)) : before;
      const {left, top, right, bottom} = scene.around(items);
      return {items, center, sides: [center[0] - left, center[1] - top, right - center[0], bottom - center[1]]};
    });
    const [left, top, right, bottom] = [0, 1, 2, 3].map((side) => Math.max(...turned.map(({sides}) => sides[side])));
    return {turned, cell: {width: left + right, height: top + bottom, x: (left - right) / 2, y: (top - bottom) / 2}};
  }

  // What is there gets the closest places, and the new ones what is left.  Returns the place of each.
  closest(places) {
    const centers = this.groups.map(({main}) => this.editor.scene.box(main).center);
    const pairs = centers.flatMap(([x, y], group) => places.map((place) => ({group, place, away: Math.hypot(place.x - x, place.y - y)})));
    const taken = new Map();
    const free = new Set(places);
    for (const {group, place} of pairs.sort((one, other) => one.away - other.away)) {
      if (!taken.has(group) && free.delete(place)) taken.set(group, place);
    }
    return [...centers.map((_, group) => taken.get(group)), ...free];
  }

  // Then all of them are where they should be and nobody has to move them, so none is selected
  use(count) {
    this.editor.change(LABEL, (project) => { project.items = copy(this.itemsFor(count)); }, {select: []});
  }
}

const movedBy = (items, x, y) => items.map((item) => ({...item, x: round(item.x + x), y: round(item.y + y)}));

// What is upside down stays like that
function shortestTurn(from, to) {
  const degrees = ((to - from) % 360 + 540) % 360 - 180;
  return Math.abs(degrees) > 90 ? degrees - 180 * Math.sign(degrees) : degrees;
}

function turnedAround(item, degrees, [x, y]) {
  const turned = {...item};
  turnItem(turned, degrees, x, y);
  return turned;
}

// ---------------------------------------------------------------------------------------------------------- the popover

// at: where the pointer is, without it the popover is beside the button in the panel
export function openCopies(items, at = null) {
  const ids = items.map(({id}) => id);
  let copies = null;
  let count = 0;
  const choose = (number) => { count = number; app.update(); };
  const use = (number) => {
    closePopover();
    copies.use(number);
    say(`${number} in the hoop`);
  };
  const button = document.querySelector('[data-several]');
  // Beside the panel: when it is gone, the pointer must not be on a thread, because then only this thread is bright
  const place = at ? {anchor: at, side: 'menu'} : {anchor: button, around: button?.parentElement, side: 'left'};
  openPopover({...place, label: LABEL, class: 'several', content: () => {
    const {editor} = app;
    const {project, preview} = editor;
    const nothing = (text) => h('p', {class: 'hint'}, text);
    if (!project.items.some(({id, hidden}) => ids.includes(id) && !hidden)) return nothing('Nothing is selected');
    if (copies?.project !== project || copies.preview !== preview) copies = new Copies(editor, ids);
    if (!copies.isKnown) return nothing(editor.busy ? 'Waiting for the stitches…' : 'Nothing is stitched yet');
    const {now, most} = copies;
    const numbers = Array.from({length: Math.max(0, most - now)}, (_, index) => now + 1 + index);
    const best = numbers.findLast((number) => !isTooMuch(copies, number)) ?? numbers[0];
    if (!numbers.includes(count)) count = best;
    return [
      h('h3', null, `How many ${isSideBySide(copies) ? 'of these' : `“${itemName(copies.sources[0].main)}”`} in this hoop?`),
      !numbers.length ? h('p', null, noMore(copies)) : numbers.length <= FEW ? Few(copies, numbers, best, use) : Many(copies, count, choose, use),
      numbers.length > 0 && copies.rest.length > 0 && nothing('Everything else stays where it is.'),
    ];
  }});
}

// Things beside each other have no name together
function isSideBySide({editor, sources: [{main, items}]}) {
  const own = whatBelongsTo(editor, main);
  return !items.every((item) => item === main || own.includes(item));
}

// The machine may refuse a file with so many stitches
const isTooMuch = (copies, count) => copies.stitches(count) > app.info.max_stitches;

function Few(copies, numbers, best, use) {
  return h('div', {class: 'several-choices'}, numbers.map((number) => h('button', {
    type: 'button', key: number, 'data-first': number === best ? true : undefined, onClick: () => use(number),
  }, Picture(copies, number), h('b', null, number),
  isTooMuch(copies, number) ? h('span', null, 'many stitches') : number === copies.most && h('span', null, 'fills the hoop'))));
}

function Many(copies, count, choose, use) {
  const {now, most} = copies;
  return h('div', {class: 'several-many'},
    Picture(copies, count),
    Slider({label: 'All together', value: count, min: now + 1, max: most, text: `${isTooMuch(copies, count) ? 'many stitches: ' : ''}${count}`, onInput: choose}),
    Button({label: `Put ${count} in the hoop`, kind: 'primary', 'data-first': true, onClick: () => use(count)}));
}

let pictures = 0;

// The hoop as it will be
function Picture(copies, count) {
  const {editor: {project, scene: {known}}} = copies;
  if (!copies.pictures.has(count)) {
    // with many small things there are many numbers, and nobody needs all of them again
    if (copies.pictures.size > FEW) copies.pictures.clear();
    const session = {project: {...project, items: copies.itemsFor(count)}, scene: new Scene()};
    session.scene.known = known;
    session.scene.sync(session.project);
    copies.pictures.set(count, {session, key: `picture ${++pictures}`});
  }
  const {session, key} = copies.pictures.get(count);
  const {width, height} = project.hoop;
  return h(...sessionCanvas(session, {key, hoop: project.hoop, style: {'aspect-ratio': `${width} / ${height}`}}));
}

// Why there can't be another one, and what helps
function noMore(copies) {
  const {editor: {project: {hoop}, scene}, sources: [{main, items}], now, rest} = copies;
  if (now >= MOST) return `There are ${now} already. More are too many for one project.`;
  const alone = copies.mostIn(hoop);
  if (rest.length && alone > now) return `${now > 1 ? `There are ${now} already, and t` : 'T'}here is no free place for another one. Without the other things there is room for ${alone}.`;
  const larger = app.info.hoops.find((other) => other.width * other.height > hoop.width * hoop.height && copies.mostIn(other) > now);
  const help = larger ? ` The ${larger.name} hoop has room for ${copies.mostIn(larger)}.` : '';
  if (now > 1) return `There are ${now} already, and the hoop is full.${help}`;
  if (isSideBySide(copies)) return `Together they are too large to fit twice.${help}`;
  const factor = factorForTwo(hoop, scene.around(items));
  const isPossible = items.length === 1 && factor > Math.max(app.stage.resizeLimits(items).low, MUCH_SMALLER);
  // a little less, because it is rounded
  const width = inUnit(0.998 * factor * scene.size([main]).width, unit());
  return `It is too large for two.${help || (isPossible ? ` Two fit if it is ${width} ${unit()} wide.` : '')}`;
}
