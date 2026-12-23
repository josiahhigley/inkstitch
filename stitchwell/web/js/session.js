// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// A project and its stitches.  Session asks for new stitches when something has changed, Editor adds undo, the selection and
// saving.  Projects are never modified: every change makes a new one, so undo only has to remember the old ones.

import {api, isOutdated} from './api.js';
import {Scene} from './scene.js';
import {app} from './state.js';
import {clamp, copy, debounce, newId, round, shorten} from './util.js';

const UNDO_STEPS = 300;
// Browsers may give up waiting for an answer after a minute, slow computers need longer for a big picture
const PATIENCE = 40;
// Seconds until the next try when a project could not be saved
const RETRY = 3;

// Notes are only for whoever stands at the machine
export const withoutNotes = (items) => items.map(({notes, ...item}) => item);
// What decides about the stitches and the checks: names are used in their sentences, and thread can hide on a fabric of the same color
const stitchKey = ({fabric, fabric_color: color, hoop, sort_colors: sort, share_threads: share, items}) => JSON.stringify([fabric, color, hoop, sort, share, withoutNotes(items)]);
const conversionKey = (item, fabric) => JSON.stringify([item.file, item.rotation, item.mirrored, item.width, item.settings, fabric]);

export function newProject(settings = {}) {
  return {
    name: UNTITLED, id: newId(32), hoop: settings.hoop || {id: '5x7', name: '5 × 7 in', width: 130, height: 180},
    fabric: settings.fabric || 'cotton', fabric_color: settings.fabric_color || '#e6e2d9',
    sort_colors: true, share_threads: 'close', items: [], version: 1,
  };
}

export function newItem(type, values = {}) {
  return {type, id: newId(), name: '', file: '', x: 0, y: 0, rotation: 0, mirrored: false, width: 0, hidden: false, colors: {}, notes: {}, settings: {}, ...values};
}

// The style is always saved: the page starts photos in another one, see setUpPictures
export const pictureSettings = (item) => ({style: 'filled', color_count: 6, background: 'auto', detail: 0.5, crop: null, border: false, angles: {}, ...item.settings});
export const textSettings = (item) => ({text: '', font: '', height: 20, letter_spacing: 0, line_spacing: 1, align: 'center', curve: 'straight', curve_amount: 0.5, monogram: 'none', frame: 'none', small_letters: false, line: 'thin', ...item.settings});
export const itemName = (item) => item.name || (item.type === 'text' ? textSettings(item).text.replace(/\s+/g, ' ') : '') || {picture: 'Picture', design: 'Design', text: 'Name'}[item.type];

// A project is called like the first thing in it, until somebody gives it another name
const UNTITLED = 'Untitled';
const projectName = (item) => (item ? shorten(itemName(item), 60) : UNTITLED);
export const copyName = (name) => `${name} copy`;

// The name after a change.  Something which only gets another place in the list doesn't change it.
function nameAfter({name, items}, next) {
  if (next.name !== name) return next.name;
  const source = items.find((item) => [projectName(item), copyName(projectName(item))].includes(name));
  if (!source && (name !== UNTITLED || items.length)) return name;
  const now = source && next.items.find(({id}) => id === source.id);
  return now && projectName(now) === projectName(source) ? name : projectName(now || next.items[0]);
}

export class Session {
  // colors: stitch everything with these threads, what has been chosen is only shown
  constructor(project, onchange, {colors = null} = {}) {
    this.project = project;
    this.onchange = onchange;
    this.colors = colors;
    this.scene = new Scene();
    this.preview = null;
    this.converted = new Set();
    this.asked = '';
    this.busy = null;
    this.problem = null;
    this.closed = false;
    this.later = debounce(() => this.stitch(), 260);
  }

  setProject(project, when = 'now') {
    this.project = project;
    this.scene.sync(project);
    if (when === 'now') this.later.now();
    else if (when === 'later') this.later();
    this.onchange?.('project');
  }

  item(id) {
    return this.project.items.find((item) => item.id === id);
  }

  // What the server has to stitch
  get order() {
    const {project, colors} = this;
    return colors ? {...project, items: project.items.map((item) => ({...item, colors}))} : project;
  }

  // Whether the stitches belong to the project as it is now
  get current() {
    return Boolean(this.preview) && !this.busy && !this.problem && this.asked === stitchKey(this.order);
  }

  async stitch(again = false) {
    const project = this.order;
    const key = stitchKey(project);
    if (this.closed || (key === this.asked && !again && !this.problem)) return;
    this.request?.abort();
    const request = (this.request = new AbortController());
    request.sent = Date.now();
    this.asked = key;
    this.problem = null;
    const conversions = project.items.filter((item) => item.type === 'picture' && !item.hidden && !this.converted.has(conversionKey(item, project.fabric)));
    const started = this.started || Date.now();
    this.busy = {since: this.busy?.since && this.busy.conversions.length ? this.busy.since : started, conversions};
    this.started = 0;
    this.onchange?.('busy');
    if (conversions.length) this.follow(request);
    try {
      const preview = await api.stitch(project, request.signal);
      if (this.request !== request || this.closed) return;
      for (const item of conversions) this.converted.add(conversionKey(item, project.fabric));
      if (conversions.length) Session.onconversion?.((Date.now() - started) / 1000 / conversions.length);
      this.preview = preview;
      this.scene.load(preview, project);
      this.scene.sync(this.project);
      this.busy = null;
      this.onchange?.('preview');
    } catch (error) {
      if (this.request !== request || this.closed) return;
      // Somebody else has asked for the same project: not a problem of this request
      if (isOutdated(error)) {
        this.busy = null;
        this.asked = '';
        this.later();
        return;
      }
      if (error.status === 0 && Date.now() - request.sent > PATIENCE * 1000) {
        this.started = started;
        this.stitch(true);
        return;
      }
      this.busy = null;
      this.problem = error.message;
      this.onchange?.('problem');
    }
  }

  // What the converter is doing just now
  async follow(request) {
    const {id} = this.project;
    while (this.request === request && this.busy && !this.closed) {
      try {
        const progress = await api.progress(id);
        if (this.request !== request || !this.busy) return;
        this.busy.progress = progress.running && progress.text ? progress : null;
        this.onchange?.('busy');
      } catch {
        // the seconds are shown anyway
      }
      await new Promise((resolve) => { setTimeout(resolve, 500); });
    }
  }

  // needed: somebody else waits for the same stitches, so the server has to go on
  close({needed = false} = {}) {
    if (this.closed) return;
    this.closed = true;
    this.later.cancel();
    this.request?.abort();
    // a newer request for the project stops the work on the older one
    if (this.busy && !needed) api.stitch({...this.project, items: []}).catch(() => {});
    this.busy = null;
  }
}

export class Editor extends Session {
  constructor(project, onchange) {
    super(project, onchange);
    this.selection = new Set();
    // how large new pictures may get, see setUpPictures
    this.rooms = new Map();
    this.past = [];
    this.future = [];
    // how many thread changes projects have which were stitched already, see panel.js
    this.changes = new Map();
    this.saved = 'saved';
    this.save = debounce(() => this.saveNow(), 350);
  }

  // ------------------------------------------------------------------------------------------------- changes and undo

  // change gets a copy of the project.  Changes with the same series, one shortly after another, are one step for undo.
  change(label, change, {series = '', when = 'now', select = null} = {}) {
    const next = copy(this.project);
    if (change(next) === false) return false;
    next.name = nameAfter(this.project, next);
    if (JSON.stringify(next) === JSON.stringify(this.project)) return false;
    this.remember(label, this.project, series);
    if (select) this.selection = new Set(select);
    this.show(next, when);
    return true;
  }

  remember(label, project, series = '') {
    const last = this.past[this.past.length - 1];
    if (series && last?.series === series && Date.now() - last.time < 1500 && !this.future.length) {
      last.time = Date.now();
    } else {
      this.past.push({label, project, series, time: Date.now(), selection: [...this.selection]});
      if (this.past.length > UNDO_STEPS) this.past.shift();
    }
    this.future = [];
  }

  show(project, when) {
    const ids = new Set(project.items.map((item) => item.id));
    this.selection = new Set([...this.selection].filter((id) => ids.has(id)));
    this.saved = 'saving';
    this.save();
    this.setProject(project, when);
  }

  // Something which changes many times until the button is released: the hoop follows, stitches and undo wait for the end
  startLive(label) {
    const before = this.project;
    const selection = [...this.selection];
    return {
      before,
      update: (change) => {
        const next = copy(before);
        change(next);
        this.setProject(next, 'no');
      },
      commit: () => {
        const next = this.project;
        if (JSON.stringify(next) === JSON.stringify(before)) return;
        this.past.push({label, project: before, series: '', time: Date.now(), selection});
        if (this.past.length > UNDO_STEPS) this.past.shift();
        this.future = [];
        this.show(next, 'now');
      },
      cancel: () => {
        this.selection = new Set(selection);
        this.setProject(before, 'no');
      },
    };
  }

  undo() {
    this.travel(this.past, this.future);
  }

  redo() {
    this.travel(this.future, this.past);
  }

  travel(from, to) {
    const step = from.pop();
    if (!step) return;
    to.push({...step, project: this.project, selection: [...this.selection], series: ''});
    this.selection = new Set(step.selection);
    this.show(step.project, 'now');
  }

  // --------------------------------------------------------------------------------------------------------- saving

  // One after another, so that an older version never replaces a newer one
  saveNow() {
    this.save.cancel();
    this.saving ??= this.put().finally(() => { this.saving = null; });
    return this.saving;
  }

  async put() {
    const {project} = this;
    try {
      await api.saveProject(project);
      this.saved = this.project === project ? 'saved' : 'saving';
      if (this.saved === 'saving') this.save();
    } catch (error) {
      this.saved = 'failed';
      this.saveProblem = error.message;
      clearTimeout(this.retry);
      if (!this.givenUp) this.retry = setTimeout(() => this.saveNow(), RETRY * 1000);
    }
    this.onchange?.('saved');
  }

  // True as soon as everything is saved, false if that is not possible now
  async flush() {
    do {
      if (this.saved === 'saved') return true;
      await this.saveNow();
    } while (this.saved !== 'failed');
    return false;
  }

  // The page may be gone in a moment, so nothing can be waited for
  leave() {
    if (this.saved !== 'saved') api.saveProject(this.project, true).catch(() => {});
  }

  // giveUp: the last changes can't be saved and are not wanted any more
  close({giveUp = false} = {}) {
    this.givenUp = giveUp;
    clearTimeout(this.retry);
    if (giveUp) this.save.cancel();
    else this.flush();
    // the picture of the project is made from its stitches
    super.close({needed: true});
  }

  // ------------------------------------------------------------------------------------------------------ selection

  get selected() {
    return this.project.items.filter((item) => this.selection.has(item.id));
  }

  // What the size and the buttons in the panel are about: the selection, or the only item there is
  get targets() {
    const {selected} = this;
    return selected.length ? selected : this.project.items.filter((item) => !item.hidden);
  }

  select(ids) {
    this.selection = new Set(ids);
    this.onchange?.('selection');
  }

  toggle(id) {
    const next = new Set(this.selection);
    if (!next.delete(id)) next.add(id);
    this.select(next);
  }

  // --------------------------------------------------------------------------------------------------- what items can do

  edit(label, items, change, options) {
    const ids = new Set(items.map((item) => item.id));
    return this.change(label, (project) => project.items.filter((item) => ids.has(item.id)).forEach(change), options);
  }

  addItems(items, label, {prepare = null, ...options} = {}) {
    return this.change(label, (project) => {
      prepare?.(project);
      project.items.push(...items);
    }, {...options, select: items.map((item) => item.id)});
  }

  // The settings of a new picture are not finished yet: they are saved, but there is nothing to undo and nobody needs its stitches
  keep(id, values) {
    const next = copy(this.project);
    Object.assign(next.items.find((item) => item.id === id), values);
    this.show(next, 'no');
  }

  // Somebody has changed her mind about something which was added by the last step
  takeBack(id) {
    const {project: before} = this.past[this.past.length - 1];
    const next = copy(this.project);
    next.items.splice(next.items.findIndex((item) => item.id === id), 1);
    next.name = nameAfter(this.project, next);
    const nothingLeft = next.items.length === before.items.length;
    if (nothingLeft) this.past.pop();
    this.show(nothingLeft ? before : next, 'no');
  }

  editText(id, values) {
    this.change('Edit text', (project) => {
      Object.assign(project.items.find((entry) => entry.id === id), values);
    });
  }

  copies(items, offset = 0) {
    return items.map((item) => {
      const twin = {...copy(item), id: newId(), x: item.x + offset, y: item.y + offset};
      this.scene.alias(twin.id, item.id);
      return twin;
    });
  }

  duplicate(items = this.selected) {
    if (items.length) this.addItems(this.copies(items, 6), 'Duplicate');
  }

  remove(items = this.selected) {
    const ids = new Set(items.map((item) => item.id));
    if (ids.size) this.change('Delete', (project) => { project.items = project.items.filter((item) => !ids.has(item.id)); });
  }

  hide(items, hidden) {
    this.edit(hidden ? 'Hide' : 'Show', items, (item) => { item.hidden = hidden; });
  }

  rename(item, name) {
    this.edit('Rename', [item], (target) => { target.name = shorten(name.trim(), 80); });
  }

  nudge(dx, dy) {
    this.edit('Move', this.selected, (item) => {
      item.x = round(item.x + dx);
      item.y = round(item.y + dy);
    }, {series: `nudge ${[...this.selection].join()}`, when: 'later'});
  }

  // Positions as they are in the list of items: the first one is stitched first and lies below
  move(id, position) {
    this.change('Reorder', (project) => {
      const from = project.items.findIndex((item) => item.id === id);
      const [item] = project.items.splice(from, 1);
      project.items.splice(clamp(position, 0, project.items.length), 0, item);
    });
  }

  // steps: 1 is one place up in the list, -Infinity is below everything.  Several items stay in their order.
  restack(items, steps) {
    const ids = new Set(items.map((item) => item.id));
    if (!ids.size) return;
    this.change('Reorder', (project) => {
      const all = steps > 0 ? [...project.items].reverse() : [...project.items];
      let end = 0;
      all.slice().forEach((item) => {
        if (!ids.has(item.id)) return;
        const from = all.indexOf(item);
        all.splice(from, 1);
        all.splice(Math.max(end, from - Math.abs(steps)), 0, item);
        end++;
      });
      project.items = steps > 0 ? all.reverse() : all;
    });
  }

  resize(items, factor, label = 'Resize', options = {}) {
    if (!items.length || !(factor > 0)) return;
    const [x, y] = this.scene.around(items).center;
    const ids = new Set(items.map((item) => item.id));
    this.change(label, (project) => {
      for (const item of project.items) if (ids.has(item.id)) this.scale(item, factor, x, y);
    }, options);
  }

  // A resize which was only almost right.  Undo takes both steps back, because this one isn't remembered.
  correct(items, factor) {
    const next = copy(this.project);
    const [x, y] = this.scene.around(items).center;
    const ids = new Set(items.map((item) => item.id));
    for (const item of next.items) if (ids.has(item.id)) this.scale(item, factor, x, y);
    this.show(next, 'now');
  }

  // Around the point x, y
  scale(item, factor, x, y) {
    const info = this.scene.known.get(item.id)?.info || this.scene.preview.items[item.id];
    const sized = (size) => round(clamp(size * factor, app.info.min_size, app.info.max_size));
    if (item.type === 'text') item.settings.height = sized(textSettings(item).height);
    else item.width = sized(item.width || info?.natural_width || info?.width || this.scene.hints.get(item.id)?.width || 100);
    item.x = round(x + (item.x - x) * factor);
    item.y = round(y + (item.y - y) * factor);
  }

  turn(items, degrees, label = 'Turn') {
    if (!items.length) return;
    const [x, y] = this.scene.around(items).center;
    this.edit(label, items, (item) => turnItem(item, degrees, x, y));
  }

  flip(items) {
    if (!items.length) return;
    const {center: [x]} = this.scene.around(items);
    this.edit('Flip', items, (item) => {
      item.mirrored = !item.mirrored;
      item.rotation = (360 - item.rotation) % 360;
      item.x = round(2 * x - item.x);
    });
  }

  center(items, horizontally = true, vertically = true) {
    if (!items.length) return;
    const [x, y] = this.scene.around(items).center;
    this.edit('Center', items, (item) => {
      if (horizontally) item.x = round(item.x - x);
      if (vertically) item.y = round(item.y - y);
    });
  }

  fitHoop(items) {
    const around = this.scene.around(items);
    if (!around) return;
    const {hoop} = this.project;
    const factor = 0.96 * Math.min(hoop.width / around.width, hoop.height / around.height);
    const [x, y] = around.center;
    this.edit('Fit the hoop', items, (item) => {
      this.scale(item, factor, x, y);
      item.x = round(item.x - x);
      item.y = round(item.y - y);
    });
  }

  fix(check) {
    this.change(check.fix.label, (project) => {
      for (const {item: id, key, value} of check.fix.changes) {
        let target = id ? project.items.find((item) => item.id === id) : project;
        if (!target) continue;
        const path = key.split('.');
        for (const step of path.slice(0, -1)) target = target[step] ??= {};
        target[path[path.length - 1]] = value;
      }
    });
  }
}

export function turnItem(item, degrees, x, y) {
  const angle = degrees * Math.PI / 180;
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  const [dx, dy] = [item.x - x, item.y - y];
  item.rotation = round(((item.rotation + degrees) % 360 + 360) % 360, 1);
  item.x = round(x + cos * dx - sin * dy);
  item.y = round(y + sin * dx + cos * dy);
}
