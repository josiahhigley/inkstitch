// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Names and monograms

import {api} from './api.js';
import {classes, h} from './dom.js';
import {fabricImage} from './fabric.js';
import {startProject} from './flow.js';
import {icon} from './icons.js';
import {bestArea, factorFor, freeAreas, overlap, placeIn} from './place.js';
import {newItem, newProject, Session, textSettings} from './session.js';
import {sessionCanvas} from './snapshot.js';
import {app, fabricOf, said, setSetting, threadOf, unit} from './state.js';
import {ThreadPicker, resetPicker} from './threadpicker.js';
import {Button, closeDialog, openDialog, openPopover, Segmented, SewingLine, Slider, toast} from './ui.js';
import {clamp, copy, debounce, inches, inUnit, newId, round, shorten, sizeText} from './util.js';

const STYLE_NAMES = {
  script: 'Script', block: 'Block', bold: 'Bold', serif: 'Serif', fun: 'Fun', small: 'Small', monogram: 'Monogram', outline: 'Outline', kids: 'Kids', classic: 'Classic',
  multicolor: 'Colorful', line: 'Fine lines', vintage: 'Vintage', 'cross-stitch': 'Cross stitch',
};
// Whose letters are shown from left to right, and what they are called
const MONOGRAMS = {
  classic: {name: 'Big last name in the middle', roles: ['first', 'last', 'middle'], labels: ['First name', 'Last name', 'Middle name'], middle: true},
  same: {name: 'Three letters, same size', roles: ['first', 'middle', 'last'], labels: ['First name', 'Middle name', 'Last name']},
  single: {name: 'One letter', roles: ['last'], labels: ['Letter']},
  pair: {name: 'Two letters with &', roles: ['first', 'last'], labels: ['First', 'Second']},
  circle: {name: 'Three letters in a circle', roles: ['first', 'last', 'middle'], labels: ['First name', 'Last name', 'Middle name'], middle: true, own: true},
};
const FRAMES = {none: 'No frame', circle: 'Circle', double: 'Double circle', diamond: 'Diamond', laurel: 'Laurel wreath', scallop: 'Scalloped circle'};
// The color of every frame, see FRAME_COLOR in lettering.py
const FRAME_COLOR = '#000001';
// The letters of the circle are not in the list of fonts
const CIRCLE_SIZE = {min: 25, max: 120, size: 50};
// Like in lettering.py: the letters next to the big one, compared to it, and the height which is readable on every fabric
const SIDE_LETTERS = 0.66;
const BIG_LETTERS = 30;
// A monogram with a big letter is about so many times as wide as it is high
const CLASSIC_WIDTH = 2.5;
// For fonts which are made of single lines.  The thick line is what makes them easy to see, so it is the one to start with.
const LINES = [['thin', 'Thin'], ['bold', 'Hand-stitched']];
const usualLine = () => app.settings.line || 'bold';
let draft = null;

export async function loadFonts() {
  if (app.fonts) return;
  try {
    app.fonts = (await api.fonts()).fonts;
    app.update();
  } catch (error) {
    toast(error.message, {kind: 'problem'});
  }
}

export function openLettering({item = null, at = null} = {}) {
  loadFonts();
  const isNew = !item;
  const start = item ? copy(item) : newItem('text', {settings: {text: '', font: app.settings.font || '', height: 20, letter_spacing: 0, curve: 'straight', monogram: 'none', small_letters: Boolean(app.settings.small_letters), line: usualLine()}});
  const base = app.editor?.project || newProject(app.settings.defaults);
  const settings = textSettings(start);
  start.settings = settings;
  const project = {...copy(base), id: `text-${newId()}`, share_threads: 'exact', items: [{...start, x: 0, y: 0, rotation: 0, mirrored: false, hidden: false}]};
  const monogram = settings.monogram !== 'none';
  const letters = {first: '', middle: '', last: ''};
  if (monogram) MONOGRAMS[settings.monogram]?.roles.forEach((role, index) => { letters[role] = [...settings.text][index]?.trim().toUpperCase() || ''; });
  const {[FRAME_COLOR]: frameThread = null, ...letterThreads} = start.colors || {};
  draft = {
    // what was chosen on purpose
    height: item ? settings.height : 0, line: '', fonts: {},
    isNew, at, original: item, filter: 'all', search: '', sample: settings.text, waiting: false,
    // threads in the order of the colors of the font, so they stay when another font is chosen
    threads: Object.values(letterThreads).filter(Boolean),
    // null: the same as the letters
    frameThread: frameThread === Object.values(letterThreads)[0] ? null : frameThread,
    mode: monogram ? 'monogram' : 'name', letters,
    session: new Session(project, (kind) => {
      if (kind === 'preview') paintThreads();
      app.update();
      // letters and frame are kept apart, so that each of them can get another thread at once
    }, {colors: {[FRAME_COLOR]: FRAME_COLOR}}),
  };
  if (isNew && app.settings.text_thread) draft.threads = [app.settings.text_thread];
  const font = isNew && fontOf(settings.font);
  // a thick line has another size which looks good
  if (font) letter().settings.height = heightFor(font.bold ? withLine(font, settings.line) : {...font, size: settings.height});
  if (settings.text) draft.session.stitch();
  openDialog({label: isNew ? 'Add a name or monogram' : 'Edit the text', class: 'lettering', stays: true, content: Lettering, onClose: () => {
    draft?.session.close();
    draft = null;
    waitingImages.clear();
  }});
}

const letter = () => draft.session.project.items[0];
const fontOf = (id) => app.fonts?.find((font) => font.id === id);
// A thick line needs other sizes
const withLine = (font, line) => (line === 'bold' && font?.bold ? {...font, ...font.bold} : font);

// The line for fonts of single lines: the one of this text, or the one which was used last as long as the text has another kind of font
function chosenLine() {
  const {font, line} = textSettings(letter());
  return draft.line || (fontOf(font)?.bold ? line : usualLine());
}

const hasSmallLetters = ({font, monogram}) => !fontOf(font)?.capitals_only && !MONOGRAMS[monogram]?.own;

// The letters of a monogram in the order in which they are shown, as they will be stitched
function lettersOf(settings) {
  const isSmall = settings.small_letters && hasSmallLetters(settings);
  return (MONOGRAMS[settings.monogram] || MONOGRAMS.classic).roles.map((role) => (isSmall ? draft.letters[role].toLowerCase() : draft.letters[role]));
}

// Some letters are in no font, for example Russian ones
const hasNothing = () => draft.session.current && !draft.session.preview.blocks.length;

// Browsers only have six connections, so the samples must not take all of them: the stitches are more important
const waitingImages = new Set();
let loading = 0;
let watcher = null;

function loadImages() {
  for (const image of waitingImages) {
    if (loading >= 3) return;
    waitingImages.delete(image);
    if (!image.isConnected) continue;
    loading++;
    const done = () => {
      loading--;
      loadImages();
    };
    image.addEventListener('load', done, {once: true});
    image.addEventListener('error', done, {once: true});
    image.src = image.dataset.source;
  }
}

function watchImage(image) {
  if (!image) return;
  watcher ??= new IntersectionObserver((entries) => {
    for (const {target, isIntersecting} of entries) {
      if (target.src) watcher.unobserve(target);
      else if (isIntersecting) waitingImages.add(target);
      else waitingImages.delete(target);
    }
    loadImages();
  }, {rootMargin: '160px'});
  watcher.observe(image);
}

const showSamples = debounce(() => {
  if (!draft) return;
  draft.sample = textSettings(letter()).text;
  app.update();
}, 350);

function set(values, when = 'later') {
  const project = copy(draft.session.project);
  const {settings} = project.items[0];
  const {text} = settings;
  Object.assign(settings, values);
  if (draft.mode === 'monogram') settings.text = lettersOf(settings).join('');
  draft.session.setProject(project, when);
  if (settings.text !== text) showSamples();
}

// The original colors, the one of the frame comes last
function sourcesOf(info) {
  const colors = info?.colors || [];
  return [...colors.filter((source) => source !== FRAME_COLOR), ...colors.filter((source) => source === FRAME_COLOR)];
}

const chosenThread = (source, index) => (source === FRAME_COLOR ? draft.frameThread || draft.threads[0] : draft.threads[index]);

// Give the colors of the font the threads which have been chosen
function paintThreads() {
  const {session} = draft;
  const colors = {};
  sourcesOf(session.preview?.items[letter().id]).forEach((source, index) => {
    const thread = chosenThread(source, index);
    if (thread) colors[source] = thread;
  });
  const project = copy(session.project);
  project.items[0].colors = colors;
  session.project = project;
  session.scene.sync(project);
}

// Another font can have other colors, then a note goes on with the thread in the same place
function keptNotes({id, notes = {}}) {
  const [before, now] = [app.editor, draft.session].map(({preview}) => sourcesOf(preview?.items[id]).filter((source) => source !== FRAME_COLOR));
  const places = Object.entries(notes).map(([source, note]) => [now[before.indexOf(source)], source, note]);
  // the ones whose thread is gone come first, so they never replace another one
  places.sort(([a], [b]) => Boolean(a) - Boolean(b));
  return Object.fromEntries(places.map(([place, source, note]) => [place || source, note]));
}

// The smallest height which the checks don't call very small.  smallest_height in lettering.py has the same rule.
function readableHeight({min}, monogram, {fabric, hoop}) {
  const isClassic = monogram === 'classic';
  const onCotton = min / (isClassic ? SIDE_LETTERS : 1);
  const [here, cotton] = [fabric, 'cotton'].map((id) => fabricOf({fabric: id}).min_letter_height);
  const height = Math.round(Math.max(onCotton, Math.min(onCotton * here / cotton, BIG_LETTERS)));
  // some fonts are made for one very big letter: three of them which are too large for the hoop are worse than small ones
  return isClassic && height * CLASSIC_WIDTH > Math.max(hoop.width, hoop.height) ? min : height;
}

// The height is the best one for the font which is easy to read, until another one was chosen
function heightFor(font, monogram = textSettings(letter()).monogram) {
  const readable = readableHeight(font, monogram, draft.session.project);
  return clamp(draft.height || Math.max(font.size || textSettings(letter()).height, readable), font.min, Math.max(font.max, readable));
}

function useFont(font) {
  draft.fonts[draft.mode] = font.id;
  draft.line = chosenLine();
  set({font: font.id, height: heightFor(withLine(font, draft.line)), ...(font.bold && {line: draft.line})}, 'now');
}

function changeLine(line) {
  const {font, height} = textSettings(letter());
  draft.line = line;
  // the height which was chosen comes back with the line it was chosen for
  set({line, height: heightFor({...withLine(fontOf(font), line), size: height})}, 'now');
}

async function finish() {
  const {session, isNew, at, original} = draft;
  if (!textSettings(letter()).text.trim()) return;
  draft.waiting = true;
  app.update();
  session.later.now();
  waitingImages.clear();
  while (draft?.session === session && (session.busy || !session.preview) && !session.problem) await new Promise((resolve) => { setTimeout(resolve, 50); });
  if (!draft || draft.session !== session) return;
  if (hasNothing()) {
    draft.waiting = false;
    app.update();
    return;
  }
  paintThreads();
  const {settings, colors, id} = letter();
  setSetting('font', settings.font);
  if (fontOf(settings.font)?.bold) setSetting('line', textSettings(letter()).line);
  // the next tag often gets the same kind of monogram
  if (draft.mode === 'monogram') {
    setSetting('monogram', settings.monogram);
    setSetting('small_letters', Boolean(settings.small_letters));
  }
  setSetting('text_thread', draft.threads[0] || null);
  const notes = isNew ? {} : keptNotes(original);
  const known = session.problem ? null : session.scene.known.get(id);
  closeDialog();
  if (isNew && !app.editor) startProject();
  if (known) app.editor.scene.known.set(id, known);
  if (isNew) {
    const {editor} = app;
    const item = copy(session.project.items[0]);
    if (at) [item.x, item.y] = at;
    else findPlace(editor, item);
    editor.addItems([item], `Add “${settings.text}”`);
    app.stage.setTool('select');
    openHoop();
  } else {
    app.editor.editText(original.id, {settings, colors, notes});
  }
}

let openHoop = () => {};
export function onLetteringDone(action) {
  openHoop = action;
}

// Below what is there already or beside it, and a little smaller if there is not enough room.  Never in the middle of a picture.
function findPlace(editor, item) {
  const {hoop} = editor.project;
  const there = editor.scene.around(editor.project.items.filter((entry) => !entry.hidden));
  if (!there) return;
  const box = editor.scene.around([item]);
  const room = bestArea(freeAreas(hoop, there), box);
  const factor = room ? factorFor(box, room) : 0;
  const {height, font, line, monogram} = item.settings;
  const sizes = MONOGRAMS[monogram]?.own ? CIRCLE_SIZE : withLine(fontOf(font), line);
  // the letters at the sides of a monogram are smaller, so it can't get as small as a name
  const readable = sizes && monogram !== 'none' ? readableHeight(sizes, monogram, editor.project) : sizes?.min || 0;
  const smallest = Math.max(readable, fabricOf(editor.project).min_letter_height, height / 2);
  if (factor < 1 && height * factor < smallest) {
    // at least at the edge of the hoop
    const [area] = freeAreas(hoop, null);
    const names = editor.project.items.filter((entry) => !entry.hidden && entry.type === 'text').map((entry) => editor.scene.around([entry]));
    const [across, down] = [box.width / 2, box.height / 2];
    const isFree = ({x, y}) => !names.some((name) => overlap(name, {left: x - across, right: x + across, top: y - down, bottom: y + down}));
    const places = [area.bottom, area.top].map((edge) => placeIn(area, box, [0, edge]));
    Object.assign(item, places.find(isFree) || places[0]);
    return;
  }
  if (factor < 1) {
    item.settings.height = Math.floor(height * factor * 10) / 10;
    toast('The letters are smaller now, so that they fit beside the rest.', {id: 'smaller'});
  }
  const {x, y} = placeIn(room, {width: box.width * factor, height: box.height * factor});
  Object.assign(item, {x: round(x - box.center[0] * factor, 1), y: round(y - box.center[1] * factor, 1)});
}

// --------------------------------------------------------------------------------------------------------- the dialog

function Lettering() {
  const {session, mode, isNew} = draft;
  const settings = textSettings(letter());
  const fonts = app.fonts || [];
  if (fonts.length && !fonts.some((font) => font.id === settings.font)) {
    settings.font = letter().settings.font = fonts[0].id;
    settings.height = letter().settings.height = heightFor(fonts[0]);
  }
  const own = mode === 'monogram' && MONOGRAMS[settings.monogram]?.own;
  const font = own ? CIRCLE_SIZE : withLine(fontOf(settings.font), settings.line);
  // on a towel some letters have to be higher than usual
  const highest = font && Math.max(font.max, readableHeight(font, settings.monogram, session.project));
  const info = session.preview?.items[letter().id];
  const size = info && session.preview.blocks.length && settings.text.trim() ? session.scene.box(letter()) : null;
  const {hoop} = session.project;
  const tooLarge = size && (Math.max(size.width, size.height) > Math.max(hoop.width, hoop.height) || Math.min(size.width, size.height) > Math.min(hoop.width, hoop.height));

  return [
    h('header', {class: 'dialog-head'}, h('h2', null, isNew ? 'Add a name or monogram' : 'Edit the text')),
    h('div', {class: 'lettering-body'},
      h('div', {class: 'lettering-form'},
        Segmented({label: 'Kind', value: mode, options: [['name', 'Name'], ['monogram', 'Monogram']], onChange: changeMode}),
        mode === 'name' ? NameInput(settings) : MonogramInput(settings),
        font?.bold && h('div', {class: 'row'}, h('span', null, 'Stitches'), Segmented({label: 'Stitches', value: settings.line, compact: true, options: LINES, onChange: changeLine})),
        Slider({
          label: 'Letter height', value: settings.height, min: font?.min || 5, max: highest || 60, step: 0.5, text: unit() === 'mm' ? `${settings.height} mm` : `${inches(settings.height)} in`,
          onInput: (height) => { draft.height = height; set({height}, 'no'); }, onChange: (height) => set({height}, 'now'),
        }),
        mode === 'name' && h('div', {class: 'row stacked'}, h('span', null, 'Shape'), Segmented({
          label: 'Shape', value: settings.curve, options: [['straight', 'Straight', 'straight'], ['arch', 'Arch', 'arch'], ['valley', 'Valley', 'valley']], onChange: (curve) => set({curve}, 'now'),
        }), settings.curve !== 'straight' && Slider({
          label: 'Bend', value: settings.curve_amount, min: 0.1, max: 1, step: 0.1, ends: ['A little', 'Half a circle'], onInput: (value) => set({curve_amount: value}, 'later'),
        })),
        mode === 'name' && settings.text.trim().includes('\n') && h('div', {class: 'row'}, h('span', null, 'Lines'), Segmented({
          label: 'Lines', value: settings.align, compact: true, options: [['left', 'Left', 'alignLeft'], ['center', 'Center', 'alignCenter'], ['right', 'Right', 'alignRight']], onChange: (align) => set({align}, 'now'),
        })),
        mode === 'name' && Slider({
          label: 'Space between letters', value: settings.letter_spacing, min: -2, max: 6, step: 0.5, text: settings.letter_spacing ? `${settings.letter_spacing > 0 ? '+' : '−'}${inUnit(Math.abs(settings.letter_spacing), unit())} ${unit()}` : 'Normal',
          onInput: (value) => set({letter_spacing: value}, 'later'),
        }),
        ThreadButtons(info)),
      h('div', {class: 'lettering-view'},
        h('div', {class: 'lettering-preview', style: {'--fabric': fabricImage(session.project.fabric, session.project.fabric_color, 160)}},
          settings.text.trim() ? h(...sessionCanvas(session, {key: 'picture', class: classes(!info && 'empty')})) : h('p', null, 'Your text appears here in stitches'),
          session.busy && Date.now() - session.busy.since > 400 && SewingLine(),
          session.problem && h('p', {class: 'problem'}, session.problem),
          size && h('span', {class: classes('preview-size', tooLarge && 'warn')}, tooLarge ? `${sizeText(size.width, size.height, unit())}: too big for the hoop` : sizeText(size.width, size.height, unit()))),
        own ? h('p', {class: 'own-letters'}, 'This monogram has its own letters, so there is no font to choose.') : FontList(fonts, settings))),
    h('footer', {class: 'dialog-buttons'},
      (info?.notes?.[0] || font?.note) && h('p', {class: 'foot-note'}, said(info?.notes?.[0] || font.note)), h('span', {class: 'spacer'}),
      Button({label: 'Cancel', onClick: closeDialog}),
      Button({label: draft.waiting ? 'One moment…' : isNew ? 'Add to the hoop' : 'Done', kind: 'primary', disabled: !settings.text.trim() || draft.waiting || hasNothing(), onClick: finish})),
  ];
}

function changeMode(mode) {
  const {letters} = draft;
  const current = textSettings(letter()).font;
  draft.fonts[draft.mode] = current;
  draft.mode = mode;
  // most fonts for names don't look good as a monogram, the other ones stay
  const wanted = draft.fonts[mode] || ((mode === 'name' || fontOf(current)?.monogram) && fontOf(current)?.id);
  const font = app.fonts?.find((entry) => (wanted ? entry.id === wanted : mode === 'name' || entry.monogram));
  if (font) {
    draft.line = chosenLine();
    Object.assign(letter().settings, {font: font.id, height: heightFor(withLine(font, draft.line), 'none'), ...(font.bold && {line: draft.line})});
  }
  draft.filter = mode === 'monogram' && app.fonts?.some((font) => font.monogram) ? 'monogram' : 'all';
  if (mode === 'monogram') {
    const {text} = textSettings(letter());
    draft.name = text;
    if (!Object.values(letters).some(Boolean) && text.trim()) {
      const words = text.trim().toUpperCase().split(/[^\p{L}\p{N}]+/u).filter(Boolean).map((word) => [...word][0]);
      letters.first = words[0] || '';
      if (words.length > 1) letters.last = words[words.length - 1];
      if (words.length > 2) [, letters.middle] = words;
    }
    changeMonogram(MONOGRAMS[app.settings.monogram] ? app.settings.monogram : 'classic');
  } else set({text: draft.name ?? textSettings(letter()).text, monogram: 'none', frame: 'none'}, 'now');
  app.update();
  focusText();
}

// Whoever has just clicked wants to type now.  People who move around with the keyboard stay where they are.
function focusText() {
  if (document.documentElement.classList.contains('by-keys')) return;
  requestAnimationFrame(() => {
    const inputs = [...document.querySelectorAll('.lettering textarea, .monogram input')];
    (inputs.find((input) => !input.value) || inputs[0])?.focus();
  });
}

function changeMonogram(kind) {
  const {letters} = draft;
  // one big letter: whatever there is
  if (kind === 'single') letters.last ||= letters.first;
  const {font, line} = textSettings(letter());
  const height = heightFor(MONOGRAMS[kind].own ? CIRCLE_SIZE : withLine(fontOf(font), line) || CIRCLE_SIZE, kind);
  set({monogram: kind, curve: 'straight', letter_spacing: 0, height}, 'now');
}

function NameInput(settings) {
  return h('label', {class: 'field big', key: 'name'}, h('span', null, 'Text'),
    h('textarea', {
      // a line which is too long moves sideways: two lines would look as if they were stitched like that
      wrap: 'off', rows: Math.min(3, settings.text.split('\n').length), value: settings.text, placeholder: 'Emma', 'data-first': true, spellcheck: 'false', autocomplete: 'off', maxlength: 60,
      onInput: (event) => { event.target.dataset.typing = '1'; set({text: event.target.value}); },
      onKeydown: (event) => {
        if (event.key === 'Enter' && !event.shiftKey && !event.altKey) {
          event.preventDefault();
          finish();
        }
      },
    }), h('small', null, 'Shift-Return starts a second line'));
}

function MonogramInput(settings) {
  const kind = MONOGRAMS[settings.monogram] || MONOGRAMS.classic;
  const {letters} = draft;
  const type = (role, index) => (event) => {
    const value = [...event.target.value].pop()?.toUpperCase().trim() || '';
    letters[role] = value;
    event.target.value = lettersOf(settings)[index];
    set({});
    if (value) event.target.closest('.monogram').querySelectorAll('input')[index + 1]?.select();
  };
  const shown = lettersOf(settings);
  const inputs = kind.roles.map((role, index) => h('label', {key: `${role} ${index}`, class: classes('monogram-letter', kind.middle && index === 1 && 'middle')},
    h('input', {
      type: 'text', value: shown[index], 'data-first': index === 0 ? true : undefined, autocomplete: 'off', spellcheck: 'false', onInput: type(role, index),
      onKeydown: (event) => event.key === 'Enter' && finish(), onFocus: (event) => event.target.select(),
    }), h('span', null, kind.labels[index])));
  return h('div', {class: 'monogram-form', key: 'monogram'},
    h('div', {class: 'monograms', role: 'radiogroup', 'aria-label': 'Monogram', onKeydown: arrowKeys}, Object.entries(MONOGRAMS).map(([id, {name}]) => h('button', {
      type: 'button', key: id, role: 'radio', title: name, 'aria-label': name, 'aria-checked': String(id === settings.monogram), tabindex: id === settings.monogram ? 0 : -1, onClick: () => { changeMonogram(id); focusText(); },
    }, MonogramPicture(id)))),
    h('div', {class: classes('monogram', `letters-${kind.roles.length}`)}, settings.monogram === 'pair' ? [inputs[0], h('b', {key: 'and'}, '&'), inputs[1]] : inputs),
    hasSmallLetters(settings) && h('div', {class: 'row'}, h('span', null, 'Letters'), Segmented({
      label: 'Letters', value: settings.small_letters ? 'small' : 'capital', compact: true, options: [['capital', 'ABC'], ['small', 'abc']], onChange: (size) => set({small_letters: size === 'small'}, 'now'),
    })),
    h('div', {class: 'row stacked'}, h('span', null, 'Frame'), h('div', {class: 'frames', role: 'radiogroup', 'aria-label': 'Frame', onKeydown: arrowKeys}, Object.entries(FRAMES).map(([id, name]) => h('button', {
      type: 'button', key: id, role: 'radio', title: name, 'aria-label': name, 'aria-checked': String(id === settings.frame), tabindex: id === settings.frame ? 0 : -1, onClick: () => set({frame: id}, 'now'),
    }, FramePicture(id))))));
}

function MonogramPicture(kind) {
  const text = (value, x, size, y = 20 + size * 0.35) => h('text', {x, y, 'font-size': size, 'text-anchor': 'middle'}, value);
  const parts = {
    classic: () => [text('A', 9, 15), text('B', 24, 26), text('C', 39, 15)],
    same: () => [text('A', 9, 19), text('B', 24, 19), text('C', 39, 19)],
    single: () => [text('A', 24, 28)],
    pair: () => [text('A', 11, 20), text('&', 24.5, 12), text('B', 38, 20)],
    circle: () => [h('path', {d: 'M18 6.5v27C10.5 31.5 7 26 7 20s3.5-11.5 11-13.5zM20.5 6h7v28h-7zM30 6.5C37.5 8.5 41 14 41 20s-3.5 11.5-11 13.5z'})],
  }[kind]();
  return h('svg', {viewBox: '0 0 48 40', 'aria-hidden': 'true'}, parts);
}

function FramePicture(kind) {
  const circle = (r) => h('circle', {cx: 16, cy: 16, r});
  const around = (count, make) => Array.from({length: count}, (_, index) => make(index * 2 * Math.PI / count));
  const parts = {
    none: () => [h('path', {d: 'M9 23 23 9'})],
    circle: () => [circle(11.5)],
    double: () => [circle(12.5), circle(9.5)],
    diamond: () => [h('path', {d: 'M16 3.5 28.5 16 16 28.5 3.5 16z'})],
    laurel: () => around(14, (angle) => h('ellipse', {
      cx: 16 + 11 * Math.sin(angle), cy: 16 - 11 * Math.cos(angle), rx: 1.3, ry: 3, transform: `rotate(${angle * 180 / Math.PI + (angle > Math.PI ? 60 : -60)} ${16 + 11 * Math.sin(angle)} ${16 - 11 * Math.cos(angle)})`,
    })).slice(1),
    scallop: () => [circle(9), ...around(12, (angle) => {
      const [x, y] = [16 + 10.5 * Math.sin(angle), 16 - 10.5 * Math.cos(angle)];
      const [x2, y2] = [16 + 10.5 * Math.sin(angle + Math.PI / 6), 16 - 10.5 * Math.cos(angle + Math.PI / 6)];
      return h('path', {d: `M${x} ${y}A2.8 2.8 0 0 1 ${x2} ${y2}`});
    })],
  }[kind]();
  return h('svg', {viewBox: '0 0 32 32', 'aria-hidden': 'true'}, parts);
}

function arrowKeys(event) {
  const buttons = [...event.currentTarget.querySelectorAll('button')];
  const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[event.key];
  if (!step) return;
  event.preventDefault();
  const next = buttons[(buttons.indexOf(document.activeElement) + step + buttons.length) % buttons.length];
  next.focus();
  next.click();
}

function ThreadButtons(info) {
  const sources = info?.colors?.length ? sourcesOf(info) : [null];
  const count = Math.min(sources.length, 8);
  const framed = sources.includes(FRAME_COLOR);
  return h('div', {class: 'row'}, h('span', null, count > 1 ? 'Threads' : 'Thread'), h('div', {class: 'thread-row'}, sources.slice(0, count).map((source, index) => {
    const isFrame = source === FRAME_COLOR;
    const color = chosenThread(source, index) || (!isFrame && source) || '#000000';
    const name = threadOf(color)?.name;
    const part = isFrame ? 'Frame' : framed ? 'Letters' : 'Thread';
    const text = count === 1 ? name || 'As in the font' : framed && count === 2 && part;
    return h('button', {
      type: 'button', key: isFrame ? 'frame' : index, class: classes('thread-button', text && 'named'), title: name, 'aria-label': `${part}: ${name || color}`,
      onClick: (event) => {
        resetPicker();
        openPopover({anchor: event.currentTarget, side: 'right', label: 'Thread', width: 292, content: () => ThreadPicker({
          title: 'Thread', current: color, inUse: usedThreads(), onPick: (picked) => {
            sources.forEach((other, position) => { if (other !== FRAME_COLOR) draft.threads[position] ??= other || undefined; });
            if (isFrame) draft.frameThread = picked;
            else draft.threads[index] = picked;
            paintThreads();
            app.update();
          },
        })});
      },
    }, h('span', {class: 'thread-dot', style: {'--thread': color}}), text && h('span', null, text), count === 1 && icon('chevronDown', 14));
  })));
}

function usedThreads() {
  return [...new Set((app.editor?.preview?.blocks || []).map((block) => block.color))];
}

function FontList(fonts, settings) {
  const styles = [...new Set(fonts.flatMap((font) => font.styles || []))].filter((style) => style !== 'monogram');
  const chips = [['all', 'All'], ...(fonts.some((font) => font.monogram) ? [['monogram', 'Monogram']] : []), ...styles.map((style) => [style, STYLE_NAMES[style] || style[0].toUpperCase() + style.slice(1)])];
  const text = shorten(draft.sample.split('\n')[0].trim() || (draft.mode === 'name' ? 'Emma' : settings.small_letters ? 'abc' : 'ABC'), 18);
  const line = chosenLine();
  const words = draft.search.trim().toLowerCase();
  const shown = fonts.filter((font) => (draft.filter === 'all' || (draft.filter === 'monogram' ? font.monogram : font.styles?.includes(draft.filter))) && font.name.toLowerCase().includes(words));
  const range = (font) => (unit() === 'mm' ? `${Math.round(font.min)}–${Math.round(font.max)} mm` : `${inches(font.min)}–${inches(font.max)} in`);
  return [
    h('div', {class: 'font-filter'},
      h('div', {class: 'chips', role: 'radiogroup', 'aria-label': 'Kind of font'}, chips.map(([id, name]) => h('button', {
        type: 'button', key: id, role: 'radio', 'aria-checked': String(draft.filter === id), onClick: () => { draft.filter = id; app.update(); },
      }, name))),
      h('label', {class: 'search'}, icon('search', 16), h('input', {
        type: 'search', placeholder: 'Font', 'aria-label': 'Search fonts', value: draft.search, onInput: (event) => { draft.search = event.target.value; app.update(); },
      }))),
    h('div', {class: 'fonts', role: 'radiogroup', 'aria-label': 'Fonts', onKeydown: fontKeys},
      !fonts.length && h('p', {class: 'nothing'}, 'Loading the fonts…'),
      fonts.length > 0 && !shown.length && h('p', {class: 'nothing'}, 'No font like this'),
      shown.map((font) => h('button', {
        type: 'button', key: font.id, role: 'radio', class: 'font', 'aria-checked': String(font.id === settings.font), 'aria-label': `${font.name}, ${range(withLine(font, line))}`,
        tabindex: font.id === settings.font || (font === shown[0] && !shown.some((other) => other.id === settings.font)) ? 0 : -1,
        onClick: () => useFont(font), onDblclick: finish,
      }, h('span', {class: 'font-sample'}, h('img', {
        key: font.bold ? `${line} ${text}` : text, 'data-source': api.fontSampleUrl(font.id, text, font.bold ? line : 'thin'), ref: watchImage, alt: '', draggable: 'false', onLoad: (event) => event.target.classList.add('ready'), onError: (event) => event.target.classList.add('failed'),
      })), h('span', {class: 'font-name'}, h('b', null, font.name), h('span', null, range(withLine(font, line)))))))];
}

function fontKeys(event) {
  const cards = [...event.currentTarget.querySelectorAll('.font')];
  const index = cards.indexOf(document.activeElement);
  const columns = cards.filter((card) => card.offsetTop === cards[0].offsetTop).length;
  const step = {ArrowRight: 1, ArrowLeft: -1, ArrowDown: columns, ArrowUp: -columns}[event.key];
  if (!step || index < 0) return;
  event.preventDefault();
  const next = cards[clamp(index + step, 0, cards.length - 1)];
  next.focus();
  next.click();
}
