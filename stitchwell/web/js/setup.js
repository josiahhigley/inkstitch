// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

import {api} from './api.js';
import {BusyNote, StageBox, ZoomControls} from './canvas.js';
import {classes, h} from './dom.js';
import {cancelSetup, changePicture, cropPicture, finishSetup, isAdjusted} from './flow.js';
import {icon} from './icons.js';
import {WHOLE} from './pictures.js';
import {pictureSettings} from './session.js';
import {app, said, unit} from './state.js';
import {Button, Field, Segmented, Slider, Swatch, Switch, toast} from './ui.js';
import {clamp, copy, duration, inUnit, longDuration, MM_PER_INCH, parseLength, plural, round} from './util.js';

const STYLES = [
  ['filled', 'Filled', 'Areas of thread, best for clip art'],
  ['outline', 'Outline', 'Only the lines, soft and quick'],
  ['sketch', 'Sketch', 'Loose lines, best for photos'],
];
const GRADES = {
  good: ['checkCircle', 'This will sew well'],
  fair: ['tip', 'This will sew all right'],
  poor: ['warning', 'This will be hard to sew well'],
};
// With more threads a sketch looks like a colored drawing which isn't finished
const MOST_COLORS = {sketch: 4};
// Nobody can see what it is if a picture is narrower than this, in mm
const NARROWEST = 10;
// while a slider moves
const pending = {};

// Her own picture in this style, and until that is ready a little bird
function StylePicture(style) {
  const {styles, session} = app.setup;
  const url = styles.shown[style];
  if (!url) return h('span', {class: 'style-picture'}, Bird(style));
  return h('span', {class: classes('style-picture', styles.isOld(style) && 'old'), style: {background: session.project.fabric_color}}, h('img', {src: url, alt: '', draggable: 'false'}));
}

function Bird(style) {
  const body = 'M10 33c3-11 13-17 24-15 3-6 11-8 15-3l7 2.5-6 3c0 13-9 21-21 21-8 0-13-2-19-8.5z';
  const wing = 'M20 31c4-7 11-9 18-7-1 8-9 12-18 7z';
  if (style === 'filled') {
    return h('svg', {viewBox: '0 0 64 52', class: 'bird filled', 'aria-hidden': 'true'},
      h('defs', null, h('clipPath', {id: 'bird-body'}, h('path', {d: body})), h('clipPath', {id: 'bird-wing'}, h('path', {d: wing}))),
      h('path', {d: body, class: 'a'}),
      h('g', {'clip-path': 'url(#bird-body)', class: 'rows-a'}, Array.from({length: 26}, (_, index) => h('path', {d: `M${index * 3 - 12} 50 ${index * 3 + 14} 6`}))),
      h('path', {d: wing, class: 'b'}),
      h('g', {'clip-path': 'url(#bird-wing)', class: 'rows-b'}, Array.from({length: 16}, (_, index) => h('path', {d: `M${index * 2.2 + 10} 18 ${index * 2.2 + 14} 40`}))),
      h('path', {d: 'M27 42v5M33 42v5', class: 'line'}));
  }
  if (style === 'outline') {
    return h('svg', {viewBox: '0 0 64 52', class: 'bird outline', 'aria-hidden': 'true'},
      h('path', {d: body, class: 'line'}), h('path', {d: wing, class: 'line'}), h('path', {d: 'M27 42v5M33 42v5M45 17.5v.1', class: 'line'}));
  }
  return h('svg', {viewBox: '0 0 64 52', class: 'bird sketch', 'aria-hidden': 'true'},
    h('path', {d: 'M10 33c3-11 13-17 24-15 3-6 11-8 15-3l7 2.5-6 3M9.5 32.3c4-11 13-16 25-13.6M50 20c0 13-9 21-21 21-8 0-13-2-19-8.5M50.8 22c-1 12-9 20-21 19.8', class: 'line'}),
    h('path', {d: 'M20 31c4-7 11-9 18-7-1 8-9 12-18 7zM22 30l8-6M25 32l10-8M29 33l8-7M15 32l6-7M14 34l3-4M38 34l9-9M35 37l12-11M31 39l12-10M42 18l5-3M40 21l7-5', class: 'line thin'}),
    h('path', {d: 'M27 42v5M33 42v5', class: 'line'}));
}

// What somebody has to know about the picture in this style: how well it will sew and the one thing which matters most
function Grade({preview, info}) {
  const {grade, advice} = preview.verdict || info;
  if (!grade) return null;
  const width = advice.match(/(\d+(?:\.\d+)?) mm wide/)?.[1];
  const {quicker} = app.setup.styles;
  const text = [said(advice), quicker && `The style “${STYLES.find(([id]) => id === quicker.style)[1]}” takes about ${longDuration(quicker.minutes)}.`].filter(Boolean).join(' ');
  return h('div', {class: classes('grade', grade)}, icon(GRADES[grade][0], 20), h('div', null, h('b', null, GRADES[grade][1]), text && h('p', null, text),
    width && Button({label: said(`Make it ${width} mm wide`), small: true, onClick: () => makeWide(Number(width))})));
}

// What was typed, although the stitches are up to half a millimeter wider or narrower
let typed = null;

// wanted: mm between the outermost stitches
function makeWide(wanted) {
  const {session} = app.setup;
  const [item] = session.project.items;
  const {hoop} = session.project;
  if (wanted < NARROWEST || wanted > 2 * Math.max(hoop.width, hoop.height)) {
    toast(`${inUnit(wanted, unit())} ${unit()} is ${wanted < NARROWEST ? 'too small to stitch' : 'far too big for the hoop'}.`, {id: 'size'});
    return;
  }
  const width = round(clamp(item.width * wanted / session.scene.size([item]).width, app.info.min_size, app.info.max_size), 1);
  typed = {wanted, id: item.id, width};
  changePicture((picture) => { picture.width = width; });
}

function Size({session}) {
  const [item] = session.project.items;
  const size = session.scene.size([item]);
  const isTyped = typed?.id === item.id && typed.width === item.width && Math.abs(typed.wanted - size.width) < 0.5;
  const width = isTyped ? typed.wanted : size.width;
  return h('div', {class: 'row setup-size'}, h('span', null, 'Width'),
    Field({
      value: inUnit(width, unit()), suffix: unit(), inputmode: 'decimal', 'aria-label': `Width in ${unit() === 'mm' ? 'millimeters' : 'inches'}`,
      onCommit: (text) => { const wanted = parseLength(text, unit()); if (wanted) makeWide(wanted); },
      onStep: (step) => makeWide(width + step * (unit() === 'mm' ? 1 : MM_PER_INCH / 20)),
    }), h('span', {class: 'hint'}, `${inUnit(size.height, unit())} ${unit()} high`));
}

export function SetupScreen() {
  const {setup} = app;
  const {session} = setup;
  const [item] = session.project.items;
  const settings = {...pictureSettings(item), ...pending};
  const info = session.preview?.items[item.id];
  const removed = settings.background === 'auto' ? info?.background_removed ?? true : settings.background === 'remove';
  const colors = info ? [...new Set((session.preview.blocks || []).map((block) => block.color))] : [];
  const set = (values, options) => changePicture((target) => { target.settings = {...pictureSettings(target), ...values}; }, options);
  const slide = (name) => ({
    onInput: (value) => { pending[name] = value; app.update(); },
    onChange: (value) => { delete pending[name]; set({[name]: value}, {when: 'later'}); },
  });
  const mostColors = MOST_COLORS[settings.style] || 12;
  const count = Math.min(settings.color_count, mostColors);
  // the most important one is said below, beside the button
  const {advice} = session.preview?.verdict || info || {};
  const notes = (info?.notes || []).filter((note) => note !== advice);
  const errors = info?.errors || [];
  // the stitches which are shown may still be those for other settings
  const {current} = session;
  // nobody has to wait for the stitches
  const early = !current && session.busy && Date.now() - session.busy.since > 3000;
  const nothing = current && !session.preview.blocks.length && !errors.length;
  const failed = current && (errors.length > 0 || nothing);

  return h('main', {class: 'work setup', key: 'setup'},
    h('header', {class: 'toolbar'},
      // “Back” would sound as if the changes were kept
      Button({label: setup.isNew || isAdjusted(setup) ? 'Cancel' : 'Back', icon: 'chevronLeft', kind: 'plain', onClick: cancelSetup}),
      h('h1', null, setup.isNew ? 'How should it look in thread?' : `Adjust “${item.name}”`),
      setup.queue.length > 0 && h('span', {class: 'toolbar-note'}, `${setup.queue.length} more after this one`)),
    h('div', {class: 'columns'},
      h('section', {class: 'canvas', 'aria-label': 'Preview'}, StageBox(),
        setup.cropping && Cropper({item, crop: settings.crop}),
        !setup.cropping && [
          h('div', {class: 'canvas-bottom'}, h('div', {class: 'float'}, Segmented({
            label: 'Show', value: setup.view, compact: true, options: [['stitches', 'Stitches'], ['original', 'Original']],
            onChange: (view) => {
              setup.view = view;
              app.stage.showPicture(view === 'original' ? item.id : null);
              app.update();
            },
          })), ZoomControls()),
          BusyNote(session),
        ]),
      h('aside', {class: 'panel', 'aria-label': 'Settings for this picture'},
        h('div', {class: 'panel-scroll'},
          h('section', {class: 'panel-section'}, h('h2', null, 'Style'),
            h('div', {class: 'styles', role: 'radiogroup', 'aria-label': 'Style'}, STYLES.map(([id, name, text]) => h('button', {
              type: 'button', key: id, role: 'radio', 'aria-checked': String(settings.style === id), title: text, onClick: () => set({style: id}),
            }, StylePicture(id), h('span', null, name)))),
            h('p', {class: 'hint'}, STYLES.find(([id]) => id === settings.style)?.[2])),
          h('section', {class: 'panel-section'},
            Slider({label: 'Thread colors', value: count, min: 1, max: mostColors, text: count > 1 ? `up to ${count}` : colors.length > 1 ? 'as few as possible' : 'only 1', ...slide('color_count')}),
            h('div', {class: 'color-row', 'aria-label': `${colors.length} threads`}, colors.map((color) => Swatch({color, size: 20})),
              colors.length > 0 && h('span', null, plural(colors.length, 'thread'), session.preview.stats.thread_changes >= colors.length ? `, ${session.preview.stats.thread_changes} changes` : '', `, ${duration(session.preview.stats.minutes)}`)),
            Slider({label: 'Detail', value: settings.detail, min: 0, max: 1, step: 0.1, ends: ['Simple', 'Detailed'], ...slide('detail')}),
            Size({session})),
          h('section', {class: 'panel-section'},
            Switch({label: 'Leave out the background', checked: removed, onChange: (checked) => set({background: checked ? 'remove' : 'keep'})}),
            Switch({label: 'Stitched border around it', checked: settings.border, onChange: (border) => set({border})}),
            h('div', {class: 'row'}, h('span', null, 'Use only a part of the picture'), Button({
              label: settings.crop ? 'Change' : 'Crop', icon: 'crop', small: true, onClick: () => { setup.cropping = true; app.update(); },
            }))),
          notes.length > 0 && h('ul', {class: 'notes'}, notes.map((note) => h('li', null, said(note))))),
        h('div', {class: 'panel-foot'},
          !current ? h('div', {class: 'grade waiting', role: 'status'}, icon('tip', 20), h('b', null, session.problem ? 'Not checked yet' : session.preview ? 'Looking at it again…' : 'Looking at it…')) :
            failed ? h('div', {class: 'grade poor'}, icon('warning', 20), h('div', null, h('b', null, errors[0] || 'There is nothing to stitch'),
            h('p', null, 'Try to keep the background, more colors or another style.'))) :
              info && Grade({preview: session.preview, info}),
          early && h('p', {class: 'hint'}, 'You can go on already. The stitches appear in the hoop when they are ready.'),
          Button({label: early ? 'Go on' : 'Looks good', kind: 'primary large wide', disabled: (!current && !early) || setup.cropping || failed, onClick: finishSetup})))));
}

// ------------------------------------------------------------------------------------------------------------ crop

let draft = null;

function Cropper({item, crop}) {
  const {setup} = app;
  draft ??= {box: [...(crop || WHOLE)], drag: null};
  const [left, top, right, bottom] = draft.box;
  const close = () => {
    draft = null;
    setup.cropping = false;
    app.update();
  };
  const use = () => {
    const next = draft.box.map((value) => round(value, 4));
    cropPicture(next.join() === WHOLE.join() ? null : next);
    close();
  };
  const point = (event) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    return [(event.clientX - bounds.left) / bounds.width, (event.clientY - bounds.top) / bounds.height];
  };
  const down = (event) => {
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    // the whole picture can't be moved, so a part of it is chosen
    const {grip} = event.target.dataset;
    draft.drag = {mode: grip && (grip !== 'move' || draft.box.join() !== WHOLE.join()) ? grip : 'new', start: point(event), box: copy(draft.box)};
  };
  const move = (event) => {
    if (!draft?.drag) return;
    const [x, y] = point(event);
    const {mode, start, box} = draft.drag;
    const [dx, dy] = [x - start[0], y - start[1]];
    let [l, t, r, b] = box;
    if (mode === 'new') {
      if (Math.hypot(dx, dy) < 0.02) return;
      [l, r] = [Math.min(start[0], x), Math.max(start[0], x)];
      [t, b] = [Math.min(start[1], y), Math.max(start[1], y)];
    } else if (mode === 'move') {
      const [mx, my] = [clamp(dx, -l, 1 - r), clamp(dy, -t, 1 - b)];
      [l, r, t, b] = [l + mx, r + mx, t + my, b + my];
    } else {
      if (mode.includes('w')) l = clamp(l + dx, 0, r - 0.06);
      if (mode.includes('e')) r = clamp(r + dx, l + 0.06, 1);
      if (mode.includes('n')) t = clamp(t + dy, 0, b - 0.06);
      if (mode.includes('s')) b = clamp(b + dy, t + 0.06, 1);
    }
    draft.box = [l, t, r, b].map((value) => clamp(value, 0, 1));
    app.update();
  };
  const up = () => {
    if (!draft) return;
    draft.drag = null;
    const [l, t, r, b] = draft.box;
    if (r - l < 0.05 || b - t < 0.05) draft.box = [...WHOLE];
    app.update();
  };
  const nudge = (event) => {
    const [dx, dy] = {ArrowLeft: [-0.01, 0], ArrowRight: [0.01, 0], ArrowUp: [0, -0.01], ArrowDown: [0, 0.01]}[event.key] || [0, 0];
    if (!dx && !dy) return;
    event.preventDefault();
    event.stopPropagation();
    const [l, t, r, b] = draft.box;
    if (event.shiftKey) draft.box = [l, t, clamp(r + dx, l + 0.06, 1), clamp(b + dy, t + 0.06, 1)];
    else draft.box = [l + clamp(dx, -l, 1 - r), t + clamp(dy, -t, 1 - b), r + clamp(dx, -l, 1 - r), b + clamp(dy, -t, 1 - b)];
    app.update();
  };
  const percent = (value) => `${value * 100}%`;
  return h('div', {class: 'cropper', key: 'cropper'},
    h('div', {class: 'crop-area'}, h('div', {class: 'crop-picture', onPointerdown: down, onPointermove: move, onPointerup: up, onPointercancel: up},
      h('img', {src: api.pictureUrl(item.file), alt: item.name, draggable: 'false'}),
      h('div', {class: 'crop-shade', 'aria-hidden': 'true'}, h('i', {style: {left: percent(left), top: percent(top), width: percent(right - left), height: percent(bottom - top)}})),
      h('div', {
        class: 'crop-box', tabindex: 0, role: 'group', 'data-grip': 'move', 'aria-label': 'Part of the picture which is used. Arrow keys move it, with Shift they change its size.', onKeydown: nudge,
        style: {left: percent(left), top: percent(top), width: percent(right - left), height: percent(bottom - top)},
      }, ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'].map((grip) => h('i', {class: `grip ${grip}`, 'data-grip': grip}))))),
    h('div', {class: 'crop-buttons'},
      Button({label: 'Whole picture', kind: 'plain', disabled: draft.box.join() === WHOLE.join(), onClick: () => { draft.box = [...WHOLE]; app.update(); }}),
      h('span', {class: 'spacer'}), Button({label: 'Cancel', onClick: close}), Button({label: 'Use this part', kind: 'primary', onClick: use})));
}

