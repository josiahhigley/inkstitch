// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// The quick review beside the hoop: fabric, size, threads, checks and the summary

import {api, isOutdated} from './api.js';
import {openCopies} from './copies.js';
import {openDetails} from './details.js';
import {classes, h} from './dom.js';
import {fabricImage} from './fabric.js';
import {adjustPicture, isMadeInSteps, placeFreely} from './flow.js';
import {resizeHint} from './hoop.js';
import {icon} from './icons.js';
import {openLettering} from './lettering.js';
import {Note, noteEntries, openNote} from './notes.js';
import {openSend} from './send.js';
import {itemName, pictureSettings, withoutNotes} from './session.js';
import {app, fabricOf, said, setSetting, stabilizerOf, toppingOf, unit} from './state.js';
import {resetPicker, ThreadPicker} from './threadpicker.js';
import {hiddenColors, isThread, nearestThread, ownUses, stepBlocks, stiffness, threadName, threadSteps, usesOf} from './threads.js';
import {Button, closePopover, dismiss, Field, IconButton, openMenu, openPopover, Segmented, Slider, Swatch, Switch, toast} from './ui.js';
import {capital, chosenThread, debounce, duration, inUnit, listed, MM_PER_INCH, number, parseLength, plainColor, plural, sizeText} from './util.js';

const FABRIC_COLORS = [
  ['#ffffff', 'White'], ['#e6e2d9', 'Natural'], ['#c9ccd1', 'Gray'], ['#4a4d52', 'Charcoal'], ['#1d1d20', 'Black'], ['#22304d', 'Navy'], ['#5b708d', 'Denim blue'],
  ['#a9c4d8', 'Light blue'], ['#8fa38a', 'Sage'], ['#2f5443', 'Forest green'], ['#e8d5d8', 'Baby pink'], ['#b23a48', 'Red'], ['#dfae4f', 'Mustard'], ['#8b6f9c', 'Lavender'],
];

// Nothing can be recognized if its longest side is shorter than this, in mm
const SMALLEST = 5;

export function Panel() {
  const {editor} = app;
  const steps = threadSteps(editor);
  const empty = !editor.project.items.length;
  compareChanges(editor);
  keepTypedSize(editor);
  return h('aside', {class: 'panel', 'aria-label': 'Quick review', inert: app.player.active},
    h('div', {class: classes('panel-scroll', editor.busy && 'waiting')},
      FabricSection(),
      !empty && SizeSection(),
      !empty && ThreadSection(steps),
      !empty && CheckSection()),
    h('div', {class: 'panel-foot'}, empty ? h('p', {class: 'hint'}, 'Thread changes, time and everything else about your design appear here.') : Summary(steps),
      Button({label: 'Send to the machine', kind: 'primary large wide', disabled: !editor.preview?.blocks.length, onClick: openSend})));
}

// ------------------------------------------------------------------------------------------------------------ fabric

function FabricSection() {
  const {project} = app.editor;
  const fabric = fabricOf(project);
  const facts = [['layers', 'Stabilizer', stabilizerOf(app.editor)], ['film', 'On top', toppingOf(app.editor)], ['needle', 'Needle', fabric.needle], ['hoop', 'Hooping', said(fabric.tip || fabric.hooping)]];
  return h('section', {class: 'panel-section', 'aria-label': 'Fabric'},
    h('h2', null, 'Fabric'),
    h('button', {type: 'button', class: 'fabric-now', 'aria-haspopup': 'dialog', onClick: (event) => openPopover({
      anchor: event.currentTarget, side: 'left', label: 'Fabric', class: 'fabric-popover', content: FabricChooser,
    })}, h('span', {class: 'fabric-swatch', style: {'background-image': fabricImage(fabric.id, project.fabric_color)}}), h('b', null, fabric.name), icon('chevronDown', 16)),
    h('dl', {class: 'facts'}, facts.filter(([,, value]) => value).map(([name, label, value]) => h('div', {key: label, class: name === 'hoop' ? 'hooping' : ''}, icon(name, 18), h('dt', null, label), h('dd', null, value)))));
}

function FabricChooser() {
  const {editor} = app;
  const {project} = editor;
  const {fabrics} = app.info;
  const own = fabrics.some((fabric) => fabric.color === project.fabric_color);
  const change = (values, label) => {
    editor.change(label, (next) => Object.assign(next, values));
    remember();
  };
  return [
    h('h3', null, 'What do you stitch on?'),
    h('div', {class: 'fabrics', role: 'radiogroup', 'aria-label': 'Fabric'}, fabrics.map((fabric) => h('button', {
      type: 'button', key: fabric.id, role: 'radio', 'aria-checked': String(fabric.id === project.fabric), 'data-first': fabric.id === project.fabric ? true : undefined,
      onClick: () => change(own ? {fabric: fabric.id, fabric_color: fabric.color} : {fabric: fabric.id}, 'Change fabric'),
    }, h('span', {class: 'fabric-swatch', style: {'background-image': fabricImage(fabric.id, own ? fabric.color : project.fabric_color)}}), h('span', null, fabric.name)))),
    h('h3', null, 'Color of the fabric'),
    h('div', {class: 'fabric-colors'}, FABRIC_COLORS.map(([color, name]) => h('button', {
      type: 'button', key: color, title: name, 'aria-label': name, 'aria-pressed': String(color === project.fabric_color), style: {'--color': color}, onClick: () => change({fabric_color: color}, 'Change fabric color'),
    })), h('label', {class: 'any-color', title: 'Any color'}, h('input', {
      type: 'color', value: project.fabric_color, 'aria-label': 'Any color', onInput: (event) => editor.change('Change fabric color', (next) => { next.fabric_color = event.target.value; }, {series: 'fabric color', when: 'later'}),
      onChange: remember,
    }))),
    h('p', {class: 'hint fabric-tip'}, icon('hoop', 18), said(fabricOf(project).tip || fabricOf(project).hooping)),
  ];
}

// New projects start with the same fabric and hoop
function remember() {
  const {fabric, fabric_color: color, hoop} = app.editor.project;
  setSetting('defaults', {fabric, fabric_color: color, hoop});
}

// -------------------------------------------------------------------------------------------------------------- size

function resizeBy(factor) {
  const {editor, stage} = app;
  const items = editor.targets;
  const {low, high} = stage.resizeLimits(items);
  const safe = Math.min(high, Math.max(low, factor));
  const center = editor.scene.around(items)?.center;
  editor.resize(items, safe);
  if (Math.abs(safe - factor) > 0.002) {
    const ids = new Set(items.map((item) => item.id));
    resizeHint({larger: factor > 1, anyway: () => editor.edit('Resize', editor.project.items.filter((item) => ids.has(item.id)), (item) => editor.scale(item, factor / safe, ...center))});
  }
}

// Whether somebody may want this size, or has made a mistake
function isSensible({width, height}, factor) {
  const {hoop} = app.editor.project;
  const longest = Math.max(width, height);
  return factor * longest >= Math.min(SMALLEST, longest) && factor * longest <= Math.max(2 * hoop.width, 2 * hoop.height, longest);
}

// The stitches are up to half a millimeter wider or narrower than asked for.  A 4 which turns into 4.01 looks like a mistake.
let typed = null;
const typedKey = () => JSON.stringify(app.editor.targets.map(({id, width, rotation, settings}) => [id, width, rotation, settings]));
const shownSize = (size, side) => (typed?.side === side && Math.abs(typed.wanted - size[side]) < 0.5 && typed.key === typedKey() ? typed.wanted : size[side]);

// What the fields show: everything together, or the width and height of the items themselves
const sizeNow = (editor) => (editor.selected.length ? editor.scene.size(editor.targets) : editor.scene.around(editor.targets));

// The frame of a monogram has lines and gaps which don't get larger with the letters, so the first try isn't exactly as wide as asked for
function keepTypedSize(editor) {
  if (!typed?.tries || !editor.current || typed.key !== typedKey()) return;
  const items = editor.targets;
  const size = sizeNow(editor);
  typed.tries--;
  if (items.some(({type}) => type !== 'text') || !size || Math.abs(size[typed.side] - typed.wanted) < 0.2) return;
  editor.correct(items, typed.wanted / size[typed.side]);
  typed.key = typedKey();
}

// side: 'width' or 'height', wanted: what was typed, in mm
function resizeTo(side, wanted) {
  const {editor} = app;
  const items = editor.targets;
  const size = sizeNow(editor);
  if (isSensible(size, wanted / size[side])) {
    dismiss('size');
    resizeBy(wanted / size[side]);
    typed = {side, wanted, key: typedKey(), tries: 2};
    return;
  }
  // it is easy to forget which unit is chosen
  const [now, other] = unit() === 'mm' ? ['mm', 'in'] : ['in', 'mm'];
  const amount = Number(inUnit(wanted, now));
  const meant = amount * (other === 'mm' ? 1 : MM_PER_INCH);
  const possible = isSensible(size, meant / size[side]);
  toast(`${amount} ${now} is ${wanted > size[side] ? 'far too big for the hoop' : 'too small to stitch'}.${possible ? ` Did you mean ${amount} ${other}?` : ''}`, {
    id: 'size', seconds: 10, action: possible ? {label: `Use ${amount} ${other}`, run: () => {
      editor.select(items.map((item) => item.id));
      resizeTo(side, meant);
    }} : null,
  });
}

function SizeSection() {
  const {editor} = app;
  const {project} = editor;
  const items = editor.targets;
  const shown = unit();
  const heading = editor.selected.length === 1 ? `Size of “${itemName(editor.selected[0])}”` : editor.selected.length ? `Size of ${editor.selected.length} items` : 'Size';
  const size = sizeNow(editor);
  const single = items.length === 1 ? items[0] : null;
  const field = (label, side, value = shownSize(size, side)) => Field({
    label, value: inUnit(value, shown), suffix: shown, 'aria-label': `${label} in ${shown === 'mm' ? 'millimeters' : 'inches'}`, inputmode: 'decimal',
    onCommit: (text) => { const wanted = parseLength(text, shown); if (wanted) resizeTo(side, wanted); },
    onStep: (step) => {
      const factor = (value + step * (shown === 'mm' ? 1 : 1.27)) / value;
      if (isSensible(size, factor)) resizeBy(factor);
    },
  });
  const hoops = (event) => openMenu(event.currentTarget, app.info.hoops.map((hoop) => ({
    label: `${hoop.name} hoop`, checked: hoop.id === project.hoop.id, action: () => {
      editor.change('Change hoop', (next) => { next.hoop = {id: hoop.id, name: hoop.name, width: hoop.width, height: hoop.height}; });
      app.stage.fit();
      remember();
    },
  })), 'Hoop');
  return h('section', {class: 'panel-section', 'aria-label': 'Size'},
    h('div', {class: 'section-head'}, h('h2', null, heading), Segmented({label: 'Unit', value: shown, compact: true, options: [['in', 'in'], ['mm', 'mm']], onChange: (value) => {
      setSetting('unit', value);
      app.stage.unit = value;
      app.stage.draw();
    }})),
    size ? h('div', {class: 'size-fields'}, field('Width', 'width'), h('span', {class: 'times', 'aria-hidden': 'true'}, '×'), field('Height', 'height')) : h('p', {class: 'hint'}, 'Everything is hidden'),
    size && h('div', {class: 'size-line'}, h('span', null, sizeText(size.width, size.height, shown === 'mm' ? 'in' : 'mm')), h('button', {type: 'button', class: 'link', onClick: hoops}, `${project.hoop.name} hoop`, icon('chevronDown', 14))),
    size && h('div', {class: 'size-buttons', role: 'group', 'aria-label': 'Position'},
      IconButton({label: 'Center in the hoop', icon: 'center', onClick: () => editor.center(items)}),
      IconButton({label: 'Turn by 90°', icon: 'rotate', onClick: () => editor.turn(items, 90)}),
      IconButton({label: 'Flip', icon: 'flip', onClick: () => editor.flip(items)}),
      IconButton({label: 'Make several', icon: 'several', 'data-several': true, disabled: items.every(({hidden}) => hidden), onClick: () => openCopies(items)}),
      single?.type === 'text' && Button({label: 'Edit text…', onClick: () => openLettering({item: single})}),
      single?.type === 'picture' && Button({label: 'Adjust picture…', onClick: () => adjustPicture(single)})),
    size && single && editor.selected.length === 1 && WhenStitched(single));
}

// Something on a tag must be stitched before the tag gets its back, so it can't always come last
function WhenStitched(item) {
  const {editor} = app;
  const {preview} = editor;
  const place = preview?.items[item.id]?.on_applique;
  const steps = place && preview.items[place.applique]?.steps;
  if (!steps?.length) return null;
  const blocks = stepBlocks(preview, place.applique);
  // the numbers are the ones in the list of threads
  const choices = steps.map(({step}, index) => ({step, number: blocks[index] + 1, block: preview.blocks[blocks[index]]})).filter(({block}) => block);
  const forBack = choices.find(({step}) => step === place.back_step);
  const next = place.before_step === null ? null : choices.find(({step}) => step >= place.before_step);
  const change = (value) => editor.change('Change when it is stitched', (project) => { project.items.find(({id}) => id === item.id).before_step = value; });
  const last = steps.at(-1).step + 1;
  const open = (event) => openMenu(event.currentTarget, [
    {label: 'Choose for me', checked: !place.chosen, action: () => change(null)},
    '-',
    {heading: `Stitch it before a step of “${itemName(editor.item(place.applique) || {type: 'design'})}”`},
    // before that there is no fabric which is held
    ...choices.filter(({step}) => step >= place.first_step).map(({step, number: count, block}) => ({
      label: `Before ${count}, ${threadName(block)}${step === forBack?.step ? ' (if it gets a back)' : ''}`, color: block.color, checked: place.chosen && next?.step === step, action: () => change(step),
    })),
    {label: 'After everything', checked: place.chosen && !next, action: () => change(last)},
  ], 'When it is stitched');
  return h('div', {class: 'when-stitched'},
    h('button', {type: 'button', class: 'link', 'aria-label': `When it is stitched: ${next ? `before thread ${next.number}` : 'last'}`, onClick: open},
      next ? `Stitched before thread ${next.number}` : 'Stitched after the design below it', icon('chevronDown', 14)),
    // over the edge of a tag no step is right, and the checks say what helps
    h('p', {class: 'hint'}, place.chosen || place.over_edge ? null : next ? 'So it doesn’t go through the back, if the design gets one.' : forBack ? `If the design gets a back, choose “Before ${forBack.number}”.` : place.is_unclear ? 'If the design gets a back, choose the step which holds it.' : null));
}

// ----------------------------------------------------------------------------------------------------------- threads

let threadDrag = null;

// The threads of colors which are left out, so they are there again when somebody changes their mind
const leftOut = new Map();

// How many thread changes a project has.  sort: another setting of the switch
const comparisonKey = ({items, share_threads: share, fabric, sort_colors: now}, sort = now) => JSON.stringify([withoutNotes(items.filter((item) => !item.hidden)), sort, share, fabric]);

const askForComparison = debounce(async (editor, key) => {
  const {project} = editor;
  const stop = () => { if (editor.comparing === key) editor.comparing = null; };
  if (editor.closed || !editor.current || comparisonKey(project, !project.sort_colors) !== key) {
    // it is asked again as soon as the stitches are there
    stop();
    return;
  }
  try {
    const {stats} = await api.stitch({...project, id: `${project.id}-compare`, sort_colors: !project.sort_colors});
    editor.changes.set(key, stats.thread_changes);
    app.update();
  } catch (error) {
    // only a nice detail, but sometimes the server just needs more time
    if (isOutdated(error)) stop();
  }
}, 900);

function compareChanges(editor) {
  const {preview, project} = editor;
  if (!preview || !editor.current) return;
  editor.changes.set(comparisonKey(project), preview.stats.thread_changes);
  const key = comparisonKey(project, !project.sort_colors);
  if (preview.blocks.length < 2 || editor.changes.has(key) || editor.comparing === key) return;
  editor.comparing = key;
  askForComparison(editor, key);
}

function ThreadSection(steps) {
  const {editor} = app;
  const {project, preview} = editor;
  const hidden = hiddenColors(project);
  const some = editor.selection.size && editor.selection.size < project.items.length;
  const selected = some && steps.some((step) => step.uses.some((use) => editor.selection.has(use.item))) ? editor.selection : null;
  return h('section', {class: 'panel-section threads', 'aria-label': 'Threads'},
    h('div', {class: 'section-head'}, h('h2', null, 'Threads'), steps.length > 1 && h('span', {class: 'section-note'}, 'in stitching order')),
    !preview && h('p', {class: 'hint'}, 'Waiting for the stitches…'),
    preview && !steps.length && h('p', {class: 'hint'}, 'Nothing is stitched yet'),
    h('ol', {class: classes('thread-list', threadDrag?.moved && 'dragging'), onPointerleave: () => light(-1)}, steps.map((step, position) => ThreadRow(steps, step, position, selected))),
    hidden.length > 0 && h('div', {class: 'thread-hidden'}, h('h3', null, 'Not stitched'), h('div', {class: 'thread-row'}, hidden.map(({item, source}) => {
      const thread = threadBefore(item, source);
      const color = thread || plainColor(source);
      return h('button', {
        type: 'button', key: `${item} ${source}`, class: 'thread-dot hidden', style: {'--thread': color}, title: isStep(item) ? `Stitch ${stepName(item, source)} again` : 'Stitch this color again',
        'aria-label': `Stitch ${isStep(item) ? `${stepName(item, source)}, ` : ''}${nearestThread(app.info.threads, color).name}, again`,
        onClick: () => editor.edit('Stitch the color again', [editor.item(item)], (target) => {
          if (thread) target.colors[source] = thread;
          else delete target.colors[source];
        }),
      });
    }))),
    (steps.length > 2 || !project.sort_colors) && FewerChanges(),
    project.items.length > 1 && steps.length > 1 && h('div', {class: 'row stacked'}, h('span', null, 'Use one thread for'), Segmented({
      label: 'Use one thread for', value: project.share_threads, compact: true, options: [['exact', 'Same'], ['close', 'Close'], ['similar', 'Similar colors']],
      onChange: (value) => editor.change('Share threads', (next) => { next.share_threads = value; }),
    })),
    threadDrag?.moved && h('div', {class: 'thread-ghost', style: {left: `${threadDrag.x}px`, top: `${threadDrag.y}px`}}, Swatch({color: threadDrag.color, size: 26})));
}

const stepName = (id, source) => `step ${app.editor.preview.items[id].colors.indexOf(source) + 1} of “${itemName(app.editor.item(id))}”`;
const isStep = (id) => Boolean(app.editor.preview?.items[id]?.steps?.length);

// The thread of something which is left out.  The colors of an applique are only stops, so after opening it again it gets the thread which
// more than half of the other steps have.
function threadBefore(id, source) {
  if (leftOut.has(`${id} ${source}`)) return leftOut.get(`${id} ${source}`);
  if (!isStep(id)) return undefined;
  const {steps} = app.editor.preview.items[id];
  const threads = steps.map(({color}) => chosenThread(app.editor.item(id), color)).filter(Boolean);
  const count = (color) => threads.filter((other) => other === color).length;
  return threads.find((color) => count(color) > steps.length / 2);
}

function FewerChanges() {
  const {editor} = app;
  const {project} = editor;
  const [few, many] = [true, false].map((sort) => editor.changes.get(comparisonKey(project, sort)));
  const detail = few === undefined || many === undefined ? 'Same colors are stitched together' : few < many ? `${plural(few, 'change')} instead of ${many}` : 'There are as few as possible already';
  return Switch({label: 'Fewer thread changes', detail, checked: project.sort_colors, onChange: (value) => editor.change('Sort the threads', (next) => { next.sort_colors = value; })});
}

function light(index) {
  if (app.stage.highlight === index) return;
  app.stage.highlight = index;
  app.stage.draw();
}

export function recolor(uses, color) {
  if (!uses.length) return;
  const {editor} = app;
  editor.change(color === null ? 'Leave out a color' : 'Change thread', (project) => {
    for (const {item, source} of uses) {
      const target = project.items.find((entry) => entry.id === item);
      if (color === null) leftOut.set(`${item} ${source}`, chosenThread(target, source) || undefined);
      target.colors = {...target.colors, [source]: color};
    }
  });
}

// A row of the list is about all of an item only if this has one color
const partOf = (id) => (isStep(id) ? 'this step of ' : app.editor.preview?.items[id]?.colors.length > 1 ? 'this color of ' : '');

// The menu of a row: with several things in it somebody wants to leave out one of them
function leaveOut(step, uses) {
  const items = [...new Set(uses.map((use) => use.item))];
  if (!step.applique || items.length < 2) return [{label: step.applique ? 'Don’t stitch this step' : 'Don’t stitch this color', action: () => recolor(uses, null)}];
  // copies have the same name, and nothing would tell their entries apart
  const label = (id) => `Don’t stitch ${partOf(id)}“${itemName(app.editor.item(id) || {type: 'design'})}”`;
  return [...new Set(items.map(label))].map((text) => ({label: text, action: () => recolor(uses.filter((use) => label(use.item) === text), null)}));
}

function ThreadRow(steps, step, position, selected) {
  const {editor} = app;
  const name = step.looks || step.name;
  const others = steps.filter((other) => other.color !== step.color && other.sameAs === undefined && isThread(other.name));
  const again = step.sameAs !== undefined && steps.findIndex((other) => other.index === step.sameAs) + 1;
  const dim = selected && !step.uses.some((use) => selected.has(use.item));
  const target = threadDrag?.moved && threadDrag.over === step.index;
  // what tells it apart from the others with the same words
  const about = capital([step.looks && `“${step.name}” on the machine`, step.shade].filter(Boolean).join(', '));
  // new stitches can replace the row while its menu is open
  const row = (anchor) => document.querySelector(`[data-step="${step.index}"]`) || anchor;
  const write = (anchor, note) => {
    light(-1);
    openNote(row(anchor), steps, step, note);
  };
  const notes = (anchor) => noteEntries(step, (note) => write(anchor, note));
  const pick = (anchor) => {
    light(-1);
    openThread(anchor, steps, step, notes(anchor));
  };
  const menu = (anchor) => openMenu(anchor, [
    {label: 'Change thread…', action: () => pick(row(anchor))},
    ...notes(anchor),
    ...leaveOut(step, ownUses(steps, step)),
    ...(others.length ? ['-', {heading: 'Use the same thread as'}, ...others.map((other) => ({
      label: other.looks || other.name, color: other.color, action: () => recolor(ownUses(steps, step), other.color),
    }))] : []),
  ], name);
  return h('li', {
    key: `${step.index} ${step.block.color}`, 'data-step': step.index, class: classes('thread', (step.hint || step.looks || step.notes.length > 0) && 'has-hint', dim && 'dim', target && 'target', threadDrag?.moved && threadDrag.index === step.index && 'lifted'),
    onPointerenter: () => !threadDrag && light(step.index),
    onPointerdown: (event) => {
      if (event.button || event.target.closest('.thread-more')) return;
      threadDrag = {index: step.index, color: step.color, start: [event.clientX, event.clientY], moved: false, over: null};
    },
    onPointermove: (event) => moveThread(event, step), onPointerup: () => dropThread(steps, step), onPointercancel: () => { threadDrag = null; app.update(); },
    onContextmenu: (event) => { event.preventDefault(); menu({x: event.clientX, y: event.clientY}); },
  },
  h('button', {
    type: 'button', class: 'thread-main', 'aria-label': `Thread ${position + 1}, ${name}, ${duration(step.minutes)}. ${step.hint ? `${step.hint}. ` : ''}${step.notes.map(({text, about}) => `Your note${about && ` for ${about}`}: ${text}. `).join('')}Change thread`, onClick: (event) => !threadDrag?.moved && pick(event.currentTarget),
    onFocus: () => light(step.index), onBlur: () => light(-1),
  }, h('span', {class: 'thread-number'}, position + 1), Swatch({color: step.color, size: 26}),
  h('span', {class: 'thread-text'}, h('b', null, name), h('span', null, target ? 'Use one thread for both' : step.hint || (again ? `Same thread as ${again}` : about || `${number(step.stitches)} stitches`)),
    step.notes.map((note) => Note(note, {title: 'Change the note', onClick: (event) => {
      // the button around it changes the thread
      event.stopPropagation();
      if (!threadDrag?.moved) write(event.currentTarget, note.text);
    }}))),
  h('span', {class: 'thread-time'}, duration(step.minutes))),
  IconButton({label: `More for ${name}`, icon: 'more', size: 18, class: 'thread-more', onClick: (event) => menu(event.currentTarget)}));
}

function moveThread(event, step) {
  if (!threadDrag || threadDrag.index !== step.index) return;
  const {clientX: x, clientY: y} = event;
  if (!threadDrag.moved) {
    if (Math.hypot(x - threadDrag.start[0], y - threadDrag.start[1]) < 6) return;
    threadDrag.moved = true;
    event.currentTarget.setPointerCapture(event.pointerId);
  }
  const row = document.elementsFromPoint(x, y).map((element) => element.closest?.('.thread')).find(Boolean);
  const over = row && Number(row.dataset.step);
  Object.assign(threadDrag, {x, y, over: row && over !== step.index ? over : null});
  light(threadDrag.over ?? step.index);
  app.update();
}

function dropThread(steps, step) {
  if (!threadDrag) return;
  const {moved, over} = threadDrag;
  const target = steps.find((other) => other.index === over);
  if (!moved) {
    threadDrag = null;
    return;
  }
  setTimeout(() => { threadDrag = null; light(-1); app.update(); }, 0);
  if (target && target.color !== step.color) recolor(ownUses(steps, step), target.color);
}

// "all", "here": only what this row is about, or "one": only what is selected
let where = 'all';

function openThread(anchor, steps, step, notes) {
  resetPicker();
  const {editor} = app;
  const all = usesOf(steps, step);
  const own = ownUses(steps, step);
  const items = [...new Set(own.map((use) => use.item))];
  const isElsewhere = own.length < all.length;
  where = items.length > 1 && [...editor.selection].some((id) => items.includes(id)) ? 'one' : isElsewhere ? 'here' : 'all';
  openPopover({anchor, side: 'left', label: 'Change thread', width: 292, content: () => {
    const chosen = items.filter((id) => editor.selection.has(id));
    const some = chosen.length ? chosen : [items[0]];
    const uses = {all, here: own, one: own.filter((use) => some.includes(use.item))}[where];
    // copies have the same name
    const names = listed([...new Set(some.map((id) => `“${itemName(editor.item(id) || {type: 'design'})}”`))]);
    const places = [['all', 'Everywhere'], isElsewhere && ['here', 'Only here'], items.length > 1 && ['one', isElsewhere ? names : `Only ${names}`]].filter(Boolean);
    return ThreadPicker({
      title: 'Change thread', current: step.color, inUse: [...new Set(steps.map((other) => other.color))].filter((color) => color !== step.color),
      onPick: (color) => recolor(uses, color),
      before: places.length > 1 && Segmented({label: 'Where', value: where, compact: true, options: places, onChange: (value) => { where = value; app.update(); }}),
      after: h('div', {class: 'thread-extra'}, Direction(all),
        notes.length === 1 && Button({label: notes[0].label, icon: 'pencil', small: true, kind: 'plain', onClick: notes[0].action}),
        Button({label: where === 'one' ? `Don’t stitch ${partOf(some[0])}${names}` : step.applique && !(isElsewhere && where === 'all') ? 'Don’t stitch this step' : 'Don’t stitch this color', icon: 'eyeOff', small: true, kind: 'plain', onClick: () => { closePopover(); recolor(uses, null); }})),
    });
  }});
}

// The direction of the stitches of an area which was made from a picture
function Direction(uses) {
  const {editor} = app;
  const [use] = uses;
  const item = uses.length === 1 && editor.item(use.item);
  if (!item || item.type !== 'picture' || pictureSettings(item).style !== 'filled') return null;
  const {angles} = pictureSettings(item);
  const angle = angles[use.source];
  const set = (value) => editor.edit('Stitch direction', [item], (target) => {
    target.settings.angles = {...pictureSettings(target).angles, [use.source]: value};
  }, {series: `angle ${use.source}`, when: 'later'});
  return h('div', {class: 'direction'}, h('span', {class: 'direction-dial', style: {'--angle': `${-(angle ?? 0)}deg`}, 'aria-hidden': 'true'}, h('i')), Slider({
    label: 'Direction of the stitches', value: angle ?? 0, min: 0, max: 175, step: 5, text: angle === undefined ? 'Automatic' : `${angle}°`, onInput: set,
  }));
}

// ------------------------------------------------------------------------------------------------- checks and summary

// Until the newest stitches are checked nobody knows whether something is still true, so it can't be used
export function CheckList(checks, onFix = null) {
  const {editor} = app;
  const old = !editor.current;
  const covering = ({id, item: itemId}) => {
    const item = editor.item(itemId);
    const isOnTag = item && editor.preview?.items[itemId]?.on_applique && !isMadeInSteps(editor, item);
    // beside its tag it would only have film below it
    if (isOnTag && (item.type === 'text' || editor.project.fabric === 'film')) return null;
    return ['covered', 'touching', 'over-edge'].includes(id) ? item : null;
  };
  return h('ul', {class: classes('checks', old && 'old')}, checks.map((check, index) => h('li', {key: `${check.id} ${check.item} ${index}`, class: classes('check', check.level)},
    icon({error: 'error', warning: 'warning', tip: 'tip'}[check.level], 18),
    h('div', null, h('b', check.item ? {onClick: () => { editor.select([check.item]); app.stage.draw(); }} : null, said(check.title)), check.detail && h('p', null, said(check.detail)),
      check.fix ? Button({label: said(check.fix.label), small: true, disabled: old, onClick: () => { editor.fix(check); onFix?.(); }}) :
        covering(check) && Button({label: 'Find a free place', small: true, disabled: old, onClick: () => { placeFreely(covering(check)); onFix?.(); }})))));
}

function CheckSection() {
  const {preview, problem, current} = app.editor;
  const checks = preview?.checks || [];
  if (problem) {
    return h('section', {class: 'panel-section', id: 'checks', 'aria-label': 'Checks'}, h('h2', null, 'Checks'),
      h('p', {class: 'hint'}, 'The stitches could not be updated, so your last change is not checked yet.'));
  }
  return h('section', {class: 'panel-section', id: 'checks', 'aria-label': 'Checks'}, h('h2', null, 'Checks'),
    !preview && h('p', {class: 'hint'}, 'Looked at as soon as the stitches are there'),
    checks.length ? CheckList(checks) : preview && h('div', {class: classes('all-good', !current && 'old')}, icon(current ? 'checkCircle' : 'more', 18),
      h('span', null, !current ? 'Looking at it again' : preview.blocks.length ? 'Everything looks good' : 'Nothing to check yet')));
}

function Summary(steps) {
  const {editor} = app;
  const {preview} = editor;
  const {stats} = preview || {};
  if (!stats?.stitches) return h('div', {class: 'summary empty', 'aria-hidden': 'true'}, h('b', null, ' '));
  const feel = stiffness(preview);
  const problems = preview.checks.filter((check) => check.level === 'error').length;
  const warnings = preview.checks.filter((check) => check.level === 'warning').length;
  const changes = Math.max(0, steps.length - 1);
  return h('div', {class: classes('summary', !editor.current && 'waiting')},
    h('div', {class: 'summary-main'}, h('b', null, number(changes)), h('span', null, changes === 1 ? 'thread change' : 'thread changes'),
      (problems || warnings) > 0 && h('button', {
        type: 'button', class: classes('summary-checks', problems ? 'error' : 'warning'), onClick: () => document.getElementById('checks').scrollIntoView({behavior: 'smooth', block: 'start'}),
      }, icon(problems ? 'error' : 'warning', 14), problems ? `${problems} to fix` : `${warnings} to check`)),
    h('button', {type: 'button', class: 'summary-facts', title: 'Time and thread in detail', 'aria-haspopup': 'dialog', onClick: (event) => openDetails(event.currentTarget)},
      h('span', null, h('small', null, 'Stitches'), h('b', null, number(stats.stitches))), h('span', null, h('small', null, 'Time'), h('b', null, `about ${duration(stats.minutes)}`)),
      h('span', {title: feel.text}, h('small', null, 'Feel'), h('b', {class: 'feel'}, h('span', {class: `feel-meter level-${feel.level}`, 'aria-hidden': 'true'}, h('i'), h('i'), h('i')), feel.word)),
      icon('chevronRight', 16)));
}
