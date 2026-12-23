// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// From the hoop to the machine: USB stick, this Mac, the phone, and the color sheet on paper

import {api} from './api.js';
import {bobbinText, finishTime} from './details.js';
import {classes, h} from './dom.js';
import {icon} from './icons.js';
import {Note} from './notes.js';
import {CheckList} from './panel.js';
import {sessionCanvas} from './snapshot.js';
import {app, fabricOf, said, stabilizerOf, toppingOf, unit} from './state.js';
import {isThread, threadSteps} from './threads.js';
import {Button, closeDialog, openDialog, SewingLine, toast} from './ui.js';
import {duration, plural, sizeText} from './util.js';

// The button which was pressed before is gone
const getFocus = (button) => button?.focus({preventScroll: true});
const COMPUTER = () => (app.info.platform === 'darwin' ? 'Mac' : 'computer');
let send = null;

export function openSend() {
  const {editor} = app;
  if (!editor?.preview?.blocks.length) return;
  send = {name: editor.project.name === 'Untitled' ? '' : editor.project.name, drives: null, busy: null, view: 'choose', result: null, problem: ''};
  openDialog({label: 'Send to the machine', class: 'send', content: SendDialog, onClose: () => {
    keepName();
    clearTimeout(send.timer);
    send = null;
  }});
  watchDrives(send);
}

// Sticks appear as soon as they are plugged in
async function watchDrives(mine) {
  if (send !== mine) return;
  if (!mine.busy && mine.view === 'choose') {
    try {
      const {drives} = await api.drives();
      if (send === mine && JSON.stringify(drives) !== JSON.stringify(mine.drives)) {
        mine.drives = drives;
        app.update();
      }
    } catch {
      mine.drives ??= [];
    }
  }
  if (send === mine) mine.timer = setTimeout(() => watchDrives(mine), 1500);
}

// Like machine.file_name: what the display of the machine can show
export function machineName(name) {
  const plain = name.normalize('NFKD').replace(/[^\x20-\x7e]/g, '').replace(/['’`"]/g, '').replace(/[^A-Za-z0-9_]+/g, '-').replace(/^[-_]+|[-_]+$/g, '');
  return plain.slice(0, 24).replace(/[-_]+$/, '') || 'Design';
}

// The design has the same name everywhere: in the app, on the machine and on the color sheet
function keepName() {
  const name = send.name.trim();
  if (name) app.editor.change('Rename', (project) => { project.name = name; }, {when: 'no'});
}

async function save(to, drive = null) {
  const mine = send;
  keepName();
  mine.busy = to === 'drive' ? drive.id : to;
  mine.problem = '';
  app.update();
  try {
    const result = await api.exportDesign({project: app.editor.project, name: mine.name || 'Design', to, ...(drive ? {drive: drive.id} : {})});
    if (send !== mine) return null;
    mine.busy = null;
    mine.result = {...result, to};
    return mine.result;
  } catch (error) {
    if (send !== mine) return null;
    mine.busy = null;
    mine.problem = error.message;
    return null;
  } finally {
    app.update();
  }
}

async function saveTo(to, drive) {
  if (await save(to, drive)) {
    send.view = 'done';
    app.update();
  }
}

async function shareWithPhone() {
  if (!(await save('mac'))) return;
  try {
    await api.share();
    send.shared = true;
  } catch (error) {
    send.problem = error.message;
  }
  app.update();
}

export async function printSheet() {
  const {editor} = app;
  if (!editor?.preview?.blocks.length) return;
  if (send) {
    keepName();
    send.busy = 'print';
  }
  app.update();
  try {
    const page = new DOMParser().parseFromString(await api.sheet(editor.project, unit()), 'text/html');
    showSheet(page);
    // pictures have to be there before the printer dialog opens
    await Promise.all([...document.getElementById('sheet').shadowRoot.querySelectorAll('img')].map((image) => image.decode().catch(() => {})));
    requestAnimationFrame(() => window.print());
  } catch (error) {
    if (send) send.problem = error.message;
    else toast(error.message, {kind: 'problem'});
  }
  if (send) send.busy = null;
  app.update();
}

// Mac windows can only print what is in the page itself, so the sheet is put into it and shown to the printer only
function showSheet(page) {
  document.getElementById('sheet')?.remove();
  document.getElementById('sheet-page')?.remove();
  const host = document.createElement('div');
  host.id = 'sheet';
  const root = host.attachShadow({mode: 'open'});
  let css = [...page.querySelectorAll('style')].map((style) => style.textContent).join('\n');
  // the margins of the paper only work outside of the shadow
  const paper = css.match(/@page\s*[^{]*\{[^}]*\}/g) || [];
  css = css.replace(/@page\s*[^{]*\{[^}]*\}/g, '').replace(/(^|[\s,{}])(?:html|:root)(?=[\s,{])/g, '$1:host').replace(/(^|[\s,{}])body(?=[\s,.{:>])/g, '$1.sheet-body');
  const style = document.createElement('style');
  style.textContent = css;
  const body = document.createElement('div');
  body.className = `sheet-body ${page.body.className}`;
  page.querySelectorAll('script, .no-print').forEach((element) => element.remove());
  body.append(...document.importNode(page.body, true).childNodes);
  root.append(style, body);
  document.body.append(host);
  const outer = document.createElement('style');
  outer.id = 'sheet-page';
  outer.textContent = paper.join('\n');
  document.head.append(outer);
}

// --------------------------------------------------------------------------------------------------------- the dialog

function SendDialog() {
  const {editor} = app;
  const {preview, project} = editor;
  const {stats} = preview;
  return [
    h('div', {class: 'send-picture'}, h(...sessionCanvas(editor, {below: 92})),
      h('div', {class: 'send-facts'}, h('b', null, plural(stats.thread_changes, 'thread change')),
        h('span', null, `${sizeText(stats.width, stats.height, unit())}, ${project.hoop.name} hoop`), h('span', null, `About ${duration(stats.minutes)}, done around ${finishTime(stats.minutes)}`))),
    h('div', {class: 'send-main'}, {choose: ChooseView, done: DoneView, phone: PhoneView}[send.view]()),
  ];
}

// Where it lies in the hoop isn't in the file: the machine puts everything into the middle.  sheet.py and checks.py say the same numbers.
function positionText() {
  const {offset} = app.editor.preview.stats;
  if (!offset) return 'There is no room to move it to the same place as here. Hoop your fabric so that the middle of the design is in the middle of the hoop.';
  const moves = [[offset[1], 'up', 'down'], [offset[0], 'left', 'right']].filter(([mm]) => mm)
    .map(([mm, before, after]) => said(`${Math.abs(mm).toFixed(0)} mm ${mm < 0 ? before : after}`));
  return moves.length ? `Move it ${moves.join(' and ')} with the arrows on its screen.` : '';
}

const IN_THE_MIDDLE = 'On the machine it starts in the middle';

function ChooseView() {
  const {editor} = app;
  const [errors, warnings] = ['error', 'warning'].map((level) => editor.preview.checks.filter((check) => check.level === level));
  const blocked = errors.length > 0 || !editor.current;
  // the same with numbers in her unit
  const position = !errors.length && positionText();
  const known = position ? [...warnings.filter(({id}) => id !== 'off-center'),
    {id: 'position', level: 'tip', title: IN_THE_MIDDLE, detail: position, item: null, fix: editor.preview.checks.find(({id}) => id === 'off-center')?.fix}] : warnings;
  const {drives, busy} = send;
  const file = machineName(send.name);
  const row = (id, name, title, text, action, onClick) => h('li', {key: id, class: 'way'}, icon(name, 24), h('div', null, h('b', null, title), h('span', null, text)),
    Button({label: busy === id ? 'One moment…' : action, disabled: blocked || Boolean(busy), onClick}));
  return [
    h('header', null, h('h2', null, 'Send to the machine')),
    editor.problem && h('div', {class: 'send-checks error', role: 'alert'}, h('p', null, 'The stitches could not be updated:'), h('p', null, editor.problem),
      Button({label: 'Try again', small: true, onClick: () => editor.stitch(true)})),
    errors.length > 0 && h('div', {class: 'send-checks error'}, h('p', null, errors.length === 1 ? 'One thing has to be fixed first:' : 'A few things have to be fixed first:'), CheckList(errors)),
    known.length > 0 && h('div', {class: 'send-checks warning'}, h('p', null, 'Good to know before you stitch:'), CheckList(known)),
    h('label', {class: 'field big'}, h('span', null, 'Name'), h('input', {
      type: 'text', value: send.name, placeholder: 'Emma bib', maxlength: 60, 'data-first': true, autocomplete: 'off', spellcheck: 'false', onInput: (event) => { send.name = event.target.value; app.update(); },
    }), h('small', null, `The machine shows it as “${file}”`)),
    h('div', {class: classes('sticks', drives?.length && 'found')},
      drives?.length ? h('ul', null, drives.map((drive) => h('li', {key: drive.id, class: classes('way', 'stick', !drive.ok && 'bad')}, icon('usb', 28),
        h('div', null, h('b', null, drive.name), h('span', {class: classes(drive.problem && 'problem')}, drive.problem || `USB stick, ${freeText(drive.free_mb)} free`)),
        Button({label: busy === drive.id ? 'Saving…' : 'Save to USB stick', kind: drive.ok ? 'primary' : '', disabled: blocked || Boolean(busy) || !drive.ok, onClick: () => saveTo('drive', drive)})))) :
        h('div', {class: 'way waiting'}, icon('usb', 28), h('div', null, h('b', null, 'Plug in your USB stick'), h('span', null, 'It appears here by itself.')))),
    h('ul', {class: 'ways'},
      row('mac', 'mac', `Save on this ${COMPUTER()}`, 'As a PES file in your downloads', 'Save', () => saveTo('mac')),
      h('li', {class: 'way', key: 'phone'}, icon('phone', 24), h('div', null, h('b', null, 'Send to your phone'), h('span', null, 'Then with Artspira to the machine, without a cable')),
        Button({label: 'Show how', disabled: blocked || Boolean(busy), onClick: () => { send.view = 'phone'; app.update(); }})),
      row('print', 'printer', 'Print the color sheet', 'All threads in order, with stabilizer and needle', 'Print', printSheet)),
    h('footer', {class: 'dialog-buttons'}, SendProblem(), (editor.busy || (busy && busy !== 'print')) && SewingLine(), editor.busy && h('span', {class: 'hint'}, 'The stitches are being updated'),
      h('span', {class: 'spacer'}), Button({label: 'Close', onClick: closeDialog})),
  ];
}

// In the footer, because that is always visible
const SendProblem = () => send.problem && h('p', {class: 'send-problem', role: 'alert'}, icon('warning', 18), send.problem);

const freeText = (megabytes) => (megabytes >= 1000 ? `${(megabytes / 1000).toFixed(megabytes < 10000 ? 1 : 0)} GB` : `${megabytes} MB`);

function AtTheMachine(where) {
  const {editor} = app;
  const fabric = fabricOf(editor.project);
  const {blocks} = editor.preview;
  const {thread_changes: changes, bobbins} = editor.preview.stats;
  const words = (text) => text[0].toLowerCase() + text.slice(1);
  const position = positionText();
  const topping = toppingOf(editor);
  const {machine_name: start, looks} = blocks[0];
  const first = looks ? `Start with the ${looks} thread, the machine calls it “${start}”. ` : isThread(start) ? `Start with ${start}. ` : `The machine calls the first step “${start}”. `;
  const others = !looks && blocks.some((block) => block.looks) && 'Some colors have other names on the machine: choose the thread by its color. ';
  const hasHints = blocks.some((block) => block.hint);
  const stops = threadSteps(editor).filter(({hint, notes}) => hint || notes.length);
  return h('ol', {class: 'steps'},
    h('li', null, h('p', null, h('b', null, `Hoop ${fabric.id === 'film' ? 'only' : 'it with'} ${words(stabilizerOf(editor))}. `),
      fabric.id === 'film' && hasHints ? 'Pieces of fabric go on top when the machine stops. ' : '', topping ? `Put ${words(topping)} on top. ` : '', `Needle: ${fabric.needle}.`)),
    h('li', null, h('p', null, where)),
    position && h('li', null, h('p', null, h('b', null, `${IN_THE_MIDDLE}. `), position)),
    h('li', null, h('p', null, h('b', null, first), others, changes ? `The machine stops ${changes === 1 ? 'once' : `${changes} times`} for the next ${hasHints ? 'step' : 'thread'}.` : 'It needs only this one thread.', ` Bobbin: ${bobbinText(bobbins)}.`)),
    stops.length > 0 && h('li', null, h('div', null, h('p', null, h('b', null, hasHints ? 'Watch out for these stops:' : 'Your notes:')), StopHints(stops))));
}

// The stops at which there is something to do with the fabric, or to remember
function StopHints(steps) {
  const lines = new Map();
  for (const {index, hint, notes} of steps) {
    const key = JSON.stringify([hint, notes]);
    lines.set(key, {hint, notes, threads: [...(lines.get(key)?.threads || []), index + 1]});
  }
  const list = (values) => (values.length > 1 ? `${values.slice(0, -1).join(', ')} and ${values.at(-1)}` : values[0]);
  return h('ul', {class: 'stops'}, [...lines].map(([key, {hint, notes, threads}]) => h('li', {key}, h('span', null, `Thread ${list(threads)}`),
    h('div', null, hint && h('span', null, hint), notes.map((note) => Note(note))))));
}

function DoneView() {
  const {file, place, safe_to_unplug: safe, note, to} = send.result;
  const name = file.replace(/\.pes$/i, '');
  const drive = to === 'drive';
  return [
    h('div', {class: 'done'}, h('span', {class: 'done-mark'}, icon('check', 30)), h('div', null, h('h2', null, drive ? `“${name}” is on ${place}` : `“${file}” is in ${place}`),
      h('p', {class: classes(safe && 'safe')}, drive ? (safe ? 'Safe to unplug' : 'Eject the stick in the Finder before you unplug it.') : 'Copy it to a USB stick, not into a folder.'), note && h('p', null, note))),
    h('h3', null, 'At the machine'),
    AtTheMachine([h('b', null, 'Plug in the stick, touch the USB sign '), `and choose ${name}.`]),
    h('footer', {class: 'dialog-buttons'}, Button({label: 'Print the color sheet', icon: 'printer', disabled: send.busy === 'print', onClick: printSheet}),
      to === 'mac' && Button({label: app.info.platform === 'darwin' ? 'Show in Finder' : 'Show the file', icon: 'folder', onClick: () => api.reveal().catch((error) => toast(error.message, {kind: 'problem'}))}),
      h('span', {class: 'spacer'}), Button({label: 'Done', kind: 'primary', ref: getFocus, onClick: closeDialog})),
  ];
}

function PhoneView() {
  const file = machineName(send.name);
  const busy = send.busy === 'mac';
  return [
    h('header', null, h('h2', null, 'Send with your phone')),
    h('ol', {class: 'steps'},
      h('li', null, h('p', null, h('b', null, `Send “${file}” to your phone `), 'with AirDrop or as a mail. Keep it in Files there.'),
        Button({label: busy ? 'One moment…' : send.shared ? 'Send it again…' : 'Send…', icon: 'share', kind: send.shared ? '' : 'primary', disabled: Boolean(send.busy), ref: getFocus, onClick: shareWithPhone})),
      h('li', null, h('p', null, h('b', null, 'Open it in Artspira: '), 'My Creations, then +, then Import external files.')),
      h('li', null, h('p', null, h('b', null, 'Tap Transfer. '), 'On the machine, touch the wireless pocket and choose the design.'))),
    h('p', {class: 'hint'}, 'Artspira is the free app from Brother. The machine and the phone have to be in the same Wi-Fi.'),
    h('h3', null, 'At the machine'),
    AtTheMachine([h('b', null, 'Touch the wireless pocket '), `and choose ${file}.`]),
    h('footer', {class: 'dialog-buttons'}, SendProblem(), Button({label: 'Back', icon: 'chevronLeft', onClick: () => { send.view = 'choose'; send.problem = ''; app.update(); }}), h('span', {class: 'spacer'}),
      Button({label: 'Done', onClick: closeDialog})),
  ];
}
