// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// From the hoop to the machine: USB stick, this Mac, the phone, and the color sheet on paper

import {api} from './api.js';
import {bobbinText, finishTime} from './details.js';
import {classes, h} from './dom.js';
import {icon} from './icons.js';
import {CheckList} from './panel.js';
import {sessionCanvas} from './snapshot.js';
import {app, fabricOf, stabilizerOf, unit} from './state.js';
import {Button, closeDialog, openDialog, SewingLine, toast} from './ui.js';
import {duration, plural, sizeText} from './util.js';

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
    const page = new DOMParser().parseFromString(await api.sheet(editor.project), 'text/html');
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

function ChooseView() {
  const {editor} = app;
  const [errors, warnings] = ['error', 'warning'].map((level) => editor.preview.checks.filter((check) => check.level === level));
  const blocked = errors.length > 0 || !editor.current;
  const {drives, busy} = send;
  const file = machineName(send.name);
  const row = (id, name, title, text, action, onClick) => h('li', {key: id, class: 'way'}, icon(name, 24), h('div', null, h('b', null, title), h('span', null, text)),
    Button({label: busy === id ? 'One moment…' : action, disabled: blocked || Boolean(busy), onClick}));
  return [
    h('header', null, h('h2', null, 'Send to the machine')),
    editor.problem && h('div', {class: 'send-checks error', role: 'alert'}, h('p', null, 'The stitches could not be updated:'), h('p', null, editor.problem),
      Button({label: 'Try again', small: true, onClick: () => editor.stitch(true)})),
    errors.length > 0 && h('div', {class: 'send-checks error'}, h('p', null, errors.length === 1 ? 'One thing has to be fixed first:' : 'A few things have to be fixed first:'), CheckList(errors)),
    warnings.length > 0 && h('div', {class: 'send-checks warning'}, h('p', null, 'Good to know before you stitch:'), CheckList(warnings)),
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
    send.problem && h('p', {class: 'send-problem', role: 'alert'}, icon('warning', 18), send.problem),
    h('footer', {class: 'dialog-buttons'}, (editor.busy || (busy && busy !== 'print')) && SewingLine(), editor.busy && h('span', {class: 'hint'}, 'The stitches are being updated'),
      h('span', {class: 'spacer'}), Button({label: 'Close', onClick: closeDialog})),
  ];
}

const freeText = (megabytes) => (megabytes >= 1000 ? `${(megabytes / 1000).toFixed(megabytes < 10000 ? 1 : 0)} GB` : `${megabytes} MB`);

function AtTheMachine(first) {
  const {editor} = app;
  const fabric = fabricOf(editor.project);
  const [block] = editor.preview.blocks;
  const {thread_changes: changes, bobbins} = editor.preview.stats;
  const words = (text) => text[0].toLowerCase() + text.slice(1);
  return h('ol', {class: 'steps'},
    h('li', null, h('p', null, h('b', null, `Hoop it with ${words(stabilizerOf(editor))}. `), fabric.topping ? `Put ${words(fabric.topping).replace(' for small letters', '')} on top. ` : '', `Needle: ${fabric.needle}.`)),
    h('li', null, h('p', null, first)),
    h('li', null, h('p', null, h('b', null, `Start with ${block.machine_name}. `), changes ? `The machine stops ${changes === 1 ? 'once' : `${changes} times`} for the next thread.` : 'It needs only this one thread.', ` Bobbin: ${bobbinText(bobbins)}.`)));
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
      h('span', {class: 'spacer'}), Button({label: 'Done', kind: 'primary', 'data-first': true, onClick: closeDialog})),
  ];
}

function PhoneView() {
  const file = machineName(send.name);
  const busy = send.busy === 'mac';
  return [
    h('header', null, h('h2', null, 'Send with your phone')),
    h('ol', {class: 'steps'},
      h('li', null, h('p', null, h('b', null, `Send “${file}” to your phone `), 'with AirDrop or as a mail. Keep it in Files there.'),
        Button({label: busy ? 'One moment…' : send.shared ? 'Send it again…' : 'Send…', icon: 'share', kind: send.shared ? '' : 'primary', disabled: Boolean(send.busy), onClick: shareWithPhone})),
      h('li', null, h('p', null, h('b', null, 'Open it in Artspira: '), 'My Creations, then +, then Import external files.')),
      h('li', null, h('p', null, h('b', null, 'Tap Transfer. '), 'On the machine, touch the wireless pocket and choose the design.'))),
    h('p', {class: 'hint'}, 'Artspira is the free app from Brother. The machine and the phone have to be in the same Wi-Fi.'),
    h('h3', null, 'At the machine'),
    AtTheMachine([h('b', null, 'Touch the wireless pocket '), `and choose ${file}.`]),
    send.problem && h('p', {class: 'send-problem', role: 'alert'}, icon('warning', 18), send.problem),
    h('footer', {class: 'dialog-buttons'}, Button({label: 'Back', icon: 'chevronLeft', onClick: () => { send.view = 'choose'; send.problem = ''; app.update(); }}), h('span', {class: 'spacer'}),
      Button({label: 'Done', onClick: closeDialog})),
  ];
}
