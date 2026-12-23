// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Her own words about a thread: which fabric comes next, or whose spool it is.  They belong to the color or the step of the design, like its
// thread, so they are at the right place after the list has changed.

import {h} from './dom.js';
import {icon} from './icons.js';
import {itemName} from './session.js';
import {app} from './state.js';
import {Button, closePopover, openPopover, Segmented} from './ui.js';
import {noteOf, plainColor, shorten} from './util.js';

const LONGEST = 80;
// so much of a note is shown in a menu
const SHORT = 26;

const oneLine = (text) => shorten(text.replace(/\s+/g, ' ').trim(), LONGEST);
const inMenu = (note) => (note.length > SHORT ? `${shorten(note, SHORT).trim()}…` : note);

export const Note = (note, props = {}) => h('span', {class: 'own-note', key: note, ...props}, icon('pencil', 14), h('span', null, note));

export function writeNote(editor, uses, text) {
  const note = oneLine(text);
  if (uses.every(({item, source}) => noteOf(editor.item(item) || {}, source) === note)) return;
  editor.change(note ? 'Write a note' : 'Remove the note', (project) => {
    for (const {item, source} of uses) {
      const target = project.items.find(({id}) => id === item);
      if (!target) continue;
      target.notes = {...target.notes, [source]: note};
      // the empty one is only needed if there is another one for all steps with this color
      if (!note && !target.notes[plainColor(source)]) delete target.notes[source];
    }
    // nothing about the stitches has changed
  }, {when: 'no'});
}

// For the menu of a row.  With several notes in it, for example the ones of two copies, each of them is changed for itself.
export function noteEntries(step, open) {
  const {notes} = step;
  if (notes.length > 1) return notes.map((note) => ({label: `Change the note “${inMenu(note)}”…`, action: () => open(note)}));
  return [{label: notes.length ? 'Change the note…' : 'Write a note…', action: () => open(notes[0])}];
}

// number: of the thread in the list, before: the note which is changed
export function openNote(anchor, step, number, before = '') {
  const {editor} = app;
  const all = step.notes.length > 1 ? step.uses.filter(({item, source}) => noteOf(editor.item(item), source) === before) : step.uses;
  const some = all.filter(({item}) => editor.selection.has(item));
  const count = (uses) => new Set(uses.map(({item}) => item)).size;
  const hasChoice = some.length > 0 && count(some) < count(all);
  // like in the thread picker, but not for a copy which is selected together with what lies on it: both copies are made in the same way
  let where = hasChoice && editor.selection.size === 1 && some.every(({item, source}) => noteOf(editor.item(item), source) === before) ? 'some' : 'all';
  const places = [['all', count(all) === 2 ? 'Both' : 'All of them'], ['some', `Only ${nameOf(some, all)}`]];
  let text = before;
  // whoever only looks at it changes nothing
  let isChanged = false;
  openPopover({
    anchor, side: 'left', label: `Note for thread ${number}`, width: 292,
    onClose: () => isChanged && writeNote(editor, where === 'some' ? some : all, text),
    content: () => h('div', {class: 'note-form'},
      h('h3', null, `Your note for thread ${number}`),
      hasChoice && Segmented({label: 'Where', value: where, compact: true, options: places, onChange: (value) => { where = value; isChanged = true; app.update(); }}),
      h('label', {class: 'field'}, h('textarea', {
        rows: 2, value: text, maxlength: LONGEST, placeholder: 'gingham, not the cream', 'aria-label': 'Note', 'data-first': true, autocomplete: 'off', spellcheck: 'false',
        onInput: (event) => { text = event.target.value; isChanged = true; },
        onKeydown: (event) => {
          if (event.key === 'Escape') isChanged = false;
          if (event.key !== 'Enter' || event.isComposing) return;
          // the button which gets the focus back would take the key as a click
          event.preventDefault();
          closePopover();
        },
      })),
      h('div', {class: 'note-foot'}, h('p', {class: 'hint'}, 'You see it again at the machine and on the color sheet.'), Button({label: 'Done', small: true, onClick: () => closePopover()}))),
  });
}

// Copies have the same name
function nameOf(some, all) {
  const names = (uses) => [...new Set(uses.map(({item}) => itemName(app.editor.item(item))))];
  const others = names(all.filter((use) => !some.includes(use)));
  const own = names(some);
  if (own.some((name) => others.includes(name))) return own.length > 1 ? 'the selected ones' : 'the selected one';
  return own.map((name) => `“${name}”`).join(', ');
}
