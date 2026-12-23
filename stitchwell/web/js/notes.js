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
import {calledIn, isCalledLike} from './threads.js';
import {Button, closePopover, openPopover, Segmented} from './ui.js';
import {capital, listed, noteOf, plainColor, shorten} from './util.js';

const LONGEST = 80;
// so much of a note is shown in a menu
const SHORT = 26;

const oneLine = (text) => shorten(text.replace(/\s+/g, ' ').trim(), LONGEST);
const inMenu = (note) => (note.length > SHORT ? `${shorten(note, SHORT).trim()}…` : note);

export const Note = ({text, about}, props = {}) => h('span', {class: 'own-note', key: text, ...props}, icon('pencil', 14),
  h('span', null, about && h('i', null, `${capital(about)}: `), text));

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

const isSelected = ({item}) => app.editor.selection.has(item);
const textOf = ({item, source}) => noteOf(app.editor.item(item) || {}, source);

// A motif in the row with the step of a tag has the note of this step as long as it has none of its own
const textIn = (step, use) => textOf(use) || (step.main.includes(use) ? '' : step.notes.find(({about}) => !about)?.text || '');

// For the menu of a row, which is about what is selected, like the thread picker.  With several notes, for example the ones of two copies,
// each of them is changed for itself.
export function noteEntries(step, open) {
  const some = step.uses.filter(isSelected);
  const texts = step.notes.map(({text}) => text).filter((text) => !some.length || some.some((use) => textIn(step, use) === text));
  if (texts.length > 1) return texts.map((text) => ({label: `Change the note “${inMenu(text)}”…`, action: () => open(text)}));
  return [{label: texts.length ? 'Change the note…' : 'Write a note…', action: () => open(texts[0])}];
}

// before: the note which is changed.  Whatever has another one in this row keeps it.
export function openNote(anchor, steps, step, before = '') {
  const {editor} = app;
  const same = step.uses.filter((use) => textIn(step, use) === before);
  const some = same.filter(isSelected);
  // The motif on a tag doesn't get a note for the whole row, because later it would have it at a stop of its own, too
  const all = same.filter((use) => step.main.includes(use) || textOf(use));
  const itemsOf = (uses) => editor.project.items.filter(({id}) => uses.some(({item}) => item === id));
  const isForRow = (uses) => step.main.every(({item}) => uses.some((use) => use.item === item));
  // or it is for a motif, and then for all copies of it
  const isCopy = (use) => some.some(({item, source}) => source === use.source && isCalledLike(editor.preview, {id: item}, {id: use.item}));
  const copies = isForRow(all) ? all : same.filter(isCopy);
  const hasChoice = some.length > 0 && !isForRow(some) && (isForRow(all) || copies.length > some.length);
  // like in the thread picker
  let uses = some.length && !isForRow(some) ? some : all;
  const places = [['all', new Set((isForRow(all) ? same : copies).map(({item}) => item)).size === 2 ? 'Both' : 'All of them'], ['some', `Only ${nameOf(some, same)}`]];
  const threads = () => {
    // outside of an applique a color which comes back has the same note at each of its stops
    const numbers = steps.flatMap((other, index) => (other.uses.some((use) => uses.some(({item, source}) => item === use.item && source === use.source)) ? index + 1 : []));
    return `${numbers.length > 1 ? 'threads' : 'thread'} ${listed(numbers)}`;
  };
  let text = before;
  // whoever only looks at it changes nothing
  let isChanged = false;
  openPopover({
    anchor, side: 'left', label: `Note for ${threads()}`, width: 292,
    onClose: () => isChanged && writeNote(editor, uses, text),
    content: () => h('div', {class: 'note-form'},
      h('h3', null, `Your note for ${threads()}`),
      hasChoice ? Segmented({
        label: 'Where', value: uses === some ? 'some' : 'all', compact: true, options: places, onChange: (value) => { uses = value === 'some' ? some : copies; isChanged = true; app.update(); },
      }) : !isForRow(uses) && h('p', {class: 'hint'}, `Only for ${calledIn(editor.preview, itemsOf(uses), itemsOf(step.uses))}`),
      h('label', {class: 'field'}, h('textarea', {
        rows: 3, value: text, maxlength: LONGEST, placeholder: 'gingham, not the cream', 'aria-label': 'Note', 'data-first': true, autocomplete: 'off', spellcheck: 'false',
        onInput: (event) => { text = event.target.value; isChanged = true; },
        onKeydown: (event) => {
          if (event.key !== 'Enter' || event.isComposing) return;
          // the button which gets the focus back would take the key as a click
          event.preventDefault();
          closePopover();
        },
      })),
      h('div', {class: 'note-foot'}, h('p', {class: 'hint'}, 'You see it again after sending and on the printed color sheet.'), Button({label: 'Done', small: true, onClick: () => closePopover()}))),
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
