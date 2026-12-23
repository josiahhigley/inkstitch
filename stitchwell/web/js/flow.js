// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// The way through the app: opening files, projects, setting up a picture, going back

import {api} from './api.js';
import {isReadable, NOT_READABLE} from './drop.js';
import {fileOf, motifOf, rememberFiles} from './pictures.js';
import {bestArea, factorFor, freeAreas, gapFor, overlap, placeIn, placesFor, split} from './place.js';
import {copyName, Editor, itemName, newItem, newProject, pictureSettings, Session} from './session.js';
import {app, said, say, setSetting} from './state.js';
import {StylePictures} from './styles.js';
import {ask, closeDialog, closePopover, dismiss, dismissProblems, openMessages, toast} from './ui.js';
import {copy, newId, plural, round} from './util.js';

// ------------------------------------------------------------------------------------------------------- projects

function onChange(kind) {
  const {editor, stage} = app;
  if (kind === 'preview' && editor?.preview?.stats) {
    const {stats} = editor.preview;
    app.spoken = `${plural(stats.stitches, 'stitch', 'stitches')}, ${plural(stats.thread_changes, 'thread change')}`;
  }
  stage.draw();
  app.update();
}

function useEditor(project) {
  dismiss(NOT_KEPT);
  app.editor?.close();
  app.player.active && app.player.close();
  app.editor = new Editor(project, onChange);
  app.stage.setTool('select');
  setSetting('last_project', project.id);
}

export function showHoop() {
  app.setup = null;
  app.screen = 'hoop';
  app.stage.attach(app.editor, {editable: true});
  app.update();
  requestAnimationFrame(() => app.stage.root.focus({preventScroll: true}));
}

export async function openProject(id) {
  if (app.opening) return;
  app.opening = {project: id};
  app.update();
  try {
    const project = await api.project(id);
    useEditor(project);
    showHoop();
    if (project.items.length) app.editor.stitch();
  } catch (error) {
    toast(error.message, {kind: 'problem'});
    setSetting('last_project', null);
    if (app.screen !== 'start') goHome();
    else loadProjects();
  }
  opened();
}

export function startProject(name = 'Untitled') {
  useEditor({...newProject(app.settings.defaults), name});
}

export async function loadProjects() {
  try {
    const [{projects, problem}, {projects: deleted}] = await Promise.all([api.projects(), api.deletedProjects()]);
    Object.assign(app, {projects, deleted});
    // the server says it only once
    if (problem) toast(problem, {kind: 'problem', seconds: 60, stays: true});
  } catch (error) {
    app.projects = app.projects || [];
    toast(error.message, {kind: 'problem'});
  }
  app.update();
}

// then: what is done as soon as the open project is closed.  That can be after a question, and it is not done if she stays.
export async function goHome({then} = {}) {
  closePopover(false);
  closeDialog();
  const {editor} = app;
  if (editor && !await editor.flush()) {
    ask({
      title: 'Your last changes are not saved yet', text: editor.saveProblem, cancel: 'Stay here', confirm: 'Try again', action: () => goHome({then}),
      other: {label: 'Leave without them', action: () => {
        editor.close({giveUp: true});
        showStart();
        return then?.();
      }},
    });
    return;
  }
  // the button may have been pressed twice
  if (app.editor !== editor) return;
  editor?.close();
  showStart();
  await then?.();
}

// The window closes or the page is loaded again
export function leave() {
  // it keeps what was typed, for example a note
  closePopover(false);
  app.editor?.leave();
  if (app.info) api.saveSettings(app.settings).catch(() => {});
}

function showStart() {
  if (app.player.active) app.player.close();
  if (app.setup) closeSetup();
  app.editor = null;
  app.screen = 'start';
  setSetting('last_project', null);
  app.update();
  loadProjects();
}

export async function deleteProject(project) {
  try {
    await api.deleteProject(project.id);
    toast(`“${project.name}” was deleted`, {seconds: 10, action: {label: 'Undo', run: () => restoreProject(project)}});
  } catch (error) {
    toast(error.message, {kind: 'problem'});
  }
  loadProjects();
}

export async function restoreProject(project) {
  try {
    await api.restoreProject(project.id);
  } catch (error) {
    toast(error.message, {kind: 'problem'});
  }
  await loadProjects();
}

export async function duplicateProject(entry) {
  try {
    const project = await api.project(entry.id);
    const twin = {...project, id: newId(32), name: copyName(project.name)};
    await api.saveProject(twin);
    loadProjects();
    // the picture of a project is made from its stitches
    if (twin.items.length) await api.stitch(twin).catch(() => {});
  } catch (error) {
    toast(error.message, {kind: 'problem'});
  }
  loadProjects();
}

export async function renameProject(entry, name) {
  if (!name.trim() || name === entry.name) return;
  entry.name = name.trim();
  app.update();
  try {
    const project = await api.project(entry.id);
    await api.saveProject({...project, name: entry.name});
  } catch (error) {
    toast(error.message, {kind: 'problem'});
  }
  loadProjects();
}

// ---------------------------------------------------------------------------------------------------------- files

// What came while other files are still being opened, or while there is a question about them: {files, at, open}
let waiting = null;
const mustWait = () => Boolean(app.opening || app.dialog?.isAboutFiles);

function wait(files, at, open) {
  waiting = {files: [...waiting?.files || [], ...files], at: waiting ? waiting.at : at, open};
}

function openWaiting() {
  const next = waiting;
  waiting = null;
  next?.open(next.files, next.at);
}

function opened() {
  app.opening = null;
  app.update();
  openWaiting();
}

function askAboutFiles({action, other, ...question}) {
  let answer = null;
  const first = (run) => () => { answer = run(); };
  ask({
    ...question, isAboutFiles: true, action: first(action), other: {label: other.label, action: first(other.action)},
    // also after “Cancel”.  The answer comes right after it.
    onClose: () => setTimeout(async () => {
      await answer;
      openWaiting();
    }),
  });
}

// at: where they have been dropped, in mm
export async function openFiles(files, at = null) {
  files = [...files];
  if (!files.length) return;
  if (mustWait()) {
    wait(files, at, openFiles);
    return;
  }
  const unfinished = app.setup ? 'Finish this picture first, then add the next one.' : app.dialog?.stays ? 'Finish the name first, then add the file.' : '';
  if (unfinished) {
    toast(unfinished, {id: UNFINISHED});
    return;
  }
  closeDialog();
  app.opening = {files: files.map((file) => file.name)};
  dismissProblems();
  // “Undo” would put another project over what is opened now
  dismiss(NOT_KEPT);
  dismiss(UNFINISHED);
  app.update();
  try {
    const readable = await Promise.all(files.map(isReadable));
    const errors = files.filter((_, index) => !readable[index]).map(({name}) => ({name, error: NOT_READABLE}));
    const good = files.filter((_, index) => readable[index]);
    const result = good.length ? await api.upload(good) : {files: []};
    errors.push(...(result.errors || []));
    for (const {note} of result.files) if (note) toast(said(note), {seconds: 10});
    useFiles(result.files, at);
    showErrors(errors, files.length);
  } catch (error) {
    toast(error.message, {kind: 'problem', seconds: 10});
  }
  opened();
}

// Many short messages would hide each other and the hoop
function showErrors(errors, count) {
  if (errors.length < 3) for (const {name, error} of errors) toast(`${name}: ${error}`, {kind: 'problem', seconds: 10});
  // somebody is asked something about the good ones
  else if (app.dialog) toast(`These files can’t be used: ${errors.map(({name}) => name).join(', ')}`, {kind: 'problem', seconds: 15});
  else openMessages(errors.length === count ? 'These files can’t be used' : `${errors.length} of ${count} files can’t be used`, errors.map(({name, error}) => [name, error]));
}

// Files the server knows already.  The Mac app calls this for files which were opened in the Finder.
export function useFiles(files, at = null) {
  rememberFiles(files);
  const designs = files.filter((file) => file.type === 'design');
  const pictures = files.filter((file) => file.type === 'picture');
  const then = () => pictures.length && setUpPictures(pictures, at);
  if (designs.length) addDesigns(designs, {at, then, count: files.length});
  else then();
}

// then: what comes after them.  count: together with that.  anyway: also if they hide what is there
function addDesigns(files, {at = null, then, count, anyway = false}) {
  if (!app.editor) startProject();
  const {hoop} = app.editor.project;
  const items = files.map((file) => {
    // turn wide designs, so they fit
    const turned = file.width > hoop.width && file.height <= hoop.width && file.width <= hoop.height;
    const item = newItem('design', {name: file.name, file: file.id, rotation: turned ? 90 : 0});
    app.editor.scene.hints.set(item.id, {width: file.width, height: file.height});
    return item;
  });
  if (items.length > 1) arrange(items, files, hoop);
  else if (at) [items[0].x, items[0].y] = at;
  if (!moveBeside(items, app.editor) && !anyway) {
    askAboutRoom(count, {add: () => addDesigns(files, {at, then, anyway: true}), start: () => addDesigns(files, {then})});
    return;
  }
  app.editor.addItems(items, items.length > 1 ? 'Add designs' : `Add “${items[0].name}”`);
  // the project can be a new one
  showHoop();
  then();
}

// What can be seen in the hoop, without some items
export const others = (editor, ids = []) => editor.project.items.filter((item) => !item.hidden && !ids.includes(item.id));

// Something which is much smaller than what is below it is probably meant to be there, like a flower in a wreath
const SMALL_PART = 0.4;

// To the next place where the hoop is empty.  false: there is none, and they would hide what is there
function moveBeside(items, editor) {
  const there = others(editor);
  const around = editor.scene.around(items);
  if (!there.some((other) => overlap(around, editor.scene.around([other])))) return true;
  const below = editor.scene.around(there);
  const places = freeAreas(editor.project.hoop, below).filter((room) => factorFor(around, room) === 1).map((room) => placeIn(room, around, around.center));
  if (!places.length) return around.width * around.height < SMALL_PART * below.width * below.height;
  const away = (place) => Math.hypot(place.x - around.center[0], place.y - around.center[1]);
  const {x, y} = places.reduce((best, next) => (away(next) < away(best) ? next : best));
  for (const item of items) [item.x, item.y] = [round(item.x + x - around.center[0], 1), round(item.y + y - around.center[1], 1)];
  return true;
}

// Side by side in rows, so that nothing is hidden below something else
function arrange(items, files, hoop) {
  const gap = 4;
  const rows = [{width: -gap, height: 0, entries: []}];
  items.forEach((item, index) => {
    const {width: across, height: down} = files[index];
    const [width, height] = item.rotation ? [down, across] : [across, down];
    let row = rows[rows.length - 1];
    if (row.entries.length && row.width + gap + width > hoop.width) rows.push(row = {width: -gap, height: 0, entries: []});
    row.entries.push({item, x: row.width + gap + width / 2});
    row.width += gap + width;
    row.height = Math.max(row.height, height);
  });
  let y = -(rows.reduce((sum, row) => sum + row.height + gap, -gap)) / 2;
  for (const row of rows) {
    for (const {item, x} of row.entries) [item.x, item.y] = [round(x - row.width / 2, 1), round(y + row.height / 2, 1)];
    y += row.height + gap;
  }
}

// ------------------------------------------------------------------------------------------------ setting up a picture

function setUp(item, options) {
  const {editor} = app;
  const project = {...copy(editor.project), id: `setup-${newId()}`, items: [{...copy(item), x: 0, y: 0}]};
  const session = new Session(project, (kind) => {
    if (kind === 'preview') fitNewPicture();
    app.setup?.styles.follow();
    app.stage.draw();
    app.update();
  });
  closePopover(false);
  closeDialog();
  if (app.player.active) app.player.close();
  app.setup = {session, styles: new StylePictures(session), id: item.id, view: 'stitches', cropping: false, queue: [], ...options};
  app.screen = 'setup';
  app.stage.attach(session);
  const file = fileOf(item.file);
  if (file) session.scene.hints.set(item.id, motifOf(file, pictureSettings(item)));
  const known = editor.scene.known.get(item.id);
  if (known) {
    // start with the stitches which are in the hoop
    session.scene.known.set(item.id, known);
    session.scene.sync(project);
  }
  session.stitch();
  app.update();
}

function closeSetup(options) {
  const {session, styles} = app.setup;
  styles.stop();
  session.close(options);
  app.setup = null;
}

// About 4 inches wide, and not higher than what looks good in the hoop
const BEST_WIDTH = 100;
const comfortable = ({width, height}) => ({width: Math.min(BEST_WIDTH, width * 0.85), height: height * 0.8});
const widthIn = ({width, height}, room) => round(Math.min(room.width, room.height * width / height), 1);
// Pictures get asked about if there is only room for something smaller than about 2 inches
const ENOUGH = 50;
const NO_SIZE = {width: 0, height: 0};
const NO_LIMIT = {width: Infinity, height: Infinity};

const newPictureSettings = (file) => ({style: file.kind === 'photo' ? 'sketch' : 'filled'});
const middleOf = ({left, right, top, bottom}) => [(left + right) / 2, (top + bottom) / 2];
const longest = ({width, height}, room) => Math.max(width, height) * factorFor({width, height}, room);

// The size of a new picture in an empty hoop
function firstSize(file, hoop) {
  const motif = motifOf(file, newPictureSettings(file));
  const width = widthIn(motif, comfortable(hoop));
  return {width, height: width * motif.height / motif.width};
}

function setUpPictures(files, at) {
  if (!app.editor) {
    startProject();
    addPictures(files, {at, isFirst: true});
    return;
  }
  const {editor} = app;
  const there = others(editor);
  const sizes = files.map((file) => firstSize(file, editor.project.hoop));
  if (!there.length || placesBeside(editor, sizes)?.smallest >= ENOUGH) {
    addPictures(files, {at});
    return;
  }
  const together = placesTogether(editor, sizes);
  askAboutRoom(files.length, {
    canFit: Boolean(together), add: () => addPictures(files, together ? {places: together.slice(1), prepare: makeRoom(editor, together[0])} : {}),
    start: () => addPictures(files, {isFirst: true}),
  });
}

// add: to what is in the hoop.  canFit: that makes everything smaller until it fits.  start: in a new project
function askAboutRoom(count, {add, start, canFit = false}) {
  const thing = count === 1 ? 'it' : 'them';
  askAboutFiles({
    title: `Stitch ${thing} together with ${whatIsThere()}?`,
    text: canFit ? 'There is not enough room left in this hoop. Everything fits if it gets smaller, or you start a new project.' :
      `There is not enough room left in this hoop. If you add ${thing} anyway, one thing lies on top of the other until you move it.`,
    confirm: canFit ? 'Make everything fit' : 'Add anyway', other: {label: 'New project', action: () => inNewProject(start)}, action: add,
  });
}

function whatIsThere() {
  const there = others(app.editor);
  return there.length === 1 ? `“${itemName(there[0])}”` : 'what is in the hoop';
}

// The free area where the smallest one gets largest.  at: where they were dropped, that side is taken if there is enough room
function placesBeside(editor, sizes, at = null) {
  const areas = freeAreas(editor.project.hoop, editor.scene.around(others(editor)));
  const all = areas.map((room) => ({room, places: placesFor(sizes, room)})).filter(({places}) => places)
    .map(({room, places}) => ({room, places, smallest: Math.min(...sizes.map((size, index) => longest(size, places[index])))}));
  const away = ({x, y}) => Math.hypot(x - at[0], y - at[1]);
  const near = at && all.filter(({smallest}) => smallest >= ENOUGH).sort((one, two) => away(placeIn(one.room, NO_SIZE, at)) - away(placeIn(two.room, NO_SIZE, at)))[0];
  return near || all.reduce((best, next) => (!best || next.smallest > best.smallest + 0.001 ? next : best), null);
}

// The first place is for everything which is in the hoop already.  null if a design would get too small for its stitches
function placesTogether(editor, sizes) {
  const there = others(editor);
  const around = editor.scene.around(there);
  const largest = Math.max(...there.map((item) => longest(editor.scene.size([item]), NO_LIMIT)));
  const [room] = freeAreas(editor.project.hoop, null);
  let best = null;
  for (const [first, second] of split(room, there.length / (there.length + sizes.length))) {
    const places = placesFor(sizes, second);
    const factor = factorFor(around, first);
    const smallest = places && Math.min(largest * factor, ...sizes.map((size, index) => longest(size, places[index])));
    if (places && factor >= app.stage.resizeLimits(there).low && (!best || smallest > best.smallest)) best = {places: [first, ...places], smallest};
  }
  return best?.places;
}

// Moves everything there is to this place
function makeRoom(editor, place) {
  const ids = others(editor).map(({id}) => id);
  const around = editor.scene.around(others(editor));
  const [[x, y], [left, top]] = [around.center, middleOf(place)];
  return (project) => {
    for (const item of project.items.filter(({id}) => ids.includes(id))) {
      editor.scale(item, factorFor(around, place), x, y);
      item.x = round(item.x + left - x);
      item.y = round(item.y + top - y);
    }
  };
}

async function inNewProject(start) {
  const {editor} = app;
  if (!await editor.flush()) {
    toast(editor.saveProblem, {kind: 'problem'});
    return;
  }
  if (app.editor !== editor || app.setup) return;
  startProject();
  start();
}

// Files from the Finder.  Whoever opens one there wants to see it, and not to change what is in the hoop.
// isStart: the app was started with them
export function openFromFinder(files, isStart = false) {
  const {editor, dialog} = app;
  const alone = () => goHome({then: () => openFiles(files)});
  if (dialog?.fromFinder) {
    // the same question about all of them
    files = [...dialog.fromFinder, ...files];
  } else if (mustWait()) {
    wait(files, null, (all) => openFromFinder(all, isStart));
    return;
  }
  if (!editor?.project.items.length || app.setup || dialog?.stays) {
    openFiles(files);
  } else if (isStart) {
    alone();
  } else {
    closeDialog();
    const [thing, name] = files.length === 1 ? ['it', `“${files[0].name}”`] : ['them', `${files.length} files`];
    askAboutFiles({
      fromFinder: files, title: `Open ${name} in a new project?`, text: `Or add ${thing} to “${editor.project.name}”, which is open now.`,
      confirm: 'New project', action: alone, other: {label: `Add ${thing} here`, action: () => openFiles(files)},
    });
  }
}

// New pictures are in the project and saved before their settings are chosen, so none is lost when the app is closed.
// isFirst: the project was only started for these pictures.  prepare: changes the project before
function addPictures(files, {at = null, isFirst = false, places = null, prepare = null}) {
  const {editor} = app;
  const {hoop} = editor.project;
  const sizes = files.map((file) => firstSize(file, hoop));
  if (files.length > 1 || others(editor).length) places ??= placesBeside(editor, sizes, at)?.places;
  const items = files.map((file, index) => {
    const place = places?.[index];
    const factor = place ? factorFor(sizes[index], place) : 1;
    const size = {width: round(sizes[index].width * factor, 1), height: sizes[index].height * factor};
    const point = files.length === 1 && at ? at : place ? middleOf(place) : [0, 0];
    const item = newItem('picture', {name: file.name, file: file.id, settings: newPictureSettings(file), width: size.width, ...placeIn(place || freeAreas(hoop, null)[0], size, point)});
    editor.scene.hints.set(item.id, size);
    editor.rooms.set(item.id, place ? {width: Math.min(BEST_WIDTH, place.width), height: place.height} : comfortable(hoop));
    return item;
  });
  editor.addItems(items, items.length > 1 ? 'Add pictures' : `Add “${itemName(items[0])}”`, {when: 'no', prepare});
  setUpNew(items.map((item) => item.id), isFirst);
}

function setUpNew([id, ...queue], isFirst) {
  setUp(app.editor.item(id), {isNew: true, isFirst, queue, room: app.editor.rooms.get(id)});
}

// Nobody knows how much of a photo is left when its background is removed, so only the first stitches tell whether there is room for them
function fitNewPicture() {
  const {setup} = app;
  if (!setup?.isNew || setup.fitted) return;
  setup.fitted = true;
  const [item] = setup.session.project.items;
  const size = setup.session.preview.items[item.id];
  const width = size?.height && round(item.width * widthIn(size, setup.room) / size.width, 1);
  if (width && width < 0.95 * item.width) changePicture((picture) => { picture.width = width; });
}

// The part which is used gets as much room as the whole picture had, so what is in it gets larger
export function cropPicture(crop) {
  const {setup} = app;
  setup.fitted = false;
  changePicture((picture, settings) => {
    picture.settings = {...settings, crop};
    picture.width = widthIn(motifOf(fileOf(picture.file) || {width: 1, height: 1}, picture.settings), setup.room);
  });
}

// In its final size it may have no room any more where it is
function settle(editor, id) {
  const item = editor.item(id);
  const {hoop} = editor.project;
  const box = editor.scene.around([item]);
  const rest = others(editor, [id]);
  const isFree = !rest.some((other) => overlap(box, editor.scene.around([other])));
  const beside = !isFree && bestArea(freeAreas(hoop, editor.scene.around(rest)), box);
  const room = beside && factorFor(box, beside) === 1 ? beside : freeAreas(hoop, null)[0];
  const {x, y} = placeIn(room, box, box.center);
  return {x: round(item.x + x - box.center[0], 1), y: round(item.y + y - box.center[1], 1)};
}

// Where things have the most room beside the rest.  If the rest is in the way there, it makes room.
// patience: so much smaller they may be before the rest is moved
function besideTheRest(editor, items, rest, patience) {
  const {hoop} = editor.project;
  const own = new Set(items.map(({id}) => id));
  const [box, around] = [editor.scene.around(items), editor.scene.around(rest)];
  const [left, top] = around.center;
  const [whole] = freeAreas(hoop, null);
  let [room, factor, across, down] = [null, 0, 0, 0];
  for (const [x, y] of [[left, top], [left, -hoop.height], [left, hoop.height], [-hoop.width, top], [hoop.width, top]]) {
    const place = placeIn(whole, around, [x, y]);
    const [dx, dy] = x === left && y === top ? [0, 0] : [place.x - left, place.y - top];
    const best = bestArea(freeAreas(hoop, moved(around, dx, dy)), box);
    if (best && factorFor(box, best) > factor + patience) [room, factor, across, down] = [best, factorFor(box, best), dx, dy];
  }
  if (factor < 1) {
    // one large area isn't free, but there can be a gap between the others
    const gap = gapFor(hoop, box, rest.map((item) => editor.scene.around([item])));
    if (gap) {
      return {factor: 1, isMoved: false, move: (target) => {
        target.x = round(target.x + gap.x - box.center[0]);
        target.y = round(target.y + gap.y - box.center[1]);
      }};
    }
  }
  if (!room) return {factor: 0};
  const size = {width: box.width * factor, height: box.height * factor};
  const [from, to] = [box.center, placeIn(room, size, box.center)];
  // what has moved anyway can be in the middle together: the machine stitches it there
  const isMoved = across || down;
  const [x, y] = isMoved ? middleOf(bothOf(moved(around, across, down), {
    left: to.x - size.width / 2, right: to.x + size.width / 2, top: to.y - size.height / 2, bottom: to.y + size.height / 2})) : [0, 0];
  return {factor, isMoved, move: (target) => {
    const isIt = own.has(target.id);
    if (isIt && factor < 1) editor.scale(target, factor, ...from);
    target.x = round(target.x - x + (isIt ? to.x - from[0] : across));
    target.y = round(target.y - y + (isIt ? to.y - from[1] : down));
  }};
}

// The steps of a copy are the same, also before its own stitches are there
export const isMadeInSteps = (editor, {file}) => Boolean(file) && editor.project.items.some((item) => (
  item.file === file && Boolean(editor.preview?.items[item.id]?.steps?.length)));

const isCopy = (one, other) => one.type === other.type && one.file === other.file && one.settings.text === other.settings.text;
const liesOn = (editor, one, other) => overlap(editor.scene.around([one]), editor.scene.around([other]));

// What lies on something, for example on a tag: also what is hidden or reaches a little over its edge
function whatIsOn(editor, below) {
  const around = editor.scene.around([below]);
  const all = editor.project.items;
  const isOn = (item) => {
    const box = editor.scene.around([item]);
    return box.width * box.height < SMALL_PART * around.width * around.height && overlap(box, around);
  };
  const later = all.slice(all.indexOf(below) + 1);
  // copies which are on top of each other: what follows the next one belongs to it
  const next = later.findIndex((item) => isCopy(item, below) && liesOn(editor, item, below));
  return (next < 0 ? later : later.slice(0, next)).filter(isOn);
}

// The same, and what has to be stitched on a tag because it doesn't fit beside its edge
export function whatBelongsTo(editor, below) {
  const {items} = editor.project;
  const onIt = new Set(whatIsOn(editor, below));
  const hasTwin = items.some((other) => other !== below && isCopy(other, below) && liesOn(editor, other, below));
  return items.filter((other) => onIt.has(other) || !hasTwin && editor.preview?.items[other.id]?.on_applique?.applique === below.id);
}

// To where nothing else is, for something which lies on top of other things
export function placeFreely(item) {
  const {editor} = app;
  const isTag = isMadeInSteps(editor, item);
  const beside = (items) => others(editor, items.map(({id}) => id));
  // a tag takes along what is stitched on it, and its size is right for the fabric
  const group = [item, ...(isTag ? whatBelongsTo(editor, item) : [])];
  // if there is nothing else in the hoop, these are the things it lies on
  const items = beside(group).length ? group : [item];
  const rest = beside(items);
  // rather a little smaller than everything somewhere else
  const {factor, isMoved, move} = besideTheRest(editor, items, rest, isTag ? 0 : 0.1);
  if (factor < (isTag ? 1 : Math.max(0.5, app.stage.resizeLimits(items).low))) {
    toast('There is not enough room beside it. Make something smaller first, or use a new project.');
    return;
  }
  editor.edit('Move to a free place', isMoved ? editor.project.items : items, move);
}

// The copy of a tag has to be beside it: both are made at the same time, and their fabric needs room.  Returns the copies.
export function duplicate(items = app.editor.selected, label = 'Duplicate') {
  const {editor} = app;
  const rest = others(editor);
  const isTag = (item) => !item.hidden && isMadeInSteps(editor, item) && !editor.preview?.items[item.id]?.on_applique;
  if (items.some(isTag) && rest.length) {
    const copies = editor.copies(items);
    const {factor, isMoved, move} = besideTheRest(editor, copies, rest, 0);
    if (factor === 1) {
      copies.forEach(move);
      const ids = new Set(isMoved ? editor.project.items.map(({id}) => id) : []);
      editor.addItems(copies, label, {prepare: (project) => project.items.filter(({id}) => ids.has(id)).forEach(move)});
      return copies;
    }
  }
  const copies = editor.copies(items, 6);
  if (copies.length) editor.addItems(copies, label);
  return copies;
}

const moved = ({left, top, right, bottom}, x, y) => ({left: left + x, top: top + y, right: right + x, bottom: bottom + y});
const bothOf = (one, two) => ({
  left: Math.min(one.left, two.left), top: Math.min(one.top, two.top), right: Math.max(one.right, two.right), bottom: Math.max(one.bottom, two.bottom)});

export function adjustPicture(item) {
  const {width, height} = motifOf(fileOf(item.file) || {width: 1, height: 1}, pictureSettings(item));
  setUp(item, {isNew: false, before: item, room: {width: item.width, height: item.width * height / width}});
}

// Whether the picture is different from the one in the hoop
export const isAdjusted = ({before, session: {project: {items: [item]}}}) => Boolean(before) && (
  item.width !== before.width || JSON.stringify(pictureSettings(item)) !== JSON.stringify(pictureSettings(before)));

export function changePicture(change, options = {}) {
  const {session, isNew, id} = app.setup;
  const project = copy(session.project);
  const [picture] = project.items;
  change(picture, pictureSettings(picture));
  session.setProject(project, options.when || 'now');
  if (isNew) app.editor.keep(id, {settings: picture.settings, width: picture.width});
}

// Pictures she only tried out: she has not deleted anything, so they are not shown as deleted projects
const MOST_NOT_USED = 500;
const [NOT_KEPT, UNFINISHED] = ['not-kept', 'unfinished'];
export const isNotUsed = ({id}) => Boolean(app.settings.not_used?.includes(id));

async function useAgain(id) {
  setSetting('not_used', app.settings.not_used.filter((other) => other !== id));
  await restoreProject({id});
  await openProject(id);
}

export async function cancelSetup() {
  const {editor, setup} = app;
  if (!setup) return;
  const {id, isNew, isFirst, queue} = setup;
  if (isNew && isFirst && editor.project.items.length === 1) {
    if (setup.leaving) return;
    setup.leaving = true;
    // The project was only made for this picture.  It goes to the trash with it, because she may have pressed the wrong button.
    editor.close({giveUp: true});
    await editor.saving;
    const {id: project, name} = editor.project;
    setSetting('not_used', [...(app.settings.not_used || []), project].slice(-MOST_NOT_USED));
    await api.deleteProject(project).catch(() => {});
    showStart();
    toast(`“${name}” was not kept`, {id: NOT_KEPT, seconds: 10, action: {label: 'Undo', run: () => useAgain(project)}});
    return;
  }
  closeSetup();
  if (isNew) editor.takeBack(id);
  if (queue.length) setUpNew(queue, isFirst);
  else showHoopAgain();
}

function showHoopAgain() {
  showHoop();
  if (app.editor.project.items.length) app.editor.stitch();
}

export function finishSetup() {
  const {editor, setup} = app;
  if (!setup) return;
  const {session, id, isNew, isFirst, queue} = setup;
  const [picture] = session.project.items;
  const known = session.scene.known.get(id);
  const hint = session.scene.hints.get(id);
  // The stitches may not be ready yet, then the hoop waits for them
  if (session.busy) editor.started = session.busy.since;
  if (known) editor.scene.known.set(id, known);
  if (hint) editor.scene.hints.set(id, hint);
  for (const key of session.converted) editor.converted.add(key);
  closeSetup({needed: true});
  // colors which were chosen stay as far as they still exist
  const {settings, width} = picture;
  if (isNew) {
    editor.keep(id, {settings, width});
    if (others(editor, [id]).length || editor.item(id).x || editor.item(id).y) editor.keep(id, settle(editor, id));
  } else editor.edit('Adjust picture', [picture], (item) => Object.assign(item, {settings, width}));
  if (queue.length) setUpNew(queue, isFirst);
  else {
    showHoopAgain();
    say('Added to the hoop');
  }
}

export function confirmDelete(project) {
  ask({title: `Delete “${project.name}”?`, text: 'You can put it back later, it stays in “Deleted projects”.', confirm: 'Delete', danger: true, action: () => deleteProject(project)});
}
