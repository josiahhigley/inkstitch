// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// The way through the app: opening files, projects, setting up a picture, going back

import {api} from './api.js';
import {copyName, Editor, itemName, newItem, newProject, pictureSettings, Session} from './session.js';
import {app, say, setSetting} from './state.js';
import {ask, closeDialog, closePopover, dismissProblems, toast} from './ui.js';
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
  app.opening = null;
  app.update();
}

export function startProject(name = 'Untitled') {
  useEditor({...newProject(app.settings.defaults), name});
}

export async function loadProjects() {
  try {
    const [{projects}, {projects: deleted}] = await Promise.all([api.projects(), api.deletedProjects()]);
    Object.assign(app, {projects, deleted});
  } catch (error) {
    app.projects = app.projects || [];
    toast(error.message, {kind: 'problem'});
  }
  app.update();
}

export async function goHome() {
  closePopover(false);
  closeDialog();
  const {editor} = app;
  if (editor && !await editor.flush()) {
    ask({
      title: 'Your last changes are not saved yet', text: editor.saveProblem, cancel: 'Stay here', confirm: 'Try again', action: goHome,
      other: {label: 'Leave without them', action: () => {
        editor.close({giveUp: true});
        showStart();
      }},
    });
    return;
  }
  // the button may have been pressed twice
  if (app.editor !== editor) return;
  editor?.close();
  showStart();
}

function showStart() {
  if (app.player.active) app.player.close();
  if (app.setup) app.setup.session.close();
  app.setup = null;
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

// at: where they have been dropped, in mm
export async function openFiles(files, at = null) {
  files = [...files];
  if (!files.length || app.opening) return;
  const unfinished = app.setup ? 'Finish this picture first, then add the next one.' : app.dialog?.stays ? 'Finish the name first, then add the file.' : '';
  if (unfinished) {
    toast(unfinished);
    return;
  }
  closeDialog();
  app.opening = {files: files.map((file) => file.name)};
  dismissProblems();
  app.update();
  try {
    const result = await api.upload(files);
    for (const {name, error} of result.errors || []) toast(`${name}: ${error}`, {kind: 'problem', seconds: 10});
    for (const {note} of result.files) if (note) toast(note, {seconds: 10});
    useFiles(result.files, at);
  } catch (error) {
    toast(error.message, {kind: 'problem', seconds: 10});
  }
  app.opening = null;
  app.update();
}

// Files the server knows already.  The Mac app calls this for files which were opened in the Finder.
export function useFiles(files, at = null) {
  const designs = files.filter((file) => file.type === 'design');
  const pictures = files.filter((file) => file.type === 'picture');
  if (designs.length) addDesigns(designs, at);
  if (pictures.length) setUpPictures(pictures, at);
}

function addDesigns(files, at) {
  if (!app.editor) startProject();
  const {hoop} = app.editor.project;
  const items = files.map((file) => {
    // turn wide designs, so they fit
    const turned = file.width > hoop.width && file.height <= hoop.width && file.width <= hoop.height;
    const item = newItem('design', {name: file.name, file: file.id, rotation: turned ? 90 : 0});
    app.editor.scene.hints.set(item.id, {width: file.width, height: file.height});
    return item;
  });
  if (at && items.length === 1) [items[0].x, items[0].y] = at;
  else if (items.length > 1) arrange(items, files, hoop);
  app.editor.addItems(items, items.length > 1 ? 'Add designs' : `Add “${items[0].name}”`);
  if (app.screen !== 'hoop') showHoop();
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
  const base = app.editor?.project || newProject(app.settings.defaults);
  const project = {...copy(base), id: `setup-${newId()}`, items: [{...copy(item), x: 0, y: 0}]};
  const session = new Session(project, () => {
    app.stage.draw();
    app.update();
  });
  closePopover(false);
  closeDialog();
  if (app.player.active) app.player.close();
  app.setup = {session, id: item.id, original: item, view: 'stitches', cropping: false, queue: [], ...options};
  app.screen = 'setup';
  app.stage.attach(session);
  if (options.file) session.scene.hints.set(item.id, {width: options.file.width, height: options.file.height});
  const known = app.editor?.scene.known.get(item.id);
  if (known) {
    // start with the stitches which are in the hoop
    session.scene.known.set(item.id, known);
    session.scene.sync(project);
  }
  session.stitch();
  app.update();
}

function setUpPictures(files, at) {
  const [file, ...queue] = files;
  // about 4 inches wide, and not higher than what looks good in the hoop
  const {hoop} = app.editor?.project || newProject(app.settings.defaults);
  const width = round(Math.min(100, hoop.width * 0.85, hoop.height * 0.8 * file.width / file.height), 1);
  setUp(newItem('picture', {name: file.name, file: file.id, width}), {file, queue, at, isNew: true});
}

export function adjustPicture(item) {
  setUp(item, {file: null, isNew: false});
}

export function changePicture(change, options = {}) {
  const {session} = app.setup;
  const project = copy(session.project);
  change(project.items[0], pictureSettings(project.items[0]));
  session.setProject(project, options.when || 'now');
}

export function cancelSetup() {
  const {setup} = app;
  setup.session.close();
  app.setup = null;
  if (setup.queue.length) setUpPictures(setup.queue, setup.at);
  else if (app.editor) showHoop();
  else goHome();
}

export function finishSetup() {
  const {setup} = app;
  const [picture] = setup.session.project.items;
  const {session} = setup;
  const known = session.scene.known.get(setup.id);
  if (!app.editor) startProject();
  const {editor} = app;
  // The stitches may not be ready yet, then the hoop waits for them
  if (session.busy) editor.started = session.busy.since;
  const hint = session.scene.hints.get(setup.id);
  if (hint) editor.scene.hints.set(setup.id, hint);
  session.close({needed: true});
  for (const key of setup.session.converted) editor.converted.add(key);
  if (setup.isNew) {
    const [x, y] = setup.at || [0, 0];
    if (known) editor.scene.known.set(setup.id, known);
    editor.addItems([{...picture, x, y}], `Add “${itemName(picture)}”`);
  } else {
    if (known) editor.scene.known.set(setup.id, known);
    editor.edit('Adjust picture', [picture], (item) => {
      // colors which were chosen stay as far as they still exist
      item.settings = picture.settings;
      item.width = picture.width;
    });
  }
  setup.isNew = false;
  if (setup.queue.length) setUpPictures(setup.queue, null);
  else {
    showHoop();
    say('Added to the hoop');
  }
}

export function confirmDelete(project) {
  ask({title: `Delete “${project.name}”?`, text: 'You can put it back later, it stays in “Deleted projects”.', confirm: 'Delete', danger: true, action: () => deleteProject(project)});
}
