// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

// Tests of the page without a browser.  test_page.py runs them, because the modules have to be copied first.
// h() makes plain descriptions of the elements, so what is on the screen can be read and clicked without drawing it.

import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {afterEach, beforeEach, test} from 'node:test';

const {PAGE} = process.env;
// see from_python in test_page.py
const PYTHON = JSON.parse(readFileSync(`${PAGE}/../python.json`, 'utf8'));
const nothing = () => {};
const element = () => ({focus: nothing, setAttribute: nothing, classList: {contains: () => false}});
// The page paints the fabrics itself
const pen = {createImageData: (width, height) => ({data: new Uint8ClampedArray(4 * width * height)}), putImageData: nothing};
const canvas = () => ({getContext: () => pen, toDataURL: () => '', setAttribute: nothing});

globalThis.document = {
  querySelector: () => null, querySelectorAll: () => [], documentElement: element(), activeElement: element(), addEventListener: nothing, createElement: canvas,
};
globalThis.window = globalThis;
// the one of Node takes gigabytes of address space
globalThis.FormData = class { append() {} };
globalThis.addEventListener = nothing;
globalThis.matchMedia = () => ({matches: false, addEventListener: nothing});
globalThis.Element = class {};
globalThis.requestAnimationFrame = (action) => setTimeout(action, 0);
if (!globalThis.navigator) globalThis.navigator = {platform: 'MacIntel', userAgent: ''};

const load = (name) => import(`${PAGE}/${name}.js`);
const {app} = await load('state');
const {Editor, Session, newItem, newProject} = await load('session');
const {Panel, recolor} = await load('panel');
const {openSend} = await load('send');
const {openDetails} = await load('details');
const {openLettering} = await load('lettering');
const {adjustPicture, cancelSetup, changePicture, cropPicture, duplicate, duplicateProject, finishSetup, goHome, leave, loadProjects, openFiles, openFromFinder, openProject, placeFreely} = await load('flow');
const {motifOf, placeOf, rememberFiles} = await load('pictures');
const {SetupScreen} = await load('setup');
const {PlayerBar} = await load('canvas');
const {Player} = await load('player');
const {api} = await load('api');
const {StartScreen} = await load('start');
const {Stage} = await load('stage');
const {ThreadPicker} = await load('threadpicker');
const {cancelPopover, closeDialog, closePopover, isSecondClick, openDialog, openPopover, placePopover} = await load('ui');
const {inUnits} = await load('util');
const {copyItems, HoopScreen, itemMenu, pasteItems, selectAll} = await load('hoop');
const drops = await load('drop');
const {Scene} = await load('scene');

// ------------------------------------------------------------------------------------------------------------ helpers

const FABRICS = [{id: 'cotton', name: 'Cotton (woven)', color: '#e6e2d9', stabilizer: 'Tear-away, medium', topping: '', needle: '75/11 embroidery', hooping: 'Hoop it.', tip: '', min_letter_height: 6},
  {id: 'tshirt', name: 'T-shirt', color: '#c9ccd1', stabilizer: 'Cut-away, two layers', topping: '', needle: '75/11 ballpoint', hooping: 'Hoop it.', tip: '', min_letter_height: 7}];
const THREADS = [['Black', '#000000', '900'], ['Red', '#ed171f', '800'], ['Teal Green', '#008777', '534']].map(([name, color, number]) => ({name, color, number}));
const FONT = {id: 'script', name: 'Script', min: 10, max: 80, size: 20, styles: ['script'], colors: 1};

let requests = [];
let answers = {};

// answers: {'PUT /api/projects': (body) => answer or an Error}, the longest beginning of the path wins
globalThis.fetch = async (path, {method, body} = {}) => {
  const request = {method, path, body: typeof body === 'string' ? JSON.parse(body) : body};
  requests.push(request);
  const name = Object.keys(answers).filter((start) => `${method} ${path}`.startsWith(start)).sort((a, b) => b.length - a.length)[0];
  const answer = name ? await answers[name](request.body) : {};
  if (answer instanceof Error) return {ok: false, status: 500, json: async () => ({error: answer.message})};
  return {ok: true, status: 200, json: async () => structuredClone(answer), blob: async () => new Blob(['picture'])};
};
const sent = (start) => requests.filter(({method, path}) => `${method} ${path}`.startsWith(start));

const all = (tree, found) => [tree].flat(9).filter(Boolean).flatMap((node) => [...(node.type !== '#text' && found(node) ? [node] : []), ...all(node.children || [], found)]);
const textOf = (tree) => [tree].flat(9).filter(Boolean).map((node) => node.text ?? textOf(node.children)).join(' ').replace(/\s+/g, ' ').trim();
const byClass = (tree, name) => all(tree, ({props}) => String(props.class || '').split(' ').includes(name));
const button = (tree, label) => {
  const [found] = all(tree, (node) => node.type === 'button' && [textOf(node), node.props['aria-label']].includes(label));
  assert.ok(found, `there is no button “${label}” in: ${textOf(tree)}`);
  return found;
};
const click = (tree, label) => button(tree, label).props.onClick({currentTarget: element(), target: element()});
const dialog = () => app.dialog.content();
const wait = (milliseconds = 20) => new Promise((resolve) => { setTimeout(resolve, milliseconds); });

// Everything which can be read, also by a screen reader
const words = (tree) => [tree].flat(9).filter(Boolean).flatMap((node) => [node.text, node.props?.['aria-label'], node.props?.title, node.props?.placeholder, ...words(node.children || [])]).filter(Boolean);

async function until(condition) {
  for (let tries = 0; tries < 200; tries++) {
    if (condition()) return;
    await wait(10);
  }
  assert.fail(`never happened: ${condition}`);
}

function info(item, width = 40, height = 20, colors = ['#000000']) {
  return {width, height, natural_width: width, natural_height: height, colors, notes: [], errors: [], center: [0, 0], x: item.x, y: item.y};
}

function stitchesFor(project, {checks = [], bounds = [-20, -10, 20, 10], blocks = [], ...stats} = {}) {
  const [left, top, right, bottom] = bounds;
  return {
    checks, items: Object.fromEntries(project.items.map((item) => [item.id, info(item, right - left, bottom - top)])),
    blocks: blocks.length ? blocks : [{color: '#000000', machine_name: 'Black', stitches: 900, minutes: 2, hint: '', runs: []}],
    stats: {
      width: right - left, height: bottom - top, bounds, stitches: 900, thread_changes: 0, minutes: 2, stitching_minutes: 2, changing_minutes: 0, longest_minutes: 2, trims: 0,
      thread_length: 3, bobbin_length: 1, bobbins: 0.1, stiffness: 'soft', stabilizer: 'Tear-away, medium', offset: [0, 0], ...stats,
    },
  };
}

function open(values = {}, options = {}) {
  const item = newItem('text', {settings: {text: 'Mia', font: 'script', height: 20}});
  const project = {...newProject(), name: 'Mia', items: [item], ...values};
  app.editor = new Editor(project, nothing);
  app.editor.preview = stitchesFor(project, options);
  app.editor.scene.load(app.editor.preview, project);
  app.editor.scene.sync(project);
  // up to date
  app.editor.stitch = async () => {};
  Object.defineProperty(app.editor, 'current', {value: true, configurable: true});
  app.screen = 'hoop';
  return app.editor;
}

function typeInto(field, value) {
  const target = {dataset: {}, value, select: nothing};
  field.props.onInput({target});
  field.props.onKeydown({key: 'Enter', target, preventDefault: nothing, stopPropagation: nothing});
}

const widthField = () => all(Panel(), ({type, props}) => type === 'input' && props['aria-label']?.startsWith('Width'))[0];

beforeEach(() => {
  requests = [];
  answers = {
    'GET /api/projects': () => ({projects: []}), 'GET /api/fonts': () => ({fonts: [FONT]}), 'GET /api/drives': () => ({drives: []}),
    'POST /api/stitch': (project) => stitchesFor(project),
  };
  Object.assign(app, {
    info: {fabrics: FABRICS, threads: THREADS, hoops: [], platform: 'darwin', min_size: 1, max_size: 400, max_stitches: 50000}, settings: {unit: 'in'}, editor: null, setup: null, opening: null, projects: [], deleted: [], fonts: [FONT], toasts: [],
    player: {active: false}, screen: 'start', stage: {draw: nothing, attach(session) { this.session = session; }, setTool: nothing, root: element(), resizeLimits: () => ({low: 0, high: Infinity})}, update: nothing,
  });
});

afterEach(() => {
  if (app.dialog) closeDialog();
  app.setup?.styles.stop();
  app.setup?.session.close();
  app.editor?.close({giveUp: true});
  for (const {timer} of app.toasts) clearTimeout(timer);
});

// ------------------------------------------------------------------------------------------------------------- saving

test('changes which can not be saved are not lost on the way to the projects', async () => {
  const editor = open();
  answers['PUT /api/projects'] = () => new Error('Your disk is full.');
  editor.change('Move', (project) => { project.items[0].x = 7; });
  await goHome();
  assert.equal(app.editor, editor);
  assert.match(textOf(dialog()), /not saved yet Your disk is full/);

  answers['PUT /api/projects'] = () => ({});
  click(dialog(), 'Try again');
  await until(() => app.screen === 'start');
  assert.equal(sent('PUT /api/projects').at(-1).body.items[0].x, 7);
});

test('a project of a newer version is left alone, and the page shows the other ones', async () => {
  const message = 'This project was made with a newer Stitchwell. Update the app to open it.';
  answers['GET /api/projects'] = () => ({projects: [{id: 'later', name: 'Later'}]});
  answers['GET /api/projects/later'] = () => new Error(message);
  Object.assign(app, {screen: 'loading', settings: {unit: 'in', last_project: 'later'}});
  await openProject('later');
  await until(() => app.screen === 'start' && app.projects.length);
  assert.deepEqual([app.editor, app.opening, app.settings.last_project], [null, null, null]);
  assert.equal(app.toasts.at(-1).text, message);
  assert.match(textOf(StartScreen()), /Later/);
  assert.deepEqual(sent('PUT /api/projects'), []);
});

test('whoever leaves without the last changes is not asked again', async () => {
  const editor = open();
  answers['PUT /api/projects'] = () => new Error('Your disk is full.');
  editor.change('Move', (project) => { project.items[0].x = 7; });
  await goHome();
  click(dialog(), 'Leave without them');
  assert.equal(app.screen, 'start');
  assert.ok(editor.givenUp);
});

test('a project is only left when its last change has arrived', async () => {
  const editor = open();
  let arrived = false;
  answers['PUT /api/projects'] = async () => {
    await wait(50);
    arrived = true;
    return {};
  };
  editor.change('Move', (project) => { project.items[0].x = 7; });
  await goHome();
  assert.ok(arrived);
  assert.equal(app.screen, 'start');
});

test('an older version never arrives after a newer one', async () => {
  const editor = open();
  const order = [];
  answers['PUT /api/projects'] = async ({items: [{x}]}) => {
    await wait(x === 1 ? 60 : 5);
    order.push(x);
    return {};
  };
  editor.change('Move', (project) => { project.items[0].x = 1; });
  const first = editor.saveNow();
  editor.change('Move', (project) => { project.items[0].x = 2; });
  assert.ok(await editor.flush());
  await first;
  assert.deepEqual(order, [1, 2]);
});

// --------------------------------------------------------------------------------------------------------------- size

test('an unlikely size is not used, but the other unit is offered', () => {
  const editor = open();
  typeInto(widthField(), '55');
  assert.equal(editor.project.items[0].settings.height, 20);
  const [message] = app.toasts;
  assert.match(message.text, /^55 in is far too big for the hoop. Did you mean 55 mm\?$/);
  message.action.run();
  assert.equal(editor.project.items[0].settings.height, 27.5);
});

test('a normal size is used', () => {
  const editor = open();
  typeInto(widthField(), '3');
  assert.equal(editor.project.items[0].settings.height, 38.1);
  assert.deepEqual(app.toasts, []);
});

test('what lies on its side is as wide as it looks', () => {
  const editor = open();
  assert.equal(widthField().props.value, '1.57');
  editor.turn(editor.project.items, 90);
  assert.equal(widthField().props.value, '0.79');
  assert.match(textOf(Panel()), /20 × 40 mm/);
  typeInto(widthField(), '1');
  assert.equal(editor.project.items[0].settings.height, 25.4);
});

test('no size is ever too big for the server', () => {
  const editor = open();
  const [item] = editor.project.items;
  editor.edit('Resize', [item], (entry) => editor.scale(entry, 1000, 0, 0));
  assert.equal(editor.project.items[0].settings.height, 400);
  editor.edit('Resize', [item], (entry) => editor.scale(entry, 0.000001, 0, 0));
  assert.equal(editor.project.items[0].settings.height, 1);
});

test('checks of old stitches do not say that everything is fine', () => {
  const editor = open();
  assert.match(textOf(Panel()), /Everything looks good/);
  editor.problem = 'Stitchwell is not answering.';
  assert.doesNotMatch(textOf(Panel()), /Everything looks good/);
});

test('only another color of the fabric is checked, too', async () => {
  const dark = {id: 'hard-to-see', level: 'warning', title: '“Mia” can hardly be seen on this fabric', detail: '', item: null, fix: {label: 'Use White', changes: []}};
  let ready = [];
  answers['POST /api/stitch'] = (project) => new Promise((resolve) => {
    ready.push(() => resolve(stitchesFor(project, {checks: project.fabric_color === '#1d1d20' ? [dark] : []})));
  });
  const project = {...newProject(), items: [newItem('text', {name: 'Mia', settings: {text: 'Mia', font: 'script', height: 20}})]};
  const editor = (app.editor = new Editor(project, nothing));
  app.screen = 'hoop';
  const answer = async () => {
    await until(() => ready.length);
    ready.shift()();
    await until(() => editor.current);
  };
  editor.stitch();
  await answer();
  assert.match(textOf(Panel()), /Everything looks good/);

  click(Panel(), 'Cotton (woven)');
  const chooser = () => app.popover.content();
  click(chooser(), 'Black');
  assert.equal(sent('POST /api/stitch').at(-1).body.fabric_color, '#1d1d20');
  assert.doesNotMatch(textOf(Panel()), /Everything looks good/, 'nobody knows that yet');
  await answer();
  assert.match(textOf(Panel()), /can hardly be seen/);

  // back to white: the old warning can't be used any more
  click(chooser(), 'White');
  assert.ok(button(Panel(), 'Use White').props.disabled);
  await answer();
  assert.match(textOf(Panel()), /Everything looks good/);
  editor.undo();
  await answer();
  assert.match(textOf(Panel()), /can hardly be seen/);
  assert.ok(!button(Panel(), 'Use White').props.disabled);
  editor.redo();
  await answer();
  assert.match(textOf(Panel()), /Everything looks good/);

  // in the color field only the last one of many colors is asked for
  const before = sent('POST /api/stitch').length;
  for (const value of ['#111111', '#181818', '#1d1d20']) all(chooser(), ({props}) => props.type === 'color')[0].props.onInput({target: {value}});
  await answer();
  assert.deepEqual(sent('POST /api/stitch').slice(before).map(({body}) => body.fabric_color), ['#1d1d20']);
  assert.match(textOf(Panel()), /can hardly be seen/);
});

test('the hoop has the same rules as the checks', () => {
  const howItFits = (...bounds) => {
    const session = open({}, {bounds});
    return Stage.prototype.howItFits.call({session, hoop: session.project.hoop});
  };
  assert.equal(howItFits(-65, -90, 65, 90), 'inside');
  assert.equal(howItFits(-75, -20, 75, 20), 'sideways');
  assert.equal(howItFits(-75, -75, 75, 75), 'large');
  assert.equal(howItFits(-10, -90, 70, 60), 'outside');
});

// ----------------------------------------------------------------------------------------------------------- stabilizer

test('the panel and the steps at the machine name the stabilizer as the server does', async () => {
  const shown = () => textOf(all(Panel(), ({type}) => type === 'dl')).match(/Stabilizer (.*) Needle/)[1];
  answers['POST /api/export'] = () => ({file: 'Mia.pes', place: 'Downloads', safe_to_unplug: false, note: ''});
  const editor = open({}, {stabilizer: 'Tear-away, medium, two layers'});
  assert.equal(shown(), 'Tear-away, medium, two layers');
  openSend();
  click(dialog(), 'Save');
  await until(() => /At the machine/.test(textOf(dialog())));
  assert.match(textOf(dialog()), /Hoop it with tear-away, medium, two layers\./);
  closeDialog();
  // the stitches for the new fabric are not there yet
  editor.change('Change fabric', (project) => { project.fabric = 'tshirt'; });
  assert.equal(shown(), 'Cut-away, two layers');
});

// ------------------------------------------------------------------------------------------------- steps of an applique

const block = (color, machine_name, item, values = {}) => ({color, machine_name, stitches: 90, minutes: 1, thread_length: 1, stop: false, hint: '', runs: [{item, points: [0, 0, 9, 0, 9, 9]}], ...values});

function openApplique(names) {
  const item = newItem('design', {name: 'Bear', file: 'bear.pes'});
  const blocks = [block('#000000', names[0], item.id, {hint: 'Lay the fabric over this line', stop: true}),
    block('#000000', names[1], item.id, {hint: 'Trim the fabric close to the stitches'}), block('#ed171f', 'Red', item.id), block('#000000', 'Black', item.id)];
  const project = {...newProject(), items: [item]};
  const editor = open(project, {blocks, thread_changes: 3});
  Object.assign(editor.preview.items[item.id], {colors: ['#000000', '#ed171f']});
  editor.scene.load(editor.preview, project);
  editor.scene.sync(project);
  return editor;
}

const threadRows = () => byClass(Panel(), 'thread-text').map((row) => textOf(row));

test('what has to be done at a stop is more important than which thread it is', () => {
  openApplique(['Black', 'Black']);
  assert.deepEqual(threadRows(), ['Black Lay the fabric over this line', 'Black Trim the fabric close to the stitches', 'Red 90 stitches', 'Black Same thread as 1']);
});

test('the steps of Brother’s software have the names which the machine shows', () => {
  openApplique(['Applique position', 'Applique']);
  assert.deepEqual(threadRows(), ['Applique position Lay the fabric over this line', 'Applique Trim the fabric close to the stitches', 'Red 90 stitches', 'Black 90 stitches']);
  // nobody has a thread which is called “Applique position”
  click(Panel(), 'More for Red');
  assert.deepEqual(app.popover.menu.filter((entry) => entry.color).map(({label}) => label), ['Black']);
  openSend();
  click(dialog(), 'Show how');
  assert.match(textOf(dialog()), /The machine calls the first step “Applique position”\. The machine stops 3 times for the next step\./);
  closeDialog();
});

// A tag in white with a motif on it which is stitched before the last step of the tag
function openTag(place) {
  const tag = newItem('design', {name: 'Tag', file: 'tag.pes', colors: {'#111111': '#f0f0f0', '#222222': '#f0f0f0'}});
  const motif = newItem('design', {name: 'Scissors', file: 'scissors.pes'});
  const white = (values) => block('#f0f0f0', 'White', tag.id, values);
  const project = {...newProject(), items: [tag, motif]};
  const editor = open(project, {blocks: [white({stop: true}), white(), block('#c8a030', 'Deep Gold', motif.id), block('#333333', 'Gray', tag.id)], thread_changes: 3});
  Object.assign(editor.preview.items[tag.id], {colors: ['#111111', '#222222', '#333333'], steps: ['#111111', '#222222', '#333333'].map((color, step) => ({step, color}))});
  Object.assign(editor.preview.items[motif.id], {colors: ['#c8a030'], steps: [], on_applique: {applique: tag.id, before_step: 2, chosen: false, first_step: 2, back_step: 2, ...place}});
  editor.scene.load(editor.preview, project);
  editor.scene.sync(project);
  return {editor, tag, motif};
}

test('each step of an applique has a thread of its own', () => {
  const {editor, tag, motif} = openTag();
  const threads = () => editor.item(tag.id).colors;
  // both are white now, but only one of them gets another thread
  click(Panel(), 'More for White');
  app.popover.menu.find(({label}) => label === 'Don’t stitch this step').action();
  assert.deepEqual(threads(), {'#111111': null, '#222222': '#f0f0f0'});
  editor.undo();
  const change = (where) => {
    const [, second] = byClass(Panel(), 'thread-main');
    second.props.onClick({currentTarget: element()});
    const picker = app.popover.content();
    assert.match(textOf(picker), /Everywhere Only here/);
    if (where) all(picker, ({props}) => props.role === 'radio' && props['aria-label'] === where)[0].props.onClick();
    all(app.popover.content(), ({props}) => props.class === 'thread-dot' && props['aria-pressed'] === 'false')[0].props.onClick();
  };
  change();
  assert.equal(threads()['#111111'], '#f0f0f0');
  assert.notEqual(threads()['#222222'], '#f0f0f0');
  editor.undo();
  // the tag is not selected, but this row is about the tag
  editor.select([motif.id]);
  change();
  assert.notEqual(threads()['#222222'], '#f0f0f0');
  editor.undo();
  change('Everywhere');
  assert.notEqual(threads()['#111111'], '#f0f0f0');
  assert.equal(threads()['#111111'], threads()['#222222']);
});

test('a motif with the thread of the tag below it gets another one without changing the tag', () => {
  const {editor, tag, motif} = openTag();
  const {preview} = editor;
  preview.blocks[2] = {...preview.blocks[2], color: '#f0f0f0', machine_name: 'White'};
  editor.project.items[1].colors = {'#c8a030': '#f0f0f0'};
  editor.scene.load(preview, editor.project);
  editor.scene.sync(editor.project);
  const threads = () => editor.item(motif.id).colors;
  const before = editor.item(tag.id).colors;
  const row = () => byClass(Panel(), 'thread')[2];
  click(row(), 'More for White');
  app.popover.menu.find(({label}) => label === 'Don’t stitch this color').action();
  assert.deepEqual([threads(), editor.item(tag.id).colors], [{'#c8a030': null}, before]);
  editor.undo();
  const change = () => {
    byClass(row(), 'thread-main')[0].props.onClick({currentTarget: element()});
    all(app.popover.content(), ({props}) => props.class === 'thread-dot' && props['aria-pressed'] === 'false')[0].props.onClick();
  };
  change();
  assert.notEqual(threads()['#c8a030'], '#f0f0f0');
  assert.deepEqual(editor.item(tag.id).colors, before);
  editor.undo();
  // with the motif selected, a click on a step of the tag is still about the tag
  editor.select([motif.id]);
  byClass(Panel(), 'thread-main')[1].props.onClick({currentTarget: element()});
  all(app.popover.content(), ({props}) => props.class === 'thread-dot' && props['aria-pressed'] === 'false')[0].props.onClick();
  assert.deepEqual([threads(), editor.item(tag.id).colors['#111111']], [{'#c8a030': '#f0f0f0'}, '#f0f0f0']);
  assert.notEqual(editor.item(tag.id).colors['#222222'], '#f0f0f0');
});

test('steps with the same color in the file are different steps', () => {
  const {editor, tag} = openTag();
  const {preview} = editor;
  const sources = ['#111111/0', '#111111/1', '#333333'];
  Object.assign(preview.items[tag.id], {colors: sources, steps: sources.map((color, step) => ({step, color}))});
  // from an older version: one thread for both
  editor.project.items[0].colors = {'#111111': '#f0f0f0'};
  editor.scene.load(preview, editor.project);
  editor.scene.sync(editor.project);
  const threads = () => editor.item(tag.id).colors;
  click(Panel(), 'More for White');
  app.popover.menu.find(({label}) => label === 'Don’t stitch this step').action();
  assert.deepEqual(threads(), {'#111111': '#f0f0f0', '#111111/0': null});
  // it gets the thread back which it had
  const [dot] = byClass(Panel(), 'hidden');
  assert.deepEqual([dot.props.title, dot.props.style['--thread']], ['Stitch step 1 of “Tag” again', '#f0f0f0']);
  assert.match(dot.props['aria-label'], /^Stitch step 1 of “Tag”, [A-Z][A-Za-z ]+, again$/);
  dot.props.onClick();
  assert.deepEqual(threads(), {'#111111': '#f0f0f0', '#111111/0': '#f0f0f0'});
});

test('a step which was left out long ago comes back in the right thread', async () => {
  const {editor, tag} = openTag();
  const back = (colors) => {
    editor.project.items[0].colors = colors;
    editor.scene.sync(editor.project);
    return byClass(Panel(), 'hidden')[0].props.style['--thread'];
  };
  // most of the tag is white
  Object.assign(editor.preview.items[tag.id], {steps: ['#111111', '#222222', '#333333', '#444444'].map((color, step) => ({step, color}))});
  assert.equal(back({'#111111': '#f0f0f0', '#222222': '#f0f0f0', '#333333': '#f0f0f0', '#444444': null}), '#f0f0f0');
  // only one step was changed
  assert.equal(back({'#111111': '#ed171f', '#444444': null}), '#444444');
});

test('what is left out has a name if a row is about several things', () => {
  const {editor, tag, motif} = openTag();
  const {preview} = editor;
  // the motif has the thread of the second step, so the machine doesn't stop between them
  preview.blocks = [preview.blocks[0], {...preview.blocks[1], runs: [...preview.blocks[1].runs, ...preview.blocks[2].runs]}, preview.blocks[3]];
  editor.project.items[1].colors = {'#c8a030': '#f0f0f0'};
  editor.scene.load(preview, editor.project);
  editor.scene.sync(editor.project);
  const colors = () => editor.project.items.map((item) => item.colors);
  const before = colors();
  const more = (label) => {
    byClass(Panel(), 'thread-more')[1].props.onClick({currentTarget: element()});
    const entries = app.popover.menu.filter((entry) => /^Don’t stitch/.test(entry.label));
    assert.deepEqual(entries.map((entry) => entry.label), ['Don’t stitch this step of “Tag”', 'Don’t stitch “Scissors”']);
    entries.find((entry) => entry.label === label).action();
  };
  more('Don’t stitch this step of “Tag”');
  assert.deepEqual(colors(), [{...before[0], '#222222': null}, before[1]]);
  editor.undo();
  more('Don’t stitch “Scissors”');
  assert.deepEqual(colors(), [before[0], {'#c8a030': null}]);
  editor.undo();
  // the button in the list of threads says what it does
  editor.select([motif.id]);
  byClass(Panel(), 'thread-main')[1].props.onClick({currentTarget: element()});
  const label = (place) => {
    const picker = app.popover.content();
    all(picker, ({props}) => props.role === 'radio' && props['aria-label'] === place)[0].props.onClick();
    return textOf(byClass(app.popover.content(), 'thread-extra')).match(/Don’t stitch.*/)[0];
  };
  assert.deepEqual(['Everywhere', 'Only here', '“Scissors”'].map(label), ['Don’t stitch this color', 'Don’t stitch this step', 'Don’t stitch “Scissors”']);
});

test('the button in the list of threads says the name of copies once', () => {
  const editor = openRow(['Scissors', -60], ['Scissors', 0], ['Scissors', 60], ['Rose', 30]);
  for (const {id} of editor.project.items) editor.preview.items[id].colors = ['#000000', '#ed171f'];
  const label = (...places) => {
    editor.select(places.map((place) => editor.project.items[place].id));
    byClass(Panel(), 'thread-main')[0].props.onClick({currentTarget: element()});
    return all(app.popover.content(), (node) => node.type === 'button' && /^Don’t stitch/.test(textOf(node))).map(textOf);
  };
  assert.deepEqual(label(0, 1, 2), ['Don’t stitch this color of “Scissors”']);
  assert.deepEqual(label(0, 2, 3), ['Don’t stitch this color of “Scissors” and “Rose”']);
});

test('copies share an entry in the menu, and only a color of something is not all of it', () => {
  const {editor, tag} = openTag();
  const {preview} = editor;
  const twin = {...editor.project.items[0], id: 'twin', y: 60};
  editor.project.items.push(twin);
  preview.items.twin = preview.items[tag.id];
  preview.blocks = preview.blocks.map((block) => ({...block, runs: [...block.runs, ...block.runs.filter(({item}) => item === tag.id).map((run) => ({...run, item: 'twin'}))]}));
  editor.scene.load(preview, editor.project);
  editor.scene.sync(editor.project);
  editor.select([]);
  byClass(Panel(), 'thread-more')[1].props.onClick({currentTarget: element()});
  const entries = app.popover.menu.filter(({label}) => /^Don’t stitch/.test(label || ''));
  assert.equal(new Set(entries.map(({label}) => label)).size, entries.length, JSON.stringify(entries));
  entries[0].action();
  assert.deepEqual(editor.project.items.filter(({name}) => name === 'Tag').map(({colors}) => colors['#222222']), [null, null]);
});

test('the copy of a tag is beside it, together with what is stitched on it', () => {
  const {editor, tag, motif} = openTag();
  const {hoop} = editor.project;
  const setSize = (half, small) => {
    for (const {runs} of editor.preview.blocks) for (const run of runs) run.points = run.item === tag.id ? [-40, -half, 40, half] : [-small, -small, small, small];
    Object.assign(editor.preview.items[tag.id], {width: 80, height: 2 * half});
    Object.assign(editor.preview.items[motif.id], {width: 2 * small, height: 2 * small});
    editor.scene.load(editor.preview, editor.project);
    editor.scene.sync(editor.project);
  };
  const places = () => editor.project.items.map(({name, x, y}) => [name, x, y]);
  setSize(28, 8);
  editor.select([tag.id, motif.id]);
  const before = places();
  duplicate();
  const [[, , y], [, , motifY], [, , copyY], [, , motifCopyY]] = places();
  assert.deepEqual(places().map(([name, x]) => [name, x]), [['Tag', 0], ['Scissors', 0], ['Tag', 0], ['Scissors', 0]]);
  assert.ok(motifY === y && motifCopyY === copyY && copyY - y > 56, JSON.stringify(places()));
  assert.ok(Math.max(Math.abs(y), Math.abs(copyY)) + 28 <= hoop.height / 2, JSON.stringify(places()));
  assert.deepEqual([...editor.selection], editor.project.items.slice(2).map(({id}) => id));
  editor.undo();
  assert.deepEqual(places(), before);
  // no room for two of them, and nothing gets smaller
  setSize(50, 8);
  editor.select([tag.id, motif.id]);
  duplicate();
  assert.deepEqual(places(), [...before, ['Tag', 6, 6], ['Scissors', 6, 6]]);
  editor.undo();
  // a motif alone is copied like everything else
  setSize(28, 8);
  editor.select([motif.id]);
  duplicate();
  assert.deepEqual(places(), [...before, ['Scissors', 6, 6]]);
});

// A tag of this size with a small motif in its middle
function openTagOf(width, height) {
  const {editor, tag, motif} = openTag();
  for (const {runs} of editor.preview.blocks) for (const run of runs) run.points = run.item === tag.id ? [-width / 2, -height / 2, width / 2, height / 2] : [-6, -6, 6, 6];
  Object.assign(editor.preview.items[tag.id], {width, height});
  Object.assign(editor.preview.items[motif.id], {width: 12, height: 12});
  editor.scene.load(editor.preview, editor.project);
  editor.scene.sync(editor.project);
  return {editor, tag, motif, places: () => editor.project.items.map(({name, x, y}) => [name, x, y])};
}

// Each tag has its own motif in the middle, and nothing touches another tag
function assertTagsApart(places, count, width, height) {
  const tags = places.filter(([name]) => name === 'Tag');
  const motifs = places.filter(([name]) => name !== 'Tag');
  assert.deepEqual([tags.length, motifs.length], [count, count]);
  tags.forEach(([, x, y], index) => {
    assert.ok(motifs.some(([, mx, my]) => Math.hypot(mx - x, my - y) < 0.2), JSON.stringify(places));
    assert.ok(Math.abs(x) + width / 2 <= 65.1 && Math.abs(y) + height / 2 <= 90.1, JSON.stringify(places));
    assert.ok(tags.slice(index + 1).every(([, ox, oy]) => Math.abs(ox - x) >= width + 3 || Math.abs(oy - y) >= height + 3), JSON.stringify(places));
  });
}

test('four small tags have room in the hoop', () => {
  const {editor, places} = openTagOf(60, 40);
  for (let count = 2; count <= 4; count++) {
    // what was copied last, together with its motif
    editor.select(editor.project.items.slice(-2).map(({id}) => id));
    duplicate();
    assertTagsApart(places(), count, 60, 40);
  }
});

test('a tag which is pasted is beside the first one, together with its motif', () => {
  const {editor, places} = openTagOf(80, 56);
  selectAll();
  copyItems();
  pasteItems();
  assertTagsApart(places(), 2, 80, 56);
  editor.undo();
  assert.deepEqual(places(), [['Tag', 0, 0], ['Scissors', 0, 0]]);
  // after everything was cut there is nothing which it could be beside of
  selectAll();
  editor.remove();
  pasteItems();
  assert.deepEqual(places().map(([name]) => name), ['Tag', 'Scissors']);
});

test('tags on top of each other take their own motifs along', () => {
  const {editor, places} = openTagOf(80, 56);
  editor.select(editor.project.items.map(({id}) => id));
  // from an older version, which put copies there
  editor.duplicate();
  placeFreely(editor.project.items[2]);
  assertTagsApart(places(), 2, 80, 56);
});

test('what is hidden stays on its tag when the page makes room', () => {
  const {editor, tag, motif, places} = openTagOf(80, 60);
  editor.hide([motif], true);
  editor.select([tag.id]);
  duplicate();
  const [[, x, y], [, motifX, motifY]] = places();
  assert.ok(Math.abs(y) > 20 && motifX === x && motifY === y, JSON.stringify(places()));
});

test('the copy of a small applique stays on the tag', () => {
  const {editor, motif, places} = openTagOf(80, 56);
  editor.project.items[1].file = 'heart.pes';
  editor.preview.items[motif.id].steps = [{step: 0, color: '#c8a030'}, {step: 1, color: '#c8a031'}];
  editor.select([motif.id]);
  duplicate();
  assert.deepEqual(places(), [['Tag', 0, 0], ['Scissors', 0, 0], ['Scissors', 6, 6]]);
});

// The popover for several of the same, and what can be chosen there
const several = () => app.popover.content();
const numbers = () => all(several(), ({props}) => props.class === 'several-choices').flatMap(({children}) => children.flat().map(textOf));

test('one tag with its motif becomes as many as fit, in the middle of the hoop', () => {
  const {editor, tag, places} = openTagOf(80, 56);
  const before = structuredClone(editor.project);
  editor.select([tag.id]);
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /^How many “Tag” in this hoop\?/);
  assert.deepEqual(numbers(), ['2', '3', '4 fills the hoop']);
  assert.doesNotMatch(textOf(several()), /Everything else/);
  click(several(), '2');
  assert.equal(app.popover, null);
  // two fit as they are
  assert.deepEqual(places(), [['Tag', 0, -30], ['Scissors', 0, -30], ['Tag', 0, 30], ['Scissors', 0, 30]]);
  assert.ok(editor.project.items.every(({rotation}) => rotation === 0));
  assert.equal(new Set(editor.project.items.map(({id}) => id)).size, 4);
  assert.deepEqual([...editor.selection], []);
  editor.undo();
  assert.deepEqual(editor.project, before);
  assert.deepEqual([...editor.selection], [tag.id]);

  // four only fit on their sides
  click(Panel(), 'Make several');
  click(several(), '4 fills the hoop');
  assert.deepEqual(places().filter(([name]) => name === 'Tag'), [['Tag', -30, -42], ['Tag', 30, -42], ['Tag', -30, 42], ['Tag', 30, 42]]);
  assert.ok(editor.project.items.every(({rotation}) => rotation === 90));
  assertTagsApart(places(), 4, 56, 80);
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /There are 4 already, and the hoop is full\.$/);
  assert.deepEqual(numbers(), []);
  assert.deepEqual(editor.past.length, 1);
});

test('whoever selects the name on a tag gets several tags', () => {
  const {editor, tag, motif} = openTagOf(80, 56);
  editor.select([motif.id]);
  itemMenu(editor.selected).find(({label}) => label === 'Make several…').action();
  assert.match(textOf(several()), /^How many “Tag”/);
  // the same if nothing is selected
  closePopover();
  editor.select([]);
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /^How many “Tag”/);
  // what is hidden comes along, but nothing which is hidden can be made several times
  closePopover();
  editor.hide([motif], true);
  editor.select([tag.id]);
  click(Panel(), 'Make several');
  click(several(), '2');
  assert.deepEqual(editor.project.items.map(({name, hidden}) => [name, Boolean(hidden)]), [['Tag', false], ['Scissors', true], ['Tag', false], ['Scissors', true]]);
  assert.ok(itemMenu([editor.project.items[1]]).find(({label}) => label === 'Make several…').disabled);
});

test('tags which are different already stay different', () => {
  const {editor, tag, motif, places} = openTagOf(80, 56);
  editor.select([tag.id]);
  click(Panel(), 'Make several');
  click(several(), '2');
  editor.edit('Other motif', [editor.project.items[3]], (item) => { item.name = 'Bird'; });
  // the first one is made again
  editor.select([tag.id]);
  click(Panel(), 'Make several');
  assert.deepEqual(numbers(), ['3', '4 fills the hoop']);
  click(several(), '4 fills the hoop');
  assert.deepEqual(editor.project.items.map(({name}) => name), ['Tag', 'Scissors', 'Tag', 'Bird', 'Tag', 'Scissors', 'Tag', 'Scissors']);
  assert.deepEqual(editor.project.items.slice(0, 2).map(({id}) => id), [tag.id, motif.id]);
  assertTagsApart(places(), 4, 56, 80);
  editor.undo();
  // with both of them selected there are two of each
  editor.select(editor.project.items.map(({id}) => id));
  click(Panel(), 'Make several');
  click(several(), '4 fills the hoop');
  assert.deepEqual(editor.project.items.map(({name}) => name), ['Tag', 'Scissors', 'Tag', 'Bird', 'Tag', 'Scissors', 'Tag', 'Bird']);
});

test('two tags at the same place become several tags beside each other', () => {
  const {editor, tag, motif, places} = openTagOf(80, 56);
  const [twin, otherMotif] = editor.copies([tag, motif]);
  editor.change('Add', (project) => { project.items.push(twin, otherMotif); });
  // this is what the engine says: each tag lies on the other one
  const {items: known} = editor.preview;
  [known[twin.id], known[otherMotif.id]] = structuredClone([known[tag.id], known[motif.id]]);
  known[tag.id].on_applique = {applique: twin.id};
  known[twin.id].on_applique = {applique: tag.id};
  for (const item of [tag, twin, motif, otherMotif]) {
    editor.select([item.id]);
    click(Panel(), 'Make several');
    assert.match(textOf(several()), /^How many “Tag” in this hoop\?/);
    assert.deepEqual(numbers(), ['3', '4 fills the hoop']);
    closePopover();
  }
  click(Panel(), 'Make several');
  click(several(), '4 fills the hoop');
  assertTagsApart(places(), 4, 56, 80);
});

test('what is left of a deleted tag is not a part of the next one', () => {
  // the tag is gone, but not the motif on it
  const deleteTag = (size, count, select) => {
    const {editor, tag} = openTagOf(...size);
    editor.select([tag.id]);
    click(Panel(), 'Make several');
    click(several(), count);
    const [motif] = editor.project.items.slice(-1);
    editor.change('Delete', (project) => { project.items.splice(-2, 1); });
    editor.select(editor.project.items.filter(select).map(({id}) => id));
    click(Panel(), 'Make several');
    return {editor, motif};
  };
  for (const select of [() => true, ({name}) => name === 'Tag', ({name}) => name !== 'Tag']) {
    deleteTag([80, 56], '4 fills the hoop', select);
    assert.match(textOf(several()), /There are 3 already, and there is no free place for another one\. Without the other things there is room for 4\.$/, String(select));

    const {editor, motif} = deleteTag([100, 40], '2', select);
    assert.match(textOf(several()), /^How many “Tag” in this hoop\?.*Everything else stays where it is\.$/, String(select));
    click(several(), '2');
    const {items} = editor.project;
    assert.deepEqual(items.find(({id}) => id === motif.id), motif);
    assertTagsApart(items.filter(({id}) => id !== motif.id).map(({name, x, y}) => [name, x, y]), 2, 100, 40);
  }
});

test('motifs belong to their tags in every order of the list', () => {
  const {editor, places} = openTagOf(80, 56);
  editor.select([editor.project.items[0].id]);
  click(Panel(), 'Make several');
  click(several(), '2');
  editor.change('Order', (project) => { project.items = [0, 2, 1, 3].map((index) => project.items[index]); });
  editor.select([editor.project.items[1].id]);
  click(Panel(), 'Make several');
  click(several(), '4 fills the hoop');
  assertTagsApart(places(), 4, 56, 80);
});

test('other things in the hoop stay where they are', () => {
  const {editor, tag, motif, places} = openTagOf(60, 40);
  const flower = {...newItem('design', {file: 'flower.pes', name: 'Flower'}), x: 0, y: 70};
  editor.preview.items[flower.id] = info(flower, 30, 30);
  editor.change('Add', (project) => { project.items.push(flower); project.items[0].y = project.items[1].y = -60; });
  editor.preview.items[motif.id].width = 12;
  editor.select([tag.id]);
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /Everything else stays where it is\.$/);
  const most = numbers().at(-1);
  click(several(), most);
  const now = places();
  assert.deepEqual([now[0], now[1], now[2]], [['Tag', 0, -60], ['Scissors', 0, -60], ['Flower', 0, 70]]);
  const tags = now.filter(([name]) => name === 'Tag');
  assert.equal(tags.length, parseInt(most, 10));
  assert.ok(tags.length > 1 && tags.every(([, x, y]) => Math.abs(x) >= 45 || 70 - y >= 35), JSON.stringify(now));
  assertTagsApart(now.filter(([name]) => name !== 'Flower'), tags.length, 60, 40);
  editor.select([tag.id]);
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /There are \d already, and there is no free place for another one\. Without the other things there is room for 8\.$/);
});

// Names of 40 × 20 mm
function openNames(...names) {
  const items = names.map(([text, y]) => newItem('text', {y, settings: {text, font: 'script', height: 20}}));
  const runs = items.map(({id, y}) => ({item: id, points: [-20, y - 10, 20, y + 10]}));
  return open({items}, {blocks: [{color: '#000000', machine_name: 'Black', stitches: 900, minutes: 2, hint: '', runs}]});
}

test('things beside each other are copied together', () => {
  const editor = openNames(['Leo', -35], ['Emma', 35]);
  editor.select(editor.project.items.map(({id}) => id));
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /^How many of these in this hoop\?/);
  assert.deepEqual(numbers(), ['2', '3', '4 fills the hoop']);
  click(several(), '2');
  const places = () => editor.project.items.map(({settings, x, y}) => [settings.text, x, y]);
  assert.deepEqual(places().map(([text]) => text), ['Leo', 'Emma', 'Leo', 'Emma']);
  const [leo, emma, other, otherEmma] = places();
  assert.deepEqual([emma[1] - leo[1], emma[2] - leo[2]], [0, 70]);
  assert.deepEqual([otherEmma[1] - other[1], otherEmma[2] - other[2]], [0, 70]);
  // all four are two groups, and not something new
  editor.select(editor.project.items.map(({id}) => id));
  click(Panel(), 'Make several');
  assert.deepEqual(numbers(), ['3', '4 fills the hoop']);
  click(several(), '4 fills the hoop');
  assert.deepEqual(places().map(([text]) => text), ['Leo', 'Emma', 'Leo', 'Emma', 'Leo', 'Emma', 'Leo', 'Emma']);
});

test('a small name has a slider instead of many pictures', () => {
  const editor = openNames(['Mia', 0]);
  editor.select(editor.project.items.map(({id}) => id));
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /^How many “Mia” in this hoop\? All together 21 Put 21 in the hoop$/);
  const [slider] = all(several(), ({props}) => props.type === 'range');
  assert.deepEqual([slider.props.min, slider.props.max, slider.props.value].map(Number), [2, 21, 21]);
  slider.props.onInput({target: {value: '7'}});
  click(several(), 'Put 7 in the hoop');
  assert.equal(editor.project.items.length, 7);
  assert.equal(new Set(editor.project.items.map(({x, y}) => `${x} ${y}`)).size, 7);
  // there is an end to it, even if more would fit
  editor.undo();
  editor.edit('Resize', editor.project.items, (item) => editor.scale(item, 0.3, 0, 0));
  click(Panel(), 'Make several');
  click(several(), 'Put 40 in the hoop');
  assert.equal(editor.project.items.length, 40);
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /There are 40 already\. More are too many for one project\.$/);
});

test('a name which was written again is still one of the same names', () => {
  const editor = openNames(['Leo', -40], ['Leo', 40]);
  // the server gives saved projects back in alphabetical order, and the dialog has an order of its own
  editor.project.items[0].settings = {font: 'script', height: 20, text: 'Leo'};
  editor.select([editor.project.items[1].id]);
  click(Panel(), 'Make several');
  assert.doesNotMatch(textOf(several()), /Everything else/);
  click(several(), 'Put 21 in the hoop');
  assert.equal(editor.project.items.length, 21);
});

test('the number which is suggested is not too much for the machine', () => {
  const {editor, tag} = openTagOf(80, 56);
  // each of them has so many stitches
  const have = (count) => {
    const known = editor.scene.known.get(tag.id);
    editor.scene.known.set(tag.id, {...known, runs: [{color: '#f0f0f0', points: Array(2 * count).fill(0)}]});
    editor.preview.stats.stitches = count;
  };
  const suggested = () => all(several(), ({props}) => props['data-first']).map(textOf);
  editor.select([tag.id]);
  have(12000);
  click(Panel(), 'Make several');
  assert.deepEqual([numbers(), suggested()], [['2', '3', '4 fills the hoop'], ['4 fills the hoop']]);
  closePopover();
  have(16000);
  click(Panel(), 'Make several');
  assert.deepEqual([numbers(), suggested()], [['2', '3', '4 many stitches'], ['3']]);
  closePopover();
  // with more numbers it is said above the slider
  app.info.max_stitches = 10000;
  openNames(['Mia', 0]);
  const [name] = app.editor.project.items;
  app.editor.preview.stats.stitches = 900;
  app.editor.scene.known.get(name.id).runs[0].points = Array(1800).fill(0);
  click(Panel(), 'Make several');
  assert.match(textOf(several()), /Put 11 in the hoop$/);
  const [slider] = all(several(), ({props}) => props.type === 'range');
  slider.props.onInput({target: {value: '12'}});
  assert.match(textOf(several()), /many stitches: 12 Put 12 in the hoop$/);
  app.info.max_stitches = 50000;
});

test('whoever has something too large for two is told what helps', () => {
  const answer = () => {
    if (app.popover) closePopover();
    click(Panel(), 'Make several');
    assert.equal(all(several(), ({type}) => type === 'button').length, 0);
    return textOf(several()).replace(/^.*\? /, '');
  };
  const {editor, motif} = openTagOf(120, 100);
  assert.equal(answer(), 'It is too large for two.');
  editor.remove([motif]);
  assert.equal(answer(), 'It is too large for two. Two fit if it is 4.1 in wide.');
  // a design which was bought doesn't get much smaller
  app.stage.resizeLimits = () => ({low: 0.9, high: 1.2});
  assert.equal(answer(), 'It is too large for two.');
  // in the small hoop the large one helps
  openTagOf(80, 56);
  app.info.hoops = [app.editor.project.hoop, {id: '4x4', name: '4 × 4 in', width: 100, height: 100}];
  app.editor.change('Change hoop', (project) => { project.hoop = app.info.hoops[1]; });
  assert.equal(answer(), 'It is too large for two. The 5 × 7 in hoop has room for 4.');
});

test('when something on an applique is stitched can be seen and changed', () => {
  const {editor, tag, motif} = openTag();
  editor.select([tag.id]);
  assert.equal(byClass(Panel(), 'when-stitched').length, 0);
  editor.select([motif.id]);
  assert.match(textOf(byClass(Panel(), 'when-stitched')), /^Stitched before thread 4 So it doesn’t go through the back/);
  const open = () => button(Panel(), 'When it is stitched: before thread 4').props.onClick({currentTarget: element()});
  open();
  const {menu} = app.popover;
  assert.deepEqual(menu.map(({label, heading}) => label || heading).filter(Boolean),
    ['Choose for me', 'Stitch it before a step of “Tag”', 'Before 4, Gray (if it gets a back)', 'After everything']);
  assert.deepEqual(menu.filter(({checked}) => checked).map(({label}) => label), ['Choose for me']);
  const choose = (label) => { menu.find((entry) => entry.label === label).action(); return editor.item(motif.id).before_step; };
  assert.deepEqual(['Before 4, Gray (if it gets a back)', 'After everything', 'Choose for me'].map(choose), [2, 3, null]);
  // nobody knows whether this one has a back
  Object.assign(editor.preview.items[motif.id].on_applique, {before_step: null});
  assert.match(textOf(byClass(Panel(), 'when-stitched')), /^Stitched after the design below it If the design gets a back, choose “Before 4”\.$/);
  Object.assign(editor.preview.items[motif.id].on_applique, {back_step: null});
  assert.equal(textOf(byClass(Panel(), 'when-stitched')), 'Stitched after the design below it');
  editor.preview.items[motif.id].on_applique.is_unclear = true;
  assert.equal(textOf(byClass(Panel(), 'when-stitched')), 'Stitched after the design below it If the design gets a back, choose the step which holds it.');
  // over the edge no step is right
  Object.assign(editor.preview.items[motif.id].on_applique, {is_unclear: false, back_step: 2, over_edge: true});
  assert.equal(textOf(byClass(Panel(), 'when-stitched')), 'Stitched after the design below it');
});

test('a free place for a tag and for what is on it, if there is nothing else in the hoop', () => {
  const {editor, tag, motif, places} = openTagOf(60, 40);
  const check = (id, item) => { editor.preview.checks = [{id, level: 'warning', title: 'On top', detail: '', item, fix: null}]; };
  const undone = () => { editor.undo(); assert.deepEqual(places().map(([, x, y]) => [x, y]), [[0, 0], [0, 0]]); };
  editor.project.items.reverse();
  check('covered', tag.id);
  click(Panel(), 'Find a free place');
  assertSideBySide(editor.project.items, editor.project.hoop);
  undone();
  // a motif which is too large for the tag can be beside it, but letters fall apart there
  check('over-edge', motif.id);
  click(Panel(), 'Find a free place');
  assertSideBySide(editor.project.items, editor.project.hoop);
  undone();
  Object.assign(editor.item(motif.id), {type: 'text'});
  assert.ok(!textOf(Panel()).includes('Find a free place'));
  // on film a motif has no fabric there, either.  A tag has its own.
  Object.assign(editor.item(motif.id), {type: 'design'});
  editor.project.fabric = 'film';
  for (const id of ['over-edge', 'covered']) {
    check(id, motif.id);
    assert.ok(!textOf(Panel()).includes('Find a free place'), id);
  }
  check('covered', tag.id);
  assert.ok(textOf(Panel()).includes('Find a free place'));
});

test('what is on a tag stays in the hoop if the tag is deleted', () => {
  // like it stays where it is if only the tag is dragged: it can be for another tag
  const {editor, tag, places} = openTagOf(60, 40);
  const before = places();
  editor.remove([editor.item(tag.id)]);
  assert.deepEqual(places().map(([name]) => name), ['Scissors']);
  editor.undo();
  assert.deepEqual(places(), before);
});

test('the steps at the machine say what to do with the fabric', async () => {
  answers['POST /api/export'] = () => ({file: 'Bear.pes', place: 'Downloads', safe_to_unplug: false, note: ''});
  openApplique(['Black', 'Black']);
  openSend();
  click(dialog(), 'Save');
  await until(() => /At the machine/.test(textOf(dialog())));
  assert.match(textOf(dialog()), /Start with Black\. The machine stops 3 times for the next step\./);
  assert.match(textOf(byClass(dialog(), 'stops')), /^Thread 1 Lay the fabric over this line Thread 2 Trim the fabric close to the stitches$/);
});

// ------------------------------------------------------------------------------------------------------------ her own notes

const noteField = () => all(app.popover.content(), ({type}) => type === 'textarea')[0];
const notesOf = (editor) => editor.project.items.map(({notes}) => notes);
const notesInRow = (place) => byClass(byClass(Panel(), 'thread')[place], 'own-note').map((note) => textOf(note));
const formOfNote = () => textOf(app.popover.content());
const placesOfNote = () => all(app.popover.content(), ({props}) => props.role === 'radio').map(({props}) => `${props['aria-label']}${String(props['aria-checked']) === 'true' ? '*' : ''}`);

function openNoteOf(place, label = /^(Write a|Change the) note…$/) {
  byClass(Panel(), 'thread-more')[place].props.onClick({currentTarget: element()});
  const entry = app.popover.menu.find((other) => label.test(other.label || ''));
  assert.ok(entry, `${label} is not in: ${app.popover.menu.map((other) => other.label)}`);
  closePopover();
  entry.action();
  return entry.label;
}

function typeNote(text, key = 'Enter') {
  noteField().props.onInput({target: {value: text}});
  noteField().props.onKeydown({key, preventDefault: nothing});
  // the page does this for every popover
  if (key === 'Escape') cancelPopover();
}

// Different designs in one color, so they are in the same row
function openRow(...names) {
  const items = names.map(([name, y]) => newItem('design', {name, y, file: `${name}.pes`}));
  const editor = open({items}, {blocks: [block('#000000', 'Black', items[0].id, {runs: items.map(({id}) => ({item: id, points: [0, 0, 5, 5]}))})]});
  for (const {id, name} of items) Object.assign(editor.preview.items[id], {called: `“${name}”`, called_together: `“${name}”`});
  return editor;
}

// Two copies of the tag, which are made step by step at the same time
function openTwins() {
  const {editor, tag} = openTag();
  const {preview, project} = editor;
  project.items.push({...project.items[0], id: 'twin', y: 60});
  preview.items.twin = {...preview.items[tag.id], called: 'the lower “Tag”', called_together: '“Tag”'};
  Object.assign(preview.items[tag.id], {called: 'the upper “Tag”', called_together: '“Tag”'});
  // they take turns, so that the way is short
  preview.blocks = preview.blocks.map((block, index) => {
    const twins = block.runs.filter(({item}) => item === tag.id).map((run) => ({...run, item: 'twin'}));
    return {...block, runs: index % 2 ? [...twins, ...block.runs] : [...block.runs, ...twins]};
  });
  editor.scene.load(preview, project);
  editor.scene.sync(project);
  editor.select([]);
  return {editor, tag};
}

test('a note belongs to the step of the design and not to its place in the list', () => {
  const {editor, tag} = openTag();
  assert.equal(openNoteOf(1), 'Write a note…');
  assert.equal(noteField().props.value, '');
  typeNote('  gingham,\n not the cream ');
  assert.equal(app.popover, null);
  assert.deepEqual(notesOf(editor), [{'#222222': 'gingham, not the cream'}, {}]);
  assert.deepEqual([0, 1, 2, 3].map(notesInRow), [[], ['gingham, not the cream'], [], []]);
  assert.match(byClass(Panel(), 'thread-main')[1].props['aria-label'], /Your note: gingham, not the cream\. Change thread$/);
  // another thread, and another order
  recolor([{item: tag.id, source: '#222222'}], '#ed171f');
  const {preview} = editor;
  preview.blocks = [preview.blocks[2], preview.blocks[0], {...preview.blocks[1], color: '#ed171f'}, preview.blocks[3]];
  editor.scene.load(preview, editor.project);
  editor.scene.sync(editor.project);
  assert.deepEqual([0, 1, 2, 3].map(notesInRow), [[], [], ['gingham, not the cream'], []]);
  editor.undo();
  editor.undo();
  assert.deepEqual(notesOf(editor), [{}, {}]);
});

test('a note is changed and removed, and Esc leaves it as it was', () => {
  const {editor} = openTag();
  const steps = () => editor.past.map(({label}) => label);
  openNoteOf(3);
  typeNote('Mom’s scissors gold');
  assert.equal(openNoteOf(3), 'Change the note…');
  assert.equal(noteField().props.value, 'Mom’s scissors gold');
  typeNote('something else', 'Escape');
  assert.deepEqual(notesInRow(3), ['Mom’s scissors gold']);
  // nothing has changed, so there is nothing to undo
  openNoteOf(3);
  typeNote('Mom’s scissors gold ');
  assert.deepEqual(steps(), ['Write a note']);
  // a click beside it keeps what was typed, like in the other fields
  openNoteOf(3);
  const {rows, maxlength} = noteField().props;
  assert.ok(rows * 30 >= maxlength, 'there are about 30 letters in a line, and all of them can be seen');
  noteField().props.onInput({target: {value: 'x'.repeat(200)}});
  closePopover(false);
  assert.deepEqual(notesInRow(3), ['x'.repeat(80)]);
  openNoteOf(3);
  typeNote(' ');
  assert.deepEqual(notesOf(editor), [{}, {}]);
  assert.deepEqual(steps(), ['Write a note', 'Write a note', 'Remove the note']);
  editor.undo();
  assert.deepEqual(notesInRow(3), ['x'.repeat(80)]);
});

test('a click on a note changes the note and not the thread', () => {
  const {editor} = openTag();
  editor.project.items[0].notes = {'#111111': 'white felt'};
  const [note] = byClass(Panel(), 'own-note');
  let stopped = false;
  note.props.onClick({currentTarget: {closest: element}, stopPropagation: () => { stopped = true; }});
  assert.ok(stopped);
  assert.equal(noteField().props.value, 'white felt');
});

test('a note is for both copies, or only for the selected one', () => {
  const {editor, tag} = openTwins();
  openNoteOf(0);
  assert.deepEqual(placesOfNote(), []);
  typeNote('gingham');
  assert.deepEqual(notesOf(editor), [{'#111111': 'gingham'}, {}, {'#111111': 'gingham'}]);
  assert.deepEqual(notesInRow(0), ['gingham'], 'it is the same for both, so it is there once');
  editor.select([tag.id]);
  openNoteOf(0);
  assert.deepEqual(placesOfNote(), ['Both', 'Only the selected one*']);
  typeNote('white felt');
  assert.deepEqual(notesOf(editor), [{'#111111': 'white felt'}, {}, {'#111111': 'gingham'}]);
  // now each of them is changed for itself
  editor.select([]);
  openNoteOf(0, /“gingham”/);
  assert.deepEqual(placesOfNote(), []);
  assert.match(formOfNote(), /Only for the lower “Tag”/);
  typeNote('');
  assert.deepEqual(notesOf(editor), [{'#111111': 'white felt'}, {}, {}]);
});

test('a note for one copy leaves the one of the other copy alone', () => {
  const {editor} = openTwins();
  const [tag, motif] = editor.project.items;
  // after duplicating a tag its motif is selected, too
  editor.select([tag.id, motif.id]);
  assert.equal(openNoteOf(0), 'Write a note…');
  assert.deepEqual(placesOfNote(), ['Both', 'Only the selected one*']);
  typeNote('gingham');
  editor.select(['twin']);
  assert.equal(openNoteOf(0), 'Write a note…');
  assert.equal(noteField().props.value, '');
  assert.match(formOfNote(), /^Your note for thread 1 Only for the lower “Tag”/);
  typeNote('cream');
  assert.deepEqual(notesOf(editor), [{'#111111': 'gingham'}, {}, {'#111111': 'cream'}]);
  assert.equal(openNoteOf(0), 'Change the note…');
  assert.equal(noteField().props.value, 'cream');
});

test('different notes in a row say what they are for, always in the same order', () => {
  const {editor} = openTwins();
  const [upper, , lower] = editor.project.items;
  upper.notes = {'#111111': 'gingham', '#222222': 'blue felt', '#333333': 'gold'};
  lower.notes = {'#111111': 'cream', '#222222': 'red felt', '#333333': 'gold'};
  assert.deepEqual([0, 1, 3].map(notesInRow), [['The upper “Tag”: gingham', 'The lower “Tag”: cream'], ['The upper “Tag”: blue felt', 'The lower “Tag”: red felt'], ['gold']]);
  assert.match(byClass(Panel(), 'thread-main')[0].props['aria-label'], /Your note for the upper “Tag”: gingham\. Your note for the lower “Tag”: cream\./);
  // somebody could think that it is for both
  lower.notes = {};
  assert.deepEqual(notesInRow(0), ['The upper “Tag”: gingham']);
});

test('a note which is corrected stays where it was', () => {
  const {editor, tag, motif} = openTag();
  const {preview, project} = editor;
  Object.assign(preview.items[tag.id], {called: '“Tag”', called_together: '“Tag”'});
  // the motif has got the thread of the tag
  preview.blocks[1] = {...preview.blocks[1], runs: [...preview.blocks[1].runs, {item: motif.id, points: [0, 0, 9, 0]}]};
  project.items[1].colors = {'#c8a030': '#f0f0f0'};
  editor.scene.load(preview, project);
  // whoever has selected the motif, too, corrects the same note
  for (const [selected, text] of [[[], 'gingham'], [[tag.id, motif.id], 'checked'], [[motif.id], 'blue']]) {
    editor.change('Note', ({items}) => { items[0].notes = {'#222222': 'gingam'}; });
    editor.select(selected);
    assert.deepEqual(notesInRow(1), ['gingam']);
    assert.equal(openNoteOf(1), 'Change the note…');
    if (placesOfNote().length) all(app.popover.content(), ({props}) => props.role === 'radio')[0].props.onClick();
    typeNote(text);
    assert.deepEqual(notesOf(editor), [{'#222222': text}, {}]);
  }
});

test('a note for the step of a tag is not for the motif which has the same thread', () => {
  const {editor, tag, motif} = openTag();
  const {preview, project} = editor;
  Object.assign(preview.items[tag.id], {called: '“Tag”', called_together: '“Tag”'});
  Object.assign(preview.items[motif.id], {called: '“Scissors”', called_together: '“Scissors”'});
  const apart = preview.blocks;
  // the motif has the thread of the second step, so the machine doesn't stop between them
  const together = [apart[0], {...apart[1], runs: [...apart[1].runs, ...apart[2].runs]}, apart[3]];
  const show = (blocks, color) => {
    preview.blocks = blocks;
    editor.project.items[1].colors = {'#c8a030': color};
    editor.scene.load(preview, editor.project);
    editor.scene.sync(editor.project);
  };
  show(together, '#f0f0f0');
  editor.select([]);
  openNoteOf(1);
  assert.doesNotMatch(formOfNote(), /Only for/);
  typeNote('lay the felt here');
  assert.deepEqual(notesOf(editor), [{'#222222': 'lay the felt here'}, {}]);
  assert.deepEqual(notesInRow(1), ['lay the felt here'], 'it is for the step, so nothing has to say what it is for');
  // the motif gets another thread, and nobody has to lay felt for it
  show(apart, '#c8a030');
  assert.deepEqual([0, 1, 2, 3].map(notesInRow), [[], ['lay the felt here'], [], []]);

  // a note of its own says what it is for
  show(together, '#f0f0f0');
  editor.select([motif.id]);
  openNoteOf(1);
  all(app.popover.content(), ({props}) => props.role === 'radio')[1].props.onClick();
  typeNote('shiny');
  assert.deepEqual(notesOf(editor), [{'#222222': 'lay the felt here'}, {'#c8a030': 'shiny'}]);
  assert.deepEqual(notesInRow(1), ['lay the felt here', '“Scissors”: shiny']);
});

test('a note for a motif names it once, also if there are several of them', () => {
  const {editor, tag, motif} = openTag();
  const {preview, project} = editor;
  const places = ['the upper left', 'the upper right', 'the lower left', 'the lower right'];
  const motifs = places.map((place, index) => ({...project.items[1], id: index ? `copy ${index}` : motif.id, x: index % 2 * 40, y: Math.floor(index / 2) * 40, notes: {'#c8a030': 'shiny'}}));
  project.items = [project.items[0], ...motifs];
  Object.assign(preview.items[tag.id], {called: '“Tag”', called_together: '“Tag”'});
  motifs.forEach(({id}, index) => { preview.items[id] = {...preview.items[motif.id], called: `${places[index]} “Scissors”`, called_together: '“Scissors”'}; });
  // they have the thread of the second step of the tag
  for (const item of motifs) item.colors = {'#c8a030': '#f0f0f0'};
  preview.blocks = [preview.blocks[0], {...preview.blocks[1], runs: [...preview.blocks[1].runs, ...motifs.map(({id}) => ({...preview.blocks[2].runs[0], item: id}))]}, preview.blocks[3]];
  editor.scene.load(preview, project);
  editor.scene.sync(project);
  const notes = () => notesOf(editor).slice(1).map((note) => note['#c8a030']);
  assert.deepEqual(notesInRow(1), ['“Scissors”: shiny']);
  editor.select([]);
  openNoteOf(1, /shiny|Change the note/);
  assert.match(formOfNote(), /Only for “Scissors”/);
  closePopover();
  // the note of one of them, or of all of them
  editor.select([motifs[2].id]);
  openNoteOf(1, /shiny|Change the note/);
  assert.deepEqual(placesOfNote(), ['All of them', 'Only the selected one*']);
  typeNote('gold');
  assert.deepEqual(notes(), ['shiny', 'shiny', 'gold', 'shiny']);
  assert.deepEqual(notesInRow(1), ['The upper left “Scissors”, the upper right “Scissors” and the lower right “Scissors”: shiny', 'The lower left “Scissors”: gold']);
  editor.undo();
  openNoteOf(1, /shiny|Change the note/);
  all(app.popover.content(), ({props}) => props.role === 'radio')[0].props.onClick();
  typeNote('gold');
  assert.deepEqual(notes(), ['gold', 'gold', 'gold', 'gold']);
  assert.deepEqual(notesOf(editor)[0], {}, 'and not of the tag');
});

test('three things in a row are listed like in a sentence', () => {
  const editor = openRow(['Heart', -40], ['Rose', 0], ['Star', 40], ['Bear', 60]);
  for (const item of editor.project.items.slice(0, 3)) item.notes = {'#000000': 'the old spool'};
  assert.deepEqual(notesInRow(0), ['“Heart”, “Rose” and “Star”: the old spool']);
  openNoteOf(0);
  assert.match(formOfNote(), /Only for “Heart”, “Rose” and “Star”/);
});

test('what is just being typed into a note is kept when the window is closed', async () => {
  const {editor, tag} = openTag();
  openNoteOf(1);
  noteField().props.onInput({target: {value: 'gingham'}});
  leave();
  assert.deepEqual(notesOf(editor), [{'#222222': 'gingham'}, {}]);
  await until(() => sent('PUT /api/projects').length);
  assert.deepEqual(sent('PUT /api/projects').at(-1).body.items.find(({id}) => id === tag.id).notes, {'#222222': 'gingham'});
});

test('the app waits for a note which is being typed when its window is closed', () => {
  const {editor} = openTag();
  editor.saved = 'saved';
  const globals = {dispatchEvent: leave, PageTransitionEvent: class {}, stitchwell: {app}};
  Object.assign(globalThis, globals);
  try {
    new Function(PYTHON.script)();
    assert.equal(window.stitchwellApp.leave(), false);
    openNoteOf(1);
    noteField().props.onInput({target: {value: 'gingham'}});
    assert.equal(window.stitchwellApp.leave(), true);
  } finally {
    for (const name of [...Object.keys(globals), 'stitchwellApp']) delete globalThis[name];
  }
});

test('the note for a color which comes back says that it is for all of its stops', () => {
  const editor = openWithThreads(['#ed171f', 'Red'], ['#000000', 'Black'], ['#ed171f', 'Red']);
  editor.preview.items[editor.project.items[0].id].colors = ['#ed171f', '#000000'];
  editor.scene.load(editor.preview, editor.project);
  openNoteOf(2);
  assert.match(formOfNote(), /^Your note for threads 1 and 3 You see it again after sending and on the printed color sheet/);
  typeNote('Mom’s dark red');
  assert.deepEqual([0, 1, 2].map(notesInRow), [['Mom’s dark red'], [], ['Mom’s dark red']]);
  openNoteOf(1);
  assert.match(formOfNote(), /^Your note for thread 2 /);
});

test('the window for another thread leads to the note, too', () => {
  const {editor} = openTag();
  const change = (label) => {
    byClass(Panel(), 'thread-main')[1].props.onClick({currentTarget: element()});
    click(app.popover.content(), label);
  };
  change('Write a note…');
  typeNote('gingham');
  assert.deepEqual(notesOf(editor), [{'#222222': 'gingham'}, {}]);
  change('Change the note…');
  assert.equal(noteField().props.value, 'gingham');
});

test('Esc leaves the note as it was, also after something else in its window was clicked', () => {
  const {editor} = openTwins();
  editor.select(['twin']);
  openNoteOf(0);
  noteField().props.onInput({target: {value: 'cream'}});
  all(app.popover.content(), ({props}) => props.role === 'radio')[0].props.onClick();
  // the page does this for Esc, wherever the focus is
  cancelPopover();
  assert.equal(app.popover, null);
  assert.deepEqual(notesOf(editor), [{}, {}, {}]);
});

test('what is written stays in its place if new stitches replace the row', () => {
  const popover = {style: {}, offsetWidth: 292, offsetHeight: 160};
  const {querySelector} = document;
  Object.assign(globalThis, {innerWidth: 1440, innerHeight: 900});
  document.querySelector = () => popover;
  try {
    const row = Object.assign(new Element(), {isConnected: true, getBoundingClientRect: () => ({left: 1133, right: 1432, top: 377, width: 299})});
    openPopover({anchor: row, side: 'left', content: nothing});
    placePopover();
    const place = {...popover.style};
    assert.deepEqual(place, {left: '833px', top: '365px'});
    Object.assign(row, {isConnected: false, getBoundingClientRect: () => ({left: 0, right: 0, top: 0, width: 0})});
    placePopover();
    assert.deepEqual(popover.style, place);
  } finally {
    document.querySelector = querySelector;
    closePopover();
  }
});

test('a note changes nothing about the stitches', async () => {
  const colors = ['#000000', '#ed171f', '#008777'];
  answers['POST /api/stitch'] = (project) => {
    const [{id}] = project.items;
    const preview = stitchesFor(project, {blocks: colors.map((color) => block(color, 'Black', id)), thread_changes: 2});
    preview.items[id].colors = colors;
    return preview;
  };
  const project = {...newProject(), items: [newItem('design', {name: 'Rose', file: 'rose.pes'})]};
  const editor = (app.editor = new Editor(project, nothing));
  app.screen = 'hoop';
  editor.stitch();
  await until(() => editor.current);
  Panel();
  // how many changes there are without sorting the colors
  await until(() => editor.changes.size === 2);
  openNoteOf(0);
  typeNote('the old spool');
  assert.ok(editor.current, 'the checks are still right');
  assert.match(textOf(Panel()), /the old spool.*Everything looks good/);
  editor.undo();
  editor.redo();
  assert.ok(editor.current);
  // this is still known, too
  assert.match(textOf(Panel()), /There are as few as possible already/);
  assert.equal(sent('POST /api/stitch').length, 2);
  await editor.flush();
  assert.deepEqual(sent('PUT /api/projects').at(-1).body.items[0].notes, {'#000000': 'the old spool'});
});

test('the notes are among the steps at the machine', async () => {
  answers['POST /api/export'] = () => ({file: 'Bear.pes', place: 'Downloads', safe_to_unplug: false, note: ''});
  const stops = async () => {
    openSend();
    click(dialog(), 'Save');
    await until(() => /At the machine/.test(textOf(dialog())));
    const text = textOf(byClass(dialog(), 'steps')).match(/(Watch out for these stops|Your notes):.*/)?.[0];
    closeDialog();
    return text;
  };
  const editor = openApplique(['Black', 'Black']);
  editor.project.items[0].notes = {'#ed171f': 'Rose’s red'};
  assert.equal(await stops(), 'Watch out for these stops: Thread 1 Lay the fabric over this line Thread 2 Trim the fabric close to the stitches Thread 3 Rose’s red');
  const other = openWithThreads(['#ed171f', 'Red'], ['#000000', 'Black']);
  assert.equal(await stops(), undefined);
  other.project.items[0].notes = {'#000000': 'the thin one'};
  assert.equal(await stops(), 'Your notes: Thread 2 the thin one');
  // the same at several stops is there once
  openWithThreads(['#ed171f', 'Red'], ['#000000', 'Black'], ['#ed171f', 'Red']).project.items[0].notes = {'#ed171f': 'the old spool'};
  assert.equal(await stops(), 'Your notes: Threads 1 and 3 the old spool');
});

test('a note stays with its thread if the text gets another font', async () => {
  const fonts = {two: ['#111111', '#222222'], other: ['#222222', '#333333'], one: ['#222222']};
  const stitch = (project) => {
    const preview = stitchesFor(project);
    for (const {id, settings} of project.items) preview.items[id].colors = fonts[settings.font];
    return preview;
  };
  answers['POST /api/stitch'] = stitch;
  app.fonts = Object.entries(fonts).map(([id, {length}]) => ({...FONT, id, name: id, colors: length}));
  const change = async (font) => {
    const editor = open();
    Object.assign(editor.project.items[0], {settings: {text: 'Leo', font: 'two', height: 20}, notes: {'#111111': 'sage', '#222222': 'white'}});
    editor.preview = stitch(editor.project);
    openLettering({item: editor.project.items[0]});
    await until(() => sent('POST /api/stitch').length);
    byClass(dialog(), 'font').find((node) => textOf(node).startsWith(font)).props.onClick();
    byClass(dialog(), 'primary')[0].props.onClick();
    await until(() => !app.dialog);
    return notesOf(editor)[0];
  };
  assert.deepEqual(await change('other'), {'#222222': 'sage', '#333333': 'white'});
  assert.deepEqual(await change('one'), {'#222222': 'sage'});
});

// ---------------------------------------------------------------------------------------------------- send to the machine

const WARNING = {id: 'resized', level: 'warning', title: '“Rose” is 35% smaller than the original', detail: 'They get crowded.', item: null, fix: null};

test('warnings are shown before saving, but they do not stop it', () => {
  open({}, {checks: [WARNING]});
  openSend();
  assert.match(textOf(byClass(dialog(), 'warning')), /35% smaller/);
  assert.ok(!button(dialog(), 'Save').props.disabled);
});

test('the send dialog tells how to get to the same place in the hoop', async () => {
  answers['POST /api/export'] = () => ({file: 'Mia.pes', place: 'Downloads', safe_to_unplug: false, note: ''});
  const fix = {label: 'Center it', changes: []};
  const said = async (offset, unit) => {
    app.settings.unit = unit;
    open({}, {offset, checks: offset?.some(Boolean) ? [{...WARNING, id: 'off-center', title: 'The machine stitches it in the middle', detail: 'Here it is 30 mm above it.', fix}] : []});
    openSend();
    const before = textOf(byClass(dialog(), 'warning'));
    click(dialog(), 'Save');
    await until(() => /At the machine/.test(textOf(dialog())));
    const after = textOf(byClass(dialog(), 'steps'));
    closeDialog();
    return [before, after];
  };
  for (const [offset, unit, words] of [[[-10, -30.4], 'in', '1.18 in up and 0.39 in left'], [[-10, -30.4], 'mm', '30 mm up and 10 mm left'], [[0, 40], 'in', '1.57 in down'], [[12.5, 0], 'mm', '13 mm right']]) {
    const [before, after] = await said(offset, unit);
    assert.match(before, new RegExp(`On the machine it starts in the middle Move it ${words} with the arrows on its screen. Center it$`));
    assert.doesNotMatch(before, /30 mm above/);
    assert.match(after, new RegExp(`On the machine it starts in the middle. Move it ${words} with the arrows on its screen.`));
  }
  assert.match((await said(null, 'in'))[1], /There is no room to move it to the same place as here\. Hoop your fabric so that/);
  assert.doesNotMatch((await said([0, 0], 'in')).join(), /in the middle/);
});

test('errors and old stitches stop saving', () => {
  const editor = open({}, {checks: [{...WARNING, id: 'too-large', level: 'error', title: 'Too big for the hoop'}]});
  openSend();
  assert.ok(button(dialog(), 'Save').props.disabled);
  editor.preview.checks = [];
  assert.ok(!button(dialog(), 'Save').props.disabled);
  Object.defineProperty(editor, 'current', {value: false});
  assert.ok(button(dialog(), 'Save').props.disabled);
});

test('the name for the machine stays', () => {
  open();
  openSend();
  const [name] = all(dialog(), ({type}) => type === 'input');
  name.props.onInput({target: {value: 'Emma bib'}});
  closeDialog();
  assert.equal(app.editor.project.name, 'Emma bib');
});

test('the project is called like its text, until it gets a name of its own', () => {
  const editor = open();
  const {id} = editor.project.items[0];
  editor.editText(id, {settings: {text: 'Zoë', font: 'script', height: 20}});
  assert.equal(editor.project.name, 'Zoë');
  editor.change('Rename', (project) => { project.name = 'Bib'; });
  editor.editText(id, {settings: {text: 'Lia', font: 'script', height: 20}});
  assert.equal(editor.project.name, 'Bib');
});

test('long names are not cut in the middle of an emoji', () => {
  const editor = open();
  const [item] = editor.project.items;
  const family = '👩‍👩‍👧';
  editor.rename(item, `${'a'.repeat(79)}👶🏽b`);
  assert.equal(editor.project.items[0].name, `${'a'.repeat(79)}👶🏽`);
  editor.editText(item.id, {name: '', settings: {text: `${'a'.repeat(59)}${family}b`, font: 'script', height: 20}});
  editor.change('Delete', (project) => { Object.assign(project, {items: [], name: 'Untitled'}); });
  editor.addItems([newItem('text', {settings: {text: `${'a'.repeat(59)}${family}b`}})], 'Add');
  assert.equal(editor.project.name, `${'a'.repeat(59)}${family}`);
});

test('the player counts as many stitches as the panel', () => {
  const editor = openApplique(['Black', 'Black']);
  editor.preview.stats.stitches = 360;
  const player = app.player = new Player({...app.stage, coverBottom: nothing}, nothing);
  player.open(editor);
  player.pause();
  // two lines for each thread
  assert.equal(player.total, 8);
  assert.match(textOf(PlayerBar()), /Stitch 0 of 360/);
  player.seek(2);
  assert.match(textOf(PlayerBar()), /Thread 2 of 4 Stitch 90 of 360/);
  player.seek(8);
  assert.match(textOf(PlayerBar()), /Stitch 360 of 360/);
});

// ---------------------------------------------------------------------------------------------------- names and monograms

test('the threads for the letters and the frame of a monogram have names', async () => {
  answers['POST /api/stitch'] = (project) => {
    const answer = stitchesFor(project);
    answer.items[project.items[0].id].colors = ['#000001', '#000000'];
    return answer;
  };
  const settings = {text: 'KLM', font: 'script', height: 20, monogram: 'classic', frame: 'circle'};
  const swatches = () => byClass(dialog(), 'thread-button').map(({props}) => props['aria-label']);
  const show = async (colors) => {
    const editor = open();
    openLettering({item: {...editor.project.items[0], settings, colors}});
    await until(() => sent('POST /api/stitch').length && swatches().length === 2);
    return swatches();
  };
  assert.deepEqual(await show({}), ['Letters: Black', 'Frame: Black']);
  assert.deepEqual(await show({'#000000': '#008777', '#000001': '#ed171f'}), ['Letters: Teal Green', 'Frame: Red']);
  // the server must not give the frame the thread of the letters, or it could not be shown in another one
  assert.deepEqual(sent('POST /api/stitch').at(-1).body.items[0].colors, {'#000001': '#000001'});
});

test('the fonts show the beginning of a text with emoji', async () => {
  const editor = open();
  const text = `${'a'.repeat(17)}👶👶`;
  openLettering({item: {...editor.project.items[0], settings: {text, font: 'script', height: 20}}});
  const [image] = all(dialog(), ({type}) => type === 'img');
  assert.equal(image.props['data-source'], api.fontSampleUrl('script', `${'a'.repeat(17)}👶`));
});

const PEN = {...FONT, id: 'pen', name: 'Pen', min: 9, max: 40, monogram: true, note: 'It sinks into towels.', bold: {min: 14, max: 60, size: 16, note: ''}};
const CAPITALS = {...FONT, id: 'college', name: 'College', monogram: true, capitals_only: true};
const lettering = () => app.dialog.content();
const chosen = (label) => all(lettering(), ({props}) => props['aria-label'] === label && props.role === 'radiogroup').map((group) => textOf(all(group, ({props}) => props['aria-checked'] === 'true')))[0];
const fontButton = (name) => byClass(lettering(), 'font').find(({props}) => props['aria-label'].startsWith(name));
const heightOf = () => all(lettering(), ({type, props}) => type === 'input' && props.type === 'range')[0].props.value;
const draftOf = () => sent('POST /api/stitch').at(-1).body.items[0].settings;
const showText = (settings) => {
  const editor = open();
  openLettering({item: {...editor.project.items[0], settings: {text: 'Emma', height: 20, ...settings}}});
};

test('only fonts of single lines have a choice for the line', async () => {
  app.fonts = [FONT, PEN];
  showText({font: 'script'});
  assert.equal(chosen('Stitches'), undefined);

  fontButton('Pen').props.onClick();
  assert.equal(chosen('Stitches'), 'Hand-stitched');
  assert.equal(fontButton('Pen').props['aria-label'], 'Pen, 0.55–2.36 in');
  await until(() => sent('POST /api/stitch').length && draftOf().font === 'pen');
  // the height was chosen on purpose
  assert.deepEqual([draftOf().line, draftOf().height], ['bold', 20]);

  click(lettering(), 'Thin');
  assert.equal(chosen('Stitches'), 'Thin');
  assert.equal(fontButton('Pen').props['aria-label'], 'Pen, 0.35–1.57 in');
  assert.match(textOf(lettering()), /It sinks into towels/);
  fontButton('Script').props.onClick();
  assert.equal(chosen('Stitches'), undefined);
  // what was chosen stays
  fontButton('Pen').props.onClick();
  assert.equal(chosen('Stitches'), 'Thin');
});

test('the pictures of the fonts show the line which is chosen', () => {
  app.fonts = [FONT, PEN];
  showText({font: 'pen', line: 'bold'});
  const pictures = () => all(lettering(), ({type}) => type === 'img').map(({props}) => props['data-source']);
  assert.deepEqual(pictures(), [api.fontSampleUrl('script', 'Emma'), api.fontSampleUrl('pen', 'Emma', 'bold')]);
  click(lettering(), 'Thin');
  assert.deepEqual(pictures(), [api.fontSampleUrl('script', 'Emma'), api.fontSampleUrl('pen', 'Emma')]);
});

test('a text keeps its line, and a new one has the line which was used last', async () => {
  app.fonts = [PEN];
  Object.assign(app.settings, {font: 'pen', line: 'bold'});
  // a project from before there was a choice
  showText({font: 'pen', height: 10});
  assert.equal(chosen('Stitches'), 'Thin');
  click(lettering(), 'Done');
  await until(() => !app.dialog);
  assert.deepEqual([app.settings.line, app.editor.project.items[0].settings.height], ['thin', 10]);

  openLettering();
  assert.equal(chosen('Stitches'), 'Thin');
  closeDialog();
  delete app.settings.line;
  openLettering();
  assert.equal(chosen('Stitches'), 'Hand-stitched');
  // the size which looks good with it
  assert.match(textOf(lettering()), /Letter height 0.63 in/);
});

test('a monogram can have small letters', async () => {
  app.fonts = [PEN, CAPITALS];
  showText({text: 'KEL', font: 'pen', monogram: 'same'});
  const shown = () => all(byClass(lettering(), 'monogram'), ({type}) => type === 'input').map(({props}) => props.value).join('');
  assert.deepEqual([chosen('Letters'), shown()], ['ABC', 'KEL']);
  click(lettering(), 'abc');
  assert.equal(shown(), 'kel');
  await until(() => sent('POST /api/stitch').length && draftOf().small_letters);
  assert.equal(draftOf().text, 'kel');

  // there are no small ones
  fontButton('College').props.onClick();
  assert.deepEqual([chosen('Letters'), shown()], [undefined, 'KEL']);
  fontButton('Pen').props.onClick();
  assert.deepEqual([chosen('Letters'), shown()], ['abc', 'kel']);
  button(lettering(), 'Three letters in a circle').props.onClick();
  assert.deepEqual([chosen('Letters'), chosen('Stitches')], [undefined, undefined]);
});

test('the height comes back with the line it was chosen for', () => {
  app.fonts = [PEN];
  for (const [settings, other, same, meanwhile] of [[{height: 10}, 'Hand-stitched', 'Thin', 14], [{height: 50.8, line: 'bold'}, 'Thin', 'Hand-stitched', 40]]) {
    showText({font: 'pen', ...settings});
    click(lettering(), other);
    assert.equal(heightOf(), meanwhile);
    click(lettering(), same);
    assert.equal(heightOf(), settings.height);
    closeDialog();
  }
});

test('a monogram keeps a font which is good for it', () => {
  app.fonts = [{...CAPITALS, id: 'first', name: 'First'}, FONT, PEN];
  open();
  const font = () => byClass(lettering(), 'font').find(({props}) => props['aria-checked'] === 'true')?.props['aria-label'].split(',')[0];
  for (const [name, expected] of [['Pen', 'Pen'], ['Script', 'First']]) {
    openLettering();
    fontButton(name).props.onClick();
    click(lettering(), 'Monogram');
    assert.equal(font(), expected);
    assert.equal(chosen('Stitches'), name === 'Pen' ? 'Hand-stitched' : undefined);
    closeDialog();
  }
});

test('a name keeps the font of the monogram it was', () => {
  app.fonts = [{...CAPITALS, id: 'first', name: 'First'}, FONT, PEN];
  showText({text: 'KEL', font: 'pen', monogram: 'same', line: 'bold', height: 18});
  const font = () => byClass(lettering(), 'font').find(({props}) => props['aria-checked'] === 'true')?.props['aria-label'].split(',')[0];
  click(lettering(), 'Name');
  assert.deepEqual([font(), chosen('Stitches'), heightOf()], ['Pen', 'Hand-stitched', 18]);
  // each of them has its own as soon as somebody chooses one
  fontButton('Script').props.onClick();
  click(lettering(), 'Monogram');
  assert.equal(font(), 'Pen');
  click(lettering(), 'Name');
  assert.equal(font(), 'Script');
});

test('the first size of a text is easy to read', () => {
  const kinds = {classic: 'Big last name in the middle', same: 'Three letters, same size', single: 'One letter', pair: 'Two letters with &', circle: 'Three letters in a circle'};
  const fabrics = [...new Map(PYTHON.fabrics.map((fabric) => [fabric.min_letter_height, fabric])).values(), PYTHON.fabrics.find(({id}) => id === 'cotton')];
  const smallest = new Map(PYTHON.sizes.map(([font, line, kind, fabric, height]) => [[font, line, kind, fabric].join(), height]));
  app.info = {...app.info, fabrics: PYTHON.fabrics};
  const tooLarge = new Set();
  for (const font of PYTHON.fonts) {
    app.fonts = [font];
    for (const line of font.bold ? ['thin', 'bold'] : ['thin']) {
      for (const {id: fabric} of fabrics) {
        const readable = (kind) => smallest.get([font.id, line, kind, fabric].join());
        const about = (kind) => `${font.id}, ${line}, ${kind} on ${fabric}: ${heightOf()} instead of ${readable(kind)}`;
        app.settings = {unit: 'mm', font: font.id, line};
        open({fabric});
        openLettering();
        assert.ok(heightOf() >= readable('none'), about('none'));
        click(lettering(), 'Monogram');
        for (const [kind, name] of Object.entries(kinds)) {
          button(lettering(), name).props.onClick();
          const usual = kind === 'circle' ? 50 : (line === 'bold' ? font.bold : font).size;
          if (kind === 'classic' && heightOf() < readable(kind)) {
            tooLarge.add(font.id);
            assert.equal(heightOf(), usual);
          } else {
            // not larger than it has to be
            assert.ok(heightOf() >= readable(kind) && heightOf() <= Math.max(usual, readable(kind) + 1), about(kind));
          }
          const [{props}] = all(lettering(), ({type, props}) => type === 'input' && props.type === 'range');
          assert.ok(props.min <= props.value && props.value <= props.max, about(kind));
        }
        // a name doesn't need the height of the monogram it was
        button(lettering(), kinds.classic).props.onClick();
        click(lettering(), 'Name');
        assert.ok(heightOf() >= readable('none') && heightOf() <= Math.max((line === 'bold' ? font.bold : font).size, readable('none') + 1), about('none'));
        closeDialog();
        app.editor.close({giveUp: true});
      }
    }
  }
  // three letters with these flowers and animals would not fit into the hoop
  assert.deepEqual([...tooLarge], ['animals', 'mai_en_fleur', 'decadent_flowers_monogram']);
});

test('a size which somebody has chosen stays, also if it is small', () => {
  app.fonts = [PEN];
  showText({text: 'KEL', font: 'pen', monogram: 'classic', line: 'bold', height: 15});
  assert.equal(heightOf(), 15);
  for (const kind of ['One letter', 'Big last name in the middle']) {
    button(lettering(), kind).props.onClick();
    assert.equal(heightOf(), 15);
  }
  click(lettering(), 'Name');
  assert.equal(heightOf(), 15);
});

test('the next monogram is like the last one', async () => {
  app.fonts = [PEN];
  showText({text: 'kel', font: 'pen', monogram: 'same', small_letters: true, line: 'bold'});
  click(lettering(), 'Done');
  await until(() => !app.dialog);
  const kind = () => all(lettering(), ({props}) => props['aria-label'] === 'Monogram' && props.role === 'radiogroup')
    .flatMap((group) => all(group, ({props}) => props['aria-checked'] === 'true')).map(({props}) => props['aria-label']);
  openLettering();
  click(lettering(), 'Monogram');
  assert.deepEqual([kind(), chosen('Letters'), chosen('Stitches')], [['Three letters, same size'], 'abc', 'Hand-stitched']);
  closeDialog();

  // the first one of all
  for (const name of ['monogram', 'small_letters']) delete app.settings[name];
  openLettering();
  click(lettering(), 'Monogram');
  assert.deepEqual([kind(), chosen('Letters')], [['Big last name in the middle'], 'ABC']);
});

test('a file does not throw away what is typed just now', async () => {
  open();
  openLettering();
  await openFiles([{name: 'rose.pes'}]);
  assert.equal(app.dialog?.class, 'lettering');
  assert.match(app.toasts[0].text, /Finish the name first/);
  assert.deepEqual(sent('POST /api/files'), []);
});

test('Return takes the thread and nothing else', () => {
  let picked = null;
  let prevented = false;
  const [search] = all(ThreadPicker({current: '#000000', inUse: [], onPick: (color) => { picked = color; }}), ({type}) => type === 'input');
  search.props.onKeydown({key: 'Enter', target: {value: 'teal'}, preventDefault: () => { prevented = true; }, stopPropagation: nothing});
  assert.equal(picked, '#008777');
  assert.ok(prevented, 'the button which gets the focus back would be pressed by the same key');
});

test('the focus goes back after the dialog has been taken away', async () => {
  const order = [];
  app.update = () => { order.push('draw'); };
  document.activeElement = {focus: () => { order.push('focus'); }};
  openDialog({label: 'Test', content: () => []});
  order.length = 0;
  closeDialog();
  await wait();
  assert.deepEqual(order, ['draw', 'focus']);
});

// ------------------------------------------------------------------------------------------------------------ projects

test('a duplicated project gets a picture', async () => {
  const project = {...newProject(), name: 'Mia', items: [newItem('text')]};
  answers[`GET /api/projects/${project.id}`] = () => project;
  await duplicateProject({id: project.id, name: 'Mia'});
  const [twin] = sent('PUT /api/projects');
  assert.equal(twin.body.name, 'Mia copy');
  assert.notEqual(twin.body.id, project.id);
  assert.equal(sent('POST /api/stitch')[0].body.id, twin.body.id);
});

test('deleted projects can be put back', async () => {
  Object.assign(app, {screen: 'start', deleted: [{id: 'a1', name: 'Bib', changed: '2026-01-01T10:00:00+00:00', width: 0, height: 0}]});
  click(StartScreen(), '1 deleted project');
  assert.match(textOf(dialog()), /Bib/);
  click(dialog(), 'Put back');
  await until(() => !app.dialog);
  assert.equal(sent('POST /api/projects/a1/restore').length, 1);
});

test('stitches which are only shown in other colors are stitched once', async () => {
  const project = {...newProject(), items: [newItem('text')]};
  const session = new Session(project, nothing, {colors: {}});
  await session.stitch();
  session.project = {...project, items: [{...project.items[0], colors: {'#000000': '#ed171f'}}]};
  await session.stitch();
  assert.equal(sent('POST /api/stitch').length, 1);
  assert.ok(session.current);
});

// ------------------------------------------------------------------------------------------------------------ pictures

const picture = (values = {}) => ({id: 'dog.jpg', name: 'dog', type: 'picture', width: 1000, height: 1000, kind: 'photo', content: [0, 0, 1, 1], note: '', ...values});
const inSetup = () => app.setup?.session.project.items[0];

async function add(...files) {
  answers['POST /api/files'] = () => ({files, errors: []});
  await openFiles(files.map(({name}) => ({name})));
  await until(() => app.setup);
}

function openEmpty() {
  const project = newProject();
  app.editor = new Editor(project, nothing);
  return app.editor;
}

test('photos start as a sketch, everything else is filled', async () => {
  for (const [kind, style] of [['photo', 'sketch'], ['flat', 'filled'], ['drawing', 'filled']]) {
    openEmpty();
    await add(picture({kind}));
    assert.equal(inSetup().settings.style, style, kind);
    await cancelSetup();
  }
});

test('pictures in old projects keep their style', () => {
  open({items: [newItem('picture', {file: 'dog.jpg', width: 80, settings: {color_count: 4}})]});
  rememberFiles([picture()]);
  adjustPicture(app.editor.project.items[0]);
  assert.equal(button(SetupScreen(), 'Filled').props['aria-checked'], 'true');
});

test('a new picture is saved before anything is chosen', async () => {
  await add(picture(), picture({id: 'cat.jpg', name: 'cat'}));
  await until(() => sent('PUT /api/projects').some(({body}) => body.items.length === 2));
  changePicture((item, settings) => { item.settings = {...settings, style: 'outline'}; });
  await until(() => sent('PUT /api/projects').at(-1).body.items[0].settings.style === 'outline');
  assert.equal(app.screen, 'setup');
  finishSetup();
  assert.equal(inSetup().file, 'cat.jpg');
  finishSetup();
  assert.equal(app.screen, 'hoop');
  assert.deepEqual(app.editor.project.items.map(({file, settings}) => [file, settings.style]), [['dog.jpg', 'outline'], ['cat.jpg', 'sketch']]);
  assert.equal(app.editor.past.length, 1, 'one step takes both pictures away');
});

test('cancel takes only the new picture away', async () => {
  const editor = open();
  await add(picture());
  assert.equal(editor.project.items.length, 2);
  await cancelSetup();
  assert.deepEqual([app.screen, editor.project.items.map(({type}) => type), editor.past.length], ['hoop', ['text'], 0]);
});

test('cancel leaves no empty project behind', async () => {
  await add(picture());
  const {id} = app.editor.project;
  await until(() => sent(`PUT /api/projects/${id}`).length);
  await cancelSetup();
  assert.equal(app.screen, 'start');
  assert.equal(sent(`DELETE /api/projects/${id}`).length, 1);
});

test('the first size fits in the hoop, also if only a narrow part of a picture is left', async () => {
  openEmpty();
  answers['POST /api/stitch'] = ({items: [{width, x, y, id}], ...project}) => stitchesFor({...project, items: [{id, x, y}]}, {bounds: [-width / 2, -width, width / 2, width]});
  await add(picture({width: 2000, height: 1000}));
  assert.equal(inSetup().width, 100);
  await until(() => app.setup.session.current && inSetup().width < 100);
  assert.equal(inSetup().width, 72);
  assert.equal(app.editor.project.items[0].width, 72);
  changePicture((item) => { item.width = 90; });
  await until(() => app.setup.session.current);
  assert.equal(inSetup().width, 90, 'only the first time');
});

test('a picture which is dropped near the edge stays in the hoop', async () => {
  open();
  const {hoop} = app.editor.project;
  answers['POST /api/files'] = () => ({files: [picture()], errors: []});
  await openFiles([{name: 'dog'}], [60, -80]);
  const [, item] = app.editor.project.items;
  const isInside = () => Math.abs(item.x) + item.width / 2 < hoop.width / 2 && Math.abs(item.y) + item.width / 2 < hoop.height / 2;
  assert.ok(isInside() && item.x > 0 && item.y < 0, `${item.x} ${item.y}`);
  changePicture((next) => { next.width = 126; });
  finishSetup();
  const [, bigger] = app.editor.project.items;
  assert.deepEqual([bigger.x, Math.abs(bigger.y) + 63 < 90], [1, true]);
});

test('the original lies where the stitches are', () => {
  const file = picture({kind: 'flat', width: 1000, height: 500, content: [0.4, 0.2, 0.6, 0.8]});
  const item = {x: 10, y: 0, width: 100, settings: {}};
  const box = {known: true, center: [12, 0], width: 100, height: 150};
  const part = {part: [0.4, 0.2, 0.6, 0.8], center: [12, 0], width: 100};
  assert.deepEqual(motifOf(file), {part: part.part, width: 199.99999999999994, height: 300.00000000000006});
  assert.deepEqual(placeOf(item, file, box), part, 'the design is what is inside the margin');
  assert.deepEqual(placeOf(item, file, {...box, width: 20, height: 30}), {part: [0, 0, 1, 1], center: [10, 0], width: 100}, 'the design has the size of the whole picture');
  assert.equal(placeOf(item, file, {...box, height: 80}).width, 160, 'only a part of a photo is left');
  const exact = [0.3, -0.01, 0.7, 0.9];
  assert.deepEqual(placeOf(item, file, {...box, height: 80, part: exact}), {part: exact, center: [12, 0], width: 100}, 'the converter knows it');
  assert.deepEqual(motifOf(file, {background: 'keep'}).part, [0, 0, 1, 1]);
  assert.deepEqual(motifOf(file, {crop: [0.5, 0, 1, 1]}).part, [0.5, 0.2, 0.6, 0.8]);
});

test('the styles show the picture itself, after the stitches', async () => {
  openEmpty();
  let ready = null;
  answers['POST /api/stitch'] = (project) => new Promise((resolve) => { ready = () => resolve(stitchesFor(project)); });
  await add(picture({id: 'styles.jpg'}));
  await until(() => ready);
  assert.equal(sent('POST /api/style-picture').length, 0);
  assert.equal(all(SetupScreen(), ({type}) => type === 'img').length, 0);
  ready();
  await until(() => all(SetupScreen(), ({type}) => type === 'img').length === 3);
  assert.deepEqual(sent('POST /api/style-picture').map(({body}) => body.items[0].settings.style), ['filled', 'outline', 'sketch']);
  // another size needs no new pictures, other colors do
  for (const [change, count] of [[(item) => { item.width = 60; }, 3], [(item, settings) => { item.settings = {...settings, color_count: 3}; }, 6]]) {
    ready = null;
    changePicture(change);
    await until(() => ready);
    assert.equal(byClass(SetupScreen(), 'old').length, count - 3);
    ready();
    await until(() => app.setup.session.current && !app.setup.styles.request);
    assert.equal(sent('POST /api/style-picture').length, count);
  }
  assert.equal(byClass(SetupScreen(), 'old').length, 0);
});

test('a style without a picture has its symbol', async () => {
  openEmpty();
  answers['POST /api/style-picture'] = () => new Error('No');
  await add(picture({id: 'broken.jpg'}));
  await until(() => sent('POST /api/style-picture').length === 3 && !app.setup.styles.request);
  await wait(50);
  assert.equal(sent('POST /api/style-picture').length, 3);
  assert.equal(byClass(SetupScreen(), 'bird').length, 3);
});

test('a slow picture is compared with a quicker style', async () => {
  openEmpty();
  const verdict = {grade: 'fair', advice: 'About 1 hour 45 minutes at the machine.', slow: true};
  let grade = 'poor';
  answers['POST /api/stitch'] = (project) => (project.items[0].settings.style === 'sketch' ? {...stitchesFor(project, {minutes: 21}), verdict: {grade, advice: '', slow: false}} : {...stitchesFor(project, {minutes: 104}), verdict});
  await add(picture({id: 'slow.jpg'}));
  changePicture((item, settings) => { item.settings = {...settings, style: 'filled'}; });
  const compared = () => sent('POST /api/stitch').filter(({body}) => body.id.endsWith('-quicker')).length;
  await until(() => compared() === 1 && !app.setup.styles.request);
  assert.match(textOf(byClass(SetupScreen(), 'grade')), /at the machine\.$/, 'the other style would look bad');
  grade = 'good';
  changePicture((item) => { item.width = 90; });
  await until(() => app.setup.styles.quicker);
  assert.match(textOf(byClass(SetupScreen(), 'grade')), /This will sew all right About 1 hour 45 minutes at the machine\. The style “Sketch” takes about 21 minutes\.$/);
});

test('a sketch has only a few threads, and nothing is said twice', async () => {
  openEmpty();
  answers['POST /api/stitch'] = (project) => {
    const preview = stitchesFor(project);
    Object.assign(Object.values(preview.items)[0], {notes: ['Crop it.', 'Dots were left out.']});
    return {...preview, verdict: {grade: 'fair', advice: 'Crop it.', slow: false}};
  };
  await add(picture({id: 'rex.jpg'}));
  await until(() => app.setup.session.current);
  const range = () => all(SetupScreen(), (node) => node.props?.type === 'range' && node.props['aria-label'] === 'Thread colors')[0];
  for (const [style, most, now] of [['filled', 12, 6], ['sketch', 4, 4]]) {
    changePicture((item, settings) => { item.settings = {...settings, style}; });
    assert.deepEqual([Number(range().props.max), Number(range().props.value)], [most, now], style);
  }
  await until(() => app.setup.session.current);
  assert.equal(words(SetupScreen()).filter((text) => text.includes('Crop it.')).length, 1);
  assert.ok(words(SetupScreen()).includes('Dots were left out.'));
});

// --------------------------------------------------------------------------------------------------------------- units

test('lengths in sentences', () => {
  // the same as in test_units.py
  for (const [before, after] of [['It is 130.4 × 170 mm, the hoop has 130 × 180 mm.', 'It is 5.13 × 6.69 in, the hoop has 5.12 × 7.09 in.'],
    ['Make it 25.4 mm', 'Make it 1.0 in'], ['Only 13 mm high', 'Only 0.51 in high'], ['5 mmm, 5 hoops', '5 mmm, 5 hoops']]) {
    assert.equal(inUnits(before, 'in'), after);
    assert.equal(inUnits(before, 'mm'), before);
  }
});

test('every length is in the unit which is chosen', async () => {
  const tip = 'Keep the design below 45 mm high.';
  app.info.fabrics = FABRICS.map((fabric) => ({...fabric, tip}));
  app.fonts = [{...FONT, note: 'Below 7 mm a thinner thread is better.'}];
  const checks = ['error', 'warning', 'hint'].map((level) => ({id: level, level, title: `It is 140 × 190 mm (${level})`, detail: 'Letters are 3.5 mm high.', items: [], fix: {id: 'fit', label: 'Make it 120 mm wide'}}));
  const texts = {};
  for (const unit of ['in', 'mm']) {
    app.settings = {...app.settings, unit};
    const editor = open({}, {checks, bounds: [-20, -10, 20, 30], offset: [0, 10]});
    // the size in the other unit is there on purpose
    const [otherUnit] = words(byClass(Panel(), 'size-line'));
    const seen = words(Panel()).filter((text) => text !== otherUnit);
    byClass(Panel(), 'fabric-now')[0].props.onClick({currentTarget: element()});
    seen.push(...words(app.popover.content()));
    app.popover = null;
    openSend();
    seen.push(...words(dialog()));
    closeDialog();
    openLettering({item: editor.project.items[0]});
    seen.push(...words(dialog()));
    closeDialog();
    editor.close({giveUp: true});

    openEmpty();
    answers['POST /api/stitch'] = (project) => {
      const preview = stitchesFor(project, {checks});
      Object.assign(Object.values(preview.items)[0], {notes: ['The words are 4 mm high.']});
      return {...preview, verdict: {grade: 'fair', advice: 'Make it 90 mm wide.', slow: false}};
    };
    await add(picture({note: 'Made for a 100 × 130 mm hoop'}));
    await until(() => app.setup.session.current);
    seen.push(...words(SetupScreen()), ...app.toasts.map(({text}) => text));
    await cancelSetup();
    texts[unit] = seen.filter((text) => !['in', 'mm'].includes(text));
  }
  const wrong = {in: /\d ?(mm|cm)\b|millimeter/i, mm: /\d ?in\b(?! hoop)|inches/i};
  for (const [unit, pattern] of Object.entries(wrong)) assert.deepEqual(texts[unit].filter((text) => pattern.test(text)), [], unit);
  for (const expected of ['It is 5.51 × 7.48 in (error)', 'Letters are 0.14 in high.', 'Make it 4.72 in wide', 'Keep the design below 1.77 in high.', 'Below 0.28 in a thinner thread is better.', 'The words are 0.16 in high.',
    'Make it 3.54 in wide.', 'Made for a 3.94 × 5.12 in hoop']) {
    assert.ok(texts.in.some((text) => text.includes(expected)), `${expected} is missing in: ${texts.in.join(' | ')}`);
  }
});

test('the sheet has the unit which is chosen', async () => {
  globalThis.DOMParser = class {};
  open();
  openSend();
  answers['POST /api/sheet'] = () => new Error('No printer');
  await click(dialog(), 'Print');
  assert.equal(sent('POST /api/sheet')[0].path, '/api/sheet?unit=in');
});

test('a size stays as it was typed, although the stitches differ a little', async () => {
  const item = newItem('picture', {file: 'dog.jpg', width: 40});
  const stitches = (right) => ({color: '#000000', machine_name: 'Black', stitches: 900, minutes: 2, hint: '', runs: [{item: item.id, points: [-20, -10, right, 10]}]});
  const editor = open({items: [item]}, {blocks: [stitches(20)]});
  typeInto(widthField(), '2');
  assert.equal(widthField().props.value, '2.0');
  for (const [right, value] of [[25.7, '2.0'], [28, '2.1']]) {
    // the stitches for the new size
    const preview = stitchesFor(editor.project, {bounds: [-25.4, -12.7, 25.4, 12.7], blocks: [{...stitches(right), runs: [{item: item.id, points: [-25.4, -12.7, right, 12.7]}]}]});
    editor.scene.load(preview, editor.project);
    assert.equal(widthField().props.value, value);
  }
});

// ------------------------------------------------------------------------------------------- several things in the hoop

const across = ({x, y, width}, height = width) => ({left: x - width / 2, right: x + width / 2, top: y - height / 2, bottom: y + height / 2});
const touch = (one, two) => Math.min(one.right, two.right) > Math.max(one.left, two.left) && Math.min(one.bottom, two.bottom) > Math.max(one.top, two.top);
const isInHoop = ({left, right, top, bottom}, {width, height}) => left >= -width / 2 && right <= width / 2 && top >= -height / 2 && bottom <= height / 2;

function assertSideBySide(items, hoop) {
  const boxes = items.map((item) => across(item));
  for (const [index, box] of boxes.entries()) {
    assert.ok(isInHoop(box, hoop), `not in the hoop: ${JSON.stringify(box)}`);
    for (const other of boxes.slice(index + 1)) assert.ok(!touch(box, other), `on top of each other: ${JSON.stringify([box, other])}`);
  }
}

// a project with a picture of this size in the middle, everything is square
function openWithPicture(width) {
  answers['POST /api/stitch'] = (project) => {
    const preview = stitchesFor(project);
    for (const item of project.items) preview.items[item.id] = info(item, item.width, item.width);
    return preview;
  };
  const item = newItem('picture', {name: 'cat', file: 'cat.jpg', width});
  return open({name: 'cat', items: [item]}, {bounds: [-width / 2, -width / 2, width / 2, width / 2]});
}

test('several new pictures lie side by side', async () => {
  for (const count of [2, 3, 5]) {
    openEmpty();
    await add(...Array.from({length: count}, (_entry, index) => picture({id: `${index}.jpg`, name: `${index}`})));
    assertSideBySide(app.editor.project.items, app.editor.project.hoop);
    while (app.setup) await cancelSetup();
  }
});

test('a new picture goes to where the hoop is empty', async () => {
  const editor = openWithPicture(50);
  await add(picture());
  assertSideBySide(editor.project.items, editor.project.hoop);
  finishSetup();
  assertSideBySide(editor.project.items, editor.project.hoop);
  assert.equal(editor.past.length, 1);
});

test('without enough room everything gets smaller, but only if that is wanted', async () => {
  const editor = openWithPicture(100);
  answers['POST /api/files'] = () => ({files: [picture()], errors: []});
  await openFiles([{name: 'dog'}]);
  assert.match(textOf(dialog()), /together with “cat”\?/);
  assert.equal(editor.project.items.length, 1);
  click(dialog(), 'Make everything fit');
  await until(() => app.setup);
  assert.equal(editor.project.items.length, 2);
  assertSideBySide(editor.project.items, editor.project.hoop);
  finishSetup();
  const asBefore = () => assert.deepEqual(editor.project.items.map(({width, x, y}) => [width, x, y]), [[100, 0, 0]]);
  editor.undo();
  asBefore();

  await openFiles([{name: 'dog'}]);
  click(dialog(), 'Make everything fit');
  await until(() => app.setup);
  await cancelSetup();
  asBefore();
});

test('without enough room a new project is one click away', async () => {
  const editor = openWithPicture(100);
  answers['POST /api/files'] = () => ({files: [picture()], errors: []});
  await openFiles([{name: 'dog'}]);
  click(dialog(), 'New project');
  await until(() => app.setup);
  assert.notEqual(app.editor, editor);
  assert.deepEqual([editor.project.items.length, app.editor.project.items.map(({name}) => name)], [1, ['dog']]);
});

test('a design is not put on top of everything without a question', async () => {
  const design = (size) => ({id: 'rose.pes', name: 'rose', type: 'design', width: size, height: size, note: ''});
  const open100 = (size) => {
    const editor = openWithPicture(100);
    answers['POST /api/files'] = () => ({files: [design(size), ...(size === 90 ? [picture()] : [])], errors: []});
    return editor;
  };
  // a flower in a wreath
  const wreath = open100(40);
  await openFiles([{name: 'rose'}]);
  assert.equal(app.dialog, null);
  assert.equal(wreath.project.items.length, 2);

  let editor = open100(80);
  await openFiles([{name: 'rose'}]);
  assert.match(textOf(dialog()), /together with “cat”\? .* lies on top/);
  assert.equal(editor.project.items.length, 1);
  click(dialog(), 'Add anyway');
  assert.equal(editor.project.items.length, 2);

  // the hoop shows the new project, or she would move the old one
  editor = open100(80);
  app.stage.session = editor;
  await openFiles([{name: 'rose'}]);
  click(dialog(), 'New project');
  await until(() => app.editor !== editor && app.editor.project.items.length);
  assert.equal(app.stage.session, app.editor);

  // the picture which came with it is not forgotten
  editor = open100(90);
  await openFiles([{name: 'rose'}, {name: 'dog'}]);
  assert.match(textOf(dialog()), /Stitch them together with “cat”/);
  click(dialog(), 'New project');
  await until(() => app.editor !== editor && (app.setup || app.dialog));
  assert.deepEqual([editor.project.items.length, app.editor.project.items[0].name], [1, 'rose']);
});

test('no file is forgotten while there is a question about another one', async () => {
  answers['POST /api/files'] = (_body) => ({files: [{id: 'rose.pes', name: 'rose', type: 'design', width: 80, height: 80, note: ''}], errors: []});
  const uploads = () => requests.filter(({path}) => path === '/api/files').length;
  let editor = openWithPicture(100);
  openFromFinder([{name: 'rose.pes'}]);
  openFromFinder([{name: 'leaf.pes'}]);
  assert.match(textOf(dialog()), /Open 2 files in a new project\?/);
  click(dialog(), 'Cancel');
  await wait();
  assert.equal(uploads(), 0);

  await openFiles([{name: 'rose.pes'}]);
  assert.match(textOf(dialog()), /Stitch it together/);
  await openFiles([{name: 'leaf.pes'}]);
  assert.equal(uploads(), 1);
  click(dialog(), 'Cancel');
  // now it is asked about the other one
  await until(() => uploads() === 2 && app.dialog);
  click(dialog(), 'Cancel');

  // the old project can't be saved, and she leaves it without the last change
  editor = openWithPicture(30);
  editor.flush = async () => false;
  openFromFinder([{name: 'rose.pes'}]);
  click(dialog(), 'New project');
  await until(() => app.dialog && /not saved yet/.test(textOf(dialog())));
  click(dialog(), 'Leave without them');
  await until(() => app.editor && app.editor !== editor && app.editor.project.items.length);
  assert.equal(app.editor.project.items[0].name, 'rose');
});

test('a file from the Finder does not change what is in the hoop', async () => {
  answers['POST /api/files'] = () => ({files: [{id: 'rose.pes', name: 'rose', type: 'design', width: 20, height: 20, note: ''}], errors: []});
  const names = () => app.editor?.project.items.map(({name}) => name);
  let editor = openWithPicture(30);
  openFromFinder([{name: 'rose.pes'}]);
  assert.match(textOf(dialog()), /Open “rose\.pes” in a new project\?/);
  click(dialog(), 'New project');
  await until(() => app.editor && app.editor !== editor);
  assert.deepEqual([editor.project.items.length, names()], [1, ['rose']]);

  editor = openWithPicture(30);
  openFromFinder([{name: 'rose.pes'}]);
  click(dialog(), 'Add it here');
  await until(() => names().length === 2);
  assert.equal(app.editor, editor);

  // the app was started with it, and shows the last project
  editor = openWithPicture(30);
  openFromFinder([{name: 'rose.pes'}], true);
  await until(() => app.editor && app.editor !== editor);
  assert.deepEqual([app.dialog, names()], [null, ['rose']]);
});

test('what lies on top of something else can be moved to a free place', () => {
  const editor = openWithPicture(60);
  const [first] = editor.project.items;
  const second = {...first, id: 'second'};
  const check = {id: 'covered', level: 'warning', title: '“cat” lies on top of “cat”', detail: '', item: 'second', fix: null};
  open({items: [first, second]}, {bounds: [-30, -30, 30, 30], checks: [check]});
  click(Panel(), 'Find a free place');
  assertSideBySide(app.editor.project.items, app.editor.project.hoop);
  app.editor.undo();
  assert.deepEqual(app.editor.project.items.map(({x, y}) => [x, y]), [[0, 0], [0, 0]]);
});

test('what lies below makes room if nothing is free beside it', () => {
  const editor = openWithPicture(85);
  const [first] = editor.project.items;
  const small = {...first, id: 'second', name: 'star', width: 80};
  const check = {id: 'covered', level: 'warning', title: '“star” lies on top of “cat”', detail: '', item: 'second', fix: null};
  const place = () => app.editor.project.items.map(({x, y, width}) => [x, y, width]);
  open({items: [first, small]}, {bounds: [-42.5, -42.5, 42.5, 42.5], checks: [check]});
  click(Panel(), 'Find a free place');
  assertSideBySide(app.editor.project.items, app.editor.project.hoop);
  assert.deepEqual(place().map(([, , width]) => width), [85, 80], 'nothing gets smaller');
  const {top, bottom} = app.editor.scene.around(app.editor.project.items);
  assert.ok(Math.abs(top + bottom) < 0.2, 'and both together are in the middle, where the machine stitches them');
  app.editor.undo();
  assert.deepEqual(place(), [[0, 0, 85], [0, 0, 80]]);

  // really no room: it says so, and nothing moves
  const large = {...small, width: 120};
  open({items: [{...first, width: 125}, large]}, {bounds: [-62.5, -62.5, 62.5, 62.5], checks: [check]});
  click(Panel(), 'Find a free place');
  assert.match(app.toasts.at(-1).text, /There is not enough room beside it/);
  assert.deepEqual(place(), [[0, 0, 125], [0, 0, 120]]);
});

test('a name is never put on top of a picture, and gets smaller if there is only a little room', async () => {
  for (const [side, height] of [[100, 20], [128, 20]]) {
    const editor = openWithPicture(side);
    openLettering();
    const box = [-30, -14, 30, 14];
    answers['POST /api/stitch'] = (project) => stitchesFor(project, {bounds: box, blocks: [thread(project.items.at(-1), '#000000', 'Black', {runs: [{item: project.items.at(-1).id, points: box}]})]});
    all(dialog(), ({type}) => type === 'textarea')[0].props.onInput({target: {value: 'Emma', dataset: {}}});
    await until(() => !button(dialog(), 'Add to the hoop').props.disabled);
    click(dialog(), 'Add to the hoop');
    await until(() => editor.project.items.length === 2);
    const {settings, y} = editor.project.items[1];
    const half = 14 * settings.height / 20;
    assert.ok(settings.height <= height && y - half > side / 2 && y + half <= 90, `${side}: ${settings.height} ${y}`);
    editor.close({giveUp: true});
  }
});

test('a monogram beside something stays easy to read', async () => {
  app.fonts = [PEN];
  Object.assign(app.settings, {font: 'pen', line: 'bold'});
  // there is room for 80 % of it
  const editor = openWithPicture(136);
  const box = [-30, -11, 30, 11];
  answers['POST /api/stitch'] = (project) => stitchesFor(project, {bounds: box, blocks: [thread(project.items.at(-1), '#000000', 'Black', {runs: [{item: project.items.at(-1).id, points: box}]})]});
  openLettering();
  click(lettering(), 'Monogram');
  for (const index of [0, 1, 2]) {
    all(byClass(lettering(), 'monogram'), ({type}) => type === 'input')[index].props.onInput({target: {value: 'KEL'[index], closest: () => ({querySelectorAll: () => []})}});
  }
  await until(() => !button(dialog(), 'Add to the hoop').props.disabled);
  click(dialog(), 'Add to the hoop');
  await until(() => editor.project.items.length === 2);
  assert.equal(editor.project.items[1].settings.height, 21);
});

test('letters which no font has are not added', async () => {
  const editor = openWithPicture(50);
  openLettering();
  answers['POST /api/stitch'] = (project) => ({...stitchesFor(project), blocks: []});
  all(dialog(), ({type}) => type === 'textarea')[0].props.onInput({target: {value: 'Ж', dataset: {}}});
  await until(() => sent('POST /api/stitch').some(({body}) => body.items[0].settings.text === 'Ж'));
  await wait();
  assert.ok(button(dialog(), 'Add to the hoop').props.disabled);
  assert.equal(editor.project.items.length, 1);
});

// ------------------------------------------------------------------------------------------------- choosing the settings

test('a cropped picture gets as much room as the whole picture had', async () => {
  openEmpty();
  answers['POST /api/stitch'] = (project) => {
    const [item] = project.items;
    const [left, top, right, bottom] = item.settings.crop || [0, 0, 1, 1];
    const height = item.width * (bottom - top) / (right - left);
    return stitchesFor(project, {bounds: [-item.width / 2, -height / 2, item.width / 2, height / 2]});
  };
  await add(picture());
  await until(() => app.setup.session.current);
  assert.equal(inSetup().width, 100);
  // a tenth of the picture, and later all of it again
  for (const [crop, width] of [[[0.4, 0.4, 0.5, 0.5], 100], [[0.4, 0, 0.5, 1], 14.4], [null, 100]]) {
    cropPicture(crop);
    await until(() => app.setup.session.current);
    assert.equal(inSetup().width, width, JSON.stringify(crop));
  }
  await cancelSetup();

  open({items: [newItem('picture', {file: 'dog.jpg', width: 120})]});
  adjustPicture(app.editor.project.items[0]);
  cropPicture([0.2, 0.2, 0.6, 0.6]);
  assert.equal(inSetup().width, 120, 'a large picture stays large');
});

test('the size can be chosen before the picture is in the hoop', async () => {
  openEmpty();
  answers['POST /api/stitch'] = (project) => {
    // the outermost parts are left out
    const [item] = project.items;
    const half = 0.4 * item.width;
    return {...stitchesFor(project, {bounds: [-half, -10, half, 10], blocks: [thread(item, '#000000', 'Black', {runs: [{item: item.id, points: [-half, -10, half, 10]}]})]}), verdict: {grade: 'fair', advice: 'It is small. Make the picture 90 mm wide.', slow: false}};
  };
  app.settings.unit = 'mm';
  await add(picture());
  await until(() => app.setup.session.current);
  const field = () => all(SetupScreen(), ({type, props}) => type === 'input' && props['aria-label']?.startsWith('Width'))[0];
  assert.equal(field().props.value, '80');
  typeInto(field(), '60');
  await until(() => app.setup.session.current);
  assert.deepEqual([inSetup().width, field().props.value], [75, '60']);
  click(SetupScreen(), 'Make it 90 mm wide');
  assert.equal(inSetup().width, 112.5);
  typeInto(field(), '900');
  assert.equal(inSetup().width, 112.5);
  assert.match(app.toasts.at(-1).text, /900 mm is far too big/);
});

test('nothing is said about stitches which are not up to date', async () => {
  openEmpty();
  let ready = nothing;
  const answer = {grade: 'good', advice: '', slow: false};
  answers['POST /api/stitch'] = (project) => new Promise((resolve) => { ready = () => resolve({...stitchesFor(project), verdict: answer}); });
  await add(picture());
  await until(() => ready !== nothing);
  ready();
  await until(() => app.setup.session.current);
  assert.match(textOf(byClass(SetupScreen(), 'grade')), /This will sew well/);
  assert.ok(!button(SetupScreen(), 'Looks good').props.disabled);
  changePicture((item, settings) => { item.settings = {...settings, color_count: 3}; });
  assert.match(textOf(byClass(SetupScreen(), 'grade')), /Looking at it again/);
  assert.ok(button(SetupScreen(), 'Looks good').props.disabled);
  // nobody has to wait for a slow picture
  await until(() => app.setup.session.busy);
  app.setup.session.busy.since -= 5000;
  assert.ok(!button(SetupScreen(), 'Go on').props.disabled);
});

test('Back is called Cancel as soon as something would be lost', () => {
  open({items: [newItem('picture', {file: 'dog.jpg', width: 80})]});
  rememberFiles([picture()]);
  adjustPicture(app.editor.project.items[0]);
  button(SetupScreen(), 'Back');
  changePicture((item, settings) => { item.settings = {...settings, detail: 0.9}; });
  button(SetupScreen(), 'Cancel');
});

test('a picture which was only tried out is no deleted project, but it can come back', async () => {
  await add(picture());
  const {id} = app.editor.project;
  await until(() => sent(`PUT /api/projects/${id}`).length);
  await cancelSetup();
  app.deleted = [{id, name: 'dog', deleted: 1}];
  assert.doesNotMatch(textOf(StartScreen()), /deleted/i);
  const {action} = app.toasts.at(-1);
  assert.equal(action.label, 'Undo');
  action.run();
  await until(() => sent(`POST /api/projects/${id}/restore`).length);
  app.projects = [];
  assert.match(textOf(StartScreen()), /deleted/i);
});

test('Undo for a picture which was tried out is gone as soon as another one is opened', async () => {
  await add(picture());
  await cancelSetup();
  assert.match(app.toasts.at(-1).text, /was not kept/);
  await add(picture());
  assert.ok(app.setup);
  assert.deepEqual(app.toasts, []);
});

// --------------------------------------------------------------------------------------------------------------- files

test('files which are dropped while a picture is set up are not ignored', async () => {
  await add(picture());
  const before = sent('POST /api/files').length;
  await openFiles([{name: 'rose.pes'}]);
  assert.equal(sent('POST /api/files').length, before);
  assert.match(app.toasts.at(-1).text, /Finish this picture first, then add the next one\./);
});

test('a damaged project is not kept secret', async () => {
  let problem = 'One project could not be read any more.';
  answers['GET /api/projects'] = () => ({projects: [], problem});
  answers['GET /api/projects?trash=1'] = () => ({projects: []});
  await loadProjects();
  assert.deepEqual(app.toasts.map(({text, kind}) => [text, kind]), [[problem, 'problem']]);
  // the server says it once, so it stays when something is opened
  answers['POST /api/files'] = () => ({files: [], errors: []});
  await openFiles([{name: 'rose.pes'}]);
  assert.equal(app.toasts.length, 1);
  problem = '';
  await loadProjects();
  assert.equal(app.toasts.length, 1);
});

test('a folder is opened like a zip file', async () => {
  Object.assign(app.info, {picture_extensions: ['jpg', 'png'], design_extensions: ['dst', 'pes']});
  const files = (...names) => names.map((name) => ({name}));
  const chosen = (...names) => drops.choose(files(...names), 'Roses').map(({name}) => name);
  assert.deepEqual(chosen('rose.dst', 'rose.PES', 'rose.jpg', 'leaf.dst', '.DS_Store', 'license.txt'), ['rose.PES', 'leaf.dst'], 'every design once');
  assert.deepEqual(chosen('a.jpg', 'b.PNG', 'c.txt'), ['a.jpg', 'b.PNG']);
  assert.throws(() => chosen('c.txt', '._a.jpg'), /no pictures or designs in the folder “Roses”/);
  assert.throws(() => chosen(...Array.from({length: 21}, (_entry, index) => `${index}.pes`)), /21 designs in the folder “Roses”/);

  // as the browser gives it: the folder itself is a file, too, and its content comes in parts
  const file = (name) => ({isFile: true, isDirectory: false, name, file: (done) => done({name})});
  const folder = (name, ...entries) => ({isFile: false, isDirectory: true, name, createReader: () => {
    const parts = [entries.slice(0, 1), entries.slice(1), []];
    return {readEntries: (done) => done(parts.shift())};
  }});
  const roses = folder('Roses', file('rose.dst'), folder('PES', file('rose.pes'), file('leaf.pes')));
  const transfer = (...entries) => ({files: entries.map(({name}) => ({name})), items: entries.map((entry) => ({kind: 'file', webkitGetAsEntry: () => entry}))});
  assert.deepEqual((await drops.dropped(transfer(roses, file('dog.jpg')))).map(({name}) => name), ['dog.jpg', 'rose.pes', 'leaf.pes']);
  assert.deepEqual((await drops.dropped(transfer(file('dog.jpg')))).map(({name}) => name), ['dog.jpg']);

  const saysSo = async (...entries) => {
    app.toasts = [];
    await drops.dropped(transfer(folder('Roses', ...entries)));
    return app.toasts.some(({text}) => /The pictures in “Roses” are not opened/.test(text));
  };
  assert.ok(await saysSo(file('rose.pes'), file('dog.jpg')));
  assert.ok(!await saysSo(file('rose_4x4.pes'), file('rose_5x7.pes'), file('rose.jpg')), 'it only shows the design');
  assert.ok(!await saysSo(file('roses.zip'), file('preview.jpg')));
});

test('what can not be read is not sent', async () => {
  const folder = {name: 'Roses', slice: () => ({arrayBuffer: async () => { throw new Error('NotFoundError'); }})};
  await openFiles([folder]);
  assert.equal(sent('POST /api/files').length, 0);
  assert.match(app.toasts.at(-1).text, /Roses.*open it and drop/);
  assert.equal(app.opening, null);
});

test('many files which can not be used are one message', async () => {
  const errors = ['a.txt', 'b.txt', 'c.txt', 'd.txt'].map((name) => ({name, error: 'This is no picture.'}));
  const design = {id: 'rose.pes', name: 'rose', type: 'design', width: 40, height: 40, note: ''};
  answers['POST /api/files'] = () => ({files: [design], errors});
  await openFiles([...errors, {name: 'rose.pes'}]);
  assert.equal(app.toasts.length, 0);
  const text = textOf(dialog());
  for (const {name} of errors) assert.ok(text.includes(name), text);
  assert.match(text, /4 of 5 files/);
  assert.equal(app.editor.project.items.length, 1);
});

test('files which are dropped while others are opened are opened, too', async () => {
  let finish = nothing;
  answers['POST /api/stitch'] = (project) => stitchesFor(project, {bounds: [-15, -15, 15, 15]});
  const design = (name) => ({id: `${name}.pes`, name, type: 'design', width: 30, height: 30, note: ''});
  answers['POST /api/files'] = () => new Promise((resolve) => { finish = () => resolve({files: [design('rose')], errors: []}); });
  const first = openFiles([{name: 'rose.pes'}]);
  await until(() => finish !== nothing);
  await openFiles([{name: 'leaf.pes'}]);
  answers['POST /api/files'] = () => ({files: [design('leaf')], errors: []});
  finish();
  await first;
  await until(() => app.editor?.project.items.length === 2);
  assertSideBySide(app.editor.project.items.map((item) => ({...item, width: 30})), app.editor.project.hoop);
});

// --------------------------------------------------------------------------------------------------- threads and numbers

const thread = (item, color, name, values = {}) => ({color, machine_name: name, stitches: 100, minutes: 1, hint: '', runs: [{item: item.id, points: [0, 0, 5, 5]}], ...values});

function openWithThreads(...blocks) {
  const item = newItem('design', {name: 'rose', file: 'rose.pes'});
  const editor = open({items: [item]}, {blocks: blocks.map((values) => thread(item, ...values)), thread_changes: blocks.length - 1});
  editor.preview.items[item.id].colors = blocks.map(([color]) => color);
  editor.scene.load(editor.preview, editor.project);
  editor.scene.sync(editor.project);
  return editor;
}

test('a thread can be left out while the stitches are made', () => {
  const editor = openWithThreads(['#ed171f', 'Red'], ['#000000', 'Black']);
  recolor([{item: editor.project.items[0].id, source: '#ed171f'}], null);
  const text = textOf(Panel());
  assert.match(text, /Not stitched/);
  assert.equal(byClass(Panel(), 'thread').length, 1);
});

test('a thread is called what it looks like, not what the machine calls it', () => {
  openWithThreads(['#84583a', 'Amber Red', {looks: 'brown'}], ['#4a4a4a', 'Dark Gray', {looks: ''}], ['#6a6a6a', 'Dark Gray', {shade: 'the lighter one of two'}],
    ['#5a3a28', 'Dark Gray', {looks: 'dark brown', shade: 'the darker one of two'}]);
  const rows = byClass(Panel(), 'thread').map((row) => textOf(row));
  assert.match(rows[0], /Brown “Amber Red” on the machine/);
  assert.match(rows[1], /Dark Gray 100 stitches/);
  assert.match(rows[2], /Dark Gray The lighter one of two/);
  assert.match(rows[3], /Dark brown “Dark Gray” on the machine, the darker one of two/);

  // everywhere
  openDetails(element());
  assert.match(textOf(app.popover.content()), /Thread Brown 1 min/);
  assert.ok(!textOf(app.popover.content()).includes('Amber Red'));
  const player = app.player = new Player({...app.stage, coverBottom: nothing}, nothing);
  player.open(app.editor);
  player.pause();
  assert.match(textOf(PlayerBar()), /^Brown Thread 1 of 4/);
});

test('the steps at the machine have the same words', async () => {
  const editor = openWithThreads(['#84583a', 'Amber Red', {looks: 'brown'}], ['#000000', 'Black']);
  editor.preview.stats.topping = 'Water-soluble film';
  answers['POST /api/export'] = () => ({file: 'rose.pes', place: 'Downloads', safe_to_unplug: false, note: ''});
  openSend();
  await click(dialog(), 'Save');
  await until(() => /At the machine/.test(textOf(dialog())));
  const text = textOf(dialog());
  assert.match(text, /Start with the brown thread, the machine calls it “Amber Red”/);
  assert.match(text, /Put water-soluble film on top/);
  assert.match(textOf(Panel()), /Water-soluble film/);
});

test('the number of thread changes belongs to exactly this project', async () => {
  const editor = openWithThreads(['#ed171f', 'Red'], ['#000000', 'Black'], ['#008777', 'Teal Green']);
  const compared = [];
  answers['POST /api/stitch'] = (project) => { compared.push(project); return stitchesFor(project, {thread_changes: 5}); };
  assert.match(textOf(Panel()), /Same colors are stitched together/);
  await until(() => editor.changes.size === 2);
  assert.match(textOf(Panel()), /2 changes instead of 5/);
  editor.change('Move', (project) => { project.items[0].x = 7; });
  // nobody knows it before the new stitches are there
  Object.defineProperty(editor, 'current', {value: false, configurable: true});
  assert.match(textOf(Panel()), /Same colors are stitched together/);
  assert.doesNotMatch(textOf(Panel()), /instead of/);
  Object.defineProperty(editor, 'current', {value: true, configurable: true});
  editor.preview = {...editor.preview, stats: {...editor.preview.stats, thread_changes: 3}};
  Panel();
  await until(() => compared.length === 2);
  await until(() => /3 changes instead of 5/.test(textOf(Panel())));
});

test('the size of turned things is the one of their stitches', () => {
  // a diamond: its box is a square which stands on a corner after turning it
  const item = newItem('design', {name: 'diamond', file: 'diamond.pes', rotation: 45});
  const project = {...newProject(), items: [item]};
  const preview = stitchesFor(project, {bounds: [-20, -20, 20, 20], blocks: [thread(item, '#000000', 'Black', {runs: [{item: item.id, points: [-20, 0, 0, -20, 20, 0, 0, 20]}]})]});
  // the stitches of the server are turned already
  const cos = Math.SQRT1_2;
  preview.blocks[0].runs[0].points = [[-20, 0], [0, -20], [20, 0], [0, 20]].flatMap(([x, y]) => [cos * (x - y), cos * (x + y)]);
  preview.items[item.id] = {...info(item, 40, 40), rotation: 45};
  const scene = new Scene(project);
  scene.load(preview, project);
  scene.sync(project);
  const {width, height} = scene.around(project.items);
  assert.deepEqual([width, height].map((value) => Math.round(value)), [28, 28]);
});

// ----------------------------------------------------------------------------------------------------- working in the hoop

const boxes = (...names) => names.map((name) => newItem('design', {id: name, name, file: `${name}.pes`}));
const order = (editor) => editor.project.items.map(({name}) => name).join('');

test('a typed size of a text is reached, although its frame does not grow with it', () => {
  const item = newItem('text', {settings: {text: 'M', font: 'script', height: 20, monogram: 'single', frame: 'circle'}});
  // 6 mm of it are always the same
  const widthOf = ({settings}) => 6 + 1.7 * settings.height;
  const stitched = (project) => {
    const half = widthOf(project.items[0]) / 2;
    return [{bounds: [-half, -half, half, half], blocks: [thread(item, '#000000', 'Black', {runs: [{item: item.id, points: [-half, -half, half, half]}]})]}];
  };
  const editor = open({items: [item]}, ...stitched({items: [item]}));
  app.settings.unit = 'mm';
  typeInto(widthField(), '80');
  for (let tries = 0; tries < 3; tries++) {
    editor.scene.load(stitchesFor(editor.project, ...stitched(editor.project)), editor.project);
    editor.scene.sync(editor.project);
    Panel();
  }
  assert.ok(Math.abs(widthOf(editor.project.items[0]) - 80) < 0.3, `${widthOf(editor.project.items[0])}`);
  assert.equal(editor.past.length, 1);
  editor.undo();
  assert.equal(editor.project.items[0].settings.height, 20);
});

test('the reason why nothing is saved can be read', async () => {
  const editor = open();
  answers['PUT /api/projects'] = () => new Error('Your disk is full. Delete something first.');
  editor.change('Move', (project) => { project.items[0].x = 7; });
  await until(() => editor.saved === 'failed');
  const [state] = byClass(HoopScreen(), 'title-state');
  assert.match(textOf(state), /Your disk is full\.$/);
  assert.match(state.props.title, /Delete something first/);
});

test('several things are put on top together', () => {
  const editor = open({items: boxes('a', 'b', 'c', 'd')});
  const pick = (names) => editor.project.items.filter(({name}) => names.includes(name));
  for (const [names, steps, expected] of [['ac', Infinity, 'bdac'], ['bd', -Infinity, 'bdac'], ['a', -1, 'badc'], ['b', 1, 'abdc'], ['dc', 1, 'abdc'], ['ab', Infinity, 'dcab'], ['dc', 1, 'adcb']]) {
    editor.restack(pick(names), steps);
    assert.equal(order(editor), expected, `${names} ${steps}`);
  }
});

test('the menu copies and pastes', () => {
  const editor = open({items: boxes('a', 'b')});
  const menu = () => itemMenu([editor.project.items[0]]);
  menu().find(({label}) => label === 'Copy').action();
  menu().find(({label}) => label === 'Paste').action();
  assert.equal(editor.project.items.length, 3);
  copyItems([]);
  pasteItems();
  assert.equal(editor.project.items.length, 4, 'nothing to copy leaves what was copied before');
});

test('a project is called like what is in it', () => {
  const editor = open({name: 'a', items: boxes('a', 'b')});
  editor.restack([editor.project.items[0]], Infinity);
  assert.equal(editor.project.name, 'a', 'another order is no other project');
  editor.select(['a']);
  editor.remove();
  assert.equal(editor.project.name, 'b');
  editor.select(['b']);
  editor.remove();
  assert.equal(editor.project.name, 'Untitled');
  editor.undo();
  editor.change('Rename', (project) => { project.name = 'For Mia'; });
  editor.select(['b']);
  editor.remove();
  assert.equal(editor.project.name, 'For Mia');
});

test('the second click of a double click does not hit what the first one has brought', () => {
  const target = (text) => { const found = {textContent: text, closest: (names) => (names.includes('button') ? found : null)}; return found; };
  const at = (element, x = 10, detail = 1) => ({target: element, clientX: x, clientY: 10, detail});
  const [send, close] = [target('Send to the machine'), target('Close')];
  assert.equal(isSecondClick(at(send)), false);
  assert.equal(isSecondClick(at(close)), true, 'another button is there now');
  const undo = target('');
  assert.deepEqual([200, 200, 200].map((x) => isSecondClick(at(undo, x))), [false, false, false], 'three steps back');
  const watch = target('Watch it stitch');
  assert.equal(isSecondClick(at(watch, 400)), false);
  watch.textContent = 'Stop watching';
  assert.equal(isSecondClick(at(watch, 400)), true, 'the same button does something else now');
  assert.equal(isSecondClick(at(close, 600)), false, 'somewhere else');
  assert.equal(isSecondClick(at(send, 600, 0)), false, 'with the keyboard');
});
