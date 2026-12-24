// Authors: see git history
//
// Copyright (c) 2026 Authors
// Licensed under the GNU GPL version 3.0 or later.  See the file LICENSE for details.

const token = document.querySelector('meta[name="token"]')?.content || '';

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

// There is a newer request, nobody waits for this one
export const isOutdated = (error) => error.status === 409 || error.name === 'AbortError';

async function call(method, path, {body, signal, keepalive, as = 'json'} = {}) {
  const headers = {'X-Token': token};
  let payload = body;
  if (body !== undefined && !(body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    payload = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, {method, headers, body: payload, signal, keepalive});
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new ApiError('Stitchwell is not answering. Try again in a moment. If that does not help, quit the app and open it again.', 0);
  }
  if (!response.ok) {
    let message = '';
    try {
      message = (await response.json()).error;
    } catch {
      // no explanation
    }
    throw new ApiError(message || 'That did not work. Please try again.', response.status);
  }
  if (as === 'text') return response.text();
  if (as === 'blob') return response.blob();
  return response.status === 204 ? {} : response.json();
}

const withToken = (path) => `${path}${path.includes('?') ? '&' : '?'}token=${encodeURIComponent(token)}`;
const part = encodeURIComponent;

export const api = {
  app: () => call('GET', '/api/app'),
  saveSettings: (settings) => call('PUT', '/api/settings', {body: settings, keepalive: true}),
  upload(files) {
    const form = new FormData();
    for (const file of files) form.append('file', file, file.name || 'Picture.png');
    return call('POST', '/api/files', {body: form});
  },
  file: (id) => call('GET', `/api/files/${part(id)}`),
  stitch: (project, signal) => call('POST', '/api/stitch', {body: project, signal}),
  stylePicture: (project, signal) => call('POST', '/api/style-picture', {body: project, signal, as: 'blob'}),
  fonts: () => call('GET', '/api/fonts'),
  projects: () => call('GET', '/api/projects'),
  deletedProjects: () => call('GET', '/api/projects?trash=1'),
  project: (id) => call('GET', `/api/projects/${part(id)}`),
  saveProject(project, leaving = false) {
    // browsers refuse big bodies for requests which survive the page
    return call('PUT', `/api/projects/${part(project.id)}`, {body: project, keepalive: leaving && JSON.stringify(project).length < 60000});
  },
  deleteProject: (id) => call('DELETE', `/api/projects/${part(id)}`),
  restoreProject: (id) => call('POST', `/api/projects/${part(id)}/restore`, {body: {}}),
  progress: (id) => call('GET', `/api/progress/${part(id)}`),
  drives: () => call('GET', '/api/drives'),
  exportDesign: (body) => call('POST', '/api/export', {body}),
  reveal: () => call('POST', '/api/reveal', {body: {}}),
  share: () => call('POST', '/api/share', {body: {}}),
  sheet: (project, unit) => call('POST', `/api/sheet?unit=${unit}`, {body: project, as: 'text'}),

  thumbnailUrl: (file) => withToken(`/api/files/${part(file)}/thumbnail`),
  pictureUrl: (file) => withToken(`/api/files/${part(file)}/picture`),
  projectThumbnailUrl: (project) => withToken(`/api/projects/${part(project.id)}/thumbnail?changed=${part(project.changed || '')}`),
  fontSampleUrl: (font, text, line = 'thin') => withToken(`/api/fonts/${part(font)}/sample?text=${part(text)}${line === 'thin' ? '' : `&line=${part(line)}`}`),
};
