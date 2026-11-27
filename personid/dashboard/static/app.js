"use strict";
/* Person ID dashboard. Plain JavaScript, no framework. The page polls /api/state every second. Detection's video is
   its own native window; the only video here is the camera preview (an MJPEG stream from /api/camera/live). Text from
   the server (names, file names, log lines) is always inserted with textContent, never as HTML. */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const SVG_NS = "http://www.w3.org/2000/svg";

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;  // "no child", not the text "null"
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}
function icon(paths, { size = 18, fill = "none", stroke = "currentColor", width = 2 } = {}) {  // small inline icons
  const svg = document.createElementNS(SVG_NS, "svg");
  for (const [k, v] of Object.entries({ width: size, height: size, viewBox: "0 0 24 24", fill, stroke, "stroke-width": width, "aria-hidden": "true" })) svg.setAttribute(k, v);
  for (const d of paths) { const p = document.createElementNS(SVG_NS, "path"); p.setAttribute("d", d); svg.append(p); }
  return svg;
}

class ApiError extends Error {}
async function api(path, { method = "GET", json, body } = {}) {
  const options = { method, headers: {} };
  if (json !== undefined) { options.body = JSON.stringify(json); options.headers["Content-Type"] = "application/json"; }
  else if (body) options.body = body;
  const response = await fetch(path, options);
  let data = {};
  try { data = await response.json(); } catch (_) { /* not JSON */ }
  if (!response.ok) throw new ApiError(data.error || `The server answered ${response.status}`);
  return data;
}
const enc = encodeURIComponent;

const S = { state: null, view: "home", person: null, files: null, cams: [], query: "", tab: "control", offline: 0,
            uploading: false, scanning: false, starting: false, stopping: false, wasRunning: false, preview: false,
            lastJobId: 0, lastJobState: "", eventsAt: 0, openSessions: new Set() };

/* Rebuild a part of the page only when its data changed. Replacing a list every second would swallow clicks: the
   mouse-down lands on an element that is gone by the time the mouse-up arrives, and the browser drops the click. */
const SIG = {};
function memo(key, value, build) {
  const signature = JSON.stringify(value);
  if (SIG[key] === signature) return;
  build();
  SIG[key] = signature;
}

/* ---------- theme ---------- */
const THEMES = ["deck", "night"];  // light and dark; a saved choice of anything else falls back to the system setting
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $$("[data-theme-pick]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.themePick === theme)));
  try { localStorage.setItem("personid-theme", theme); } catch (_) { /* private mode: just not remembered */ }
}
function initialTheme() {
  try { const saved = localStorage.getItem("personid-theme"); if (THEMES.includes(saved)) return saved; } catch (_) { /* no storage */ }
  return matchMedia("(prefers-color-scheme: dark)").matches ? "night" : "deck";
}

/* ---------- dialogs ---------- */
function dialog({ title = "Person ID", message = "", buttons = ["OK"], input = null }) {
  return new Promise((resolve) => {
    const field = input === null ? null : h("input", { type: "text", value: input, "aria-label": message });
    const close = (button) => { overlay.remove(); document.removeEventListener("keydown", onKey, true); resolve({ button, value: field ? field.value.trim() : "" }); };
    const onKey = (event) => {
      if (event.key === "Escape") { event.preventDefault(); close(buttons[buttons.length - 1]); }
      if (event.key === "Enter" && document.activeElement && document.activeElement.tagName !== "BUTTON") { event.preventDefault(); close(buttons[0]); }
    };
    const overlay = h("div", { class: "overlay" },
      h("div", { class: "dialog", role: "dialog", "aria-modal": "true", "aria-label": title },
        h("h3", {}, title), h("p", {}, message), field,
        h("div", { class: "dbtns" }, buttons.map((label, i) => h("button", { class: i === 0 ? "key go" : "key", "data-default": i === 0 ? "1" : null, onclick: () => close(label) }, label)))));
    $("#modal-root").append(overlay);
    document.addEventListener("keydown", onKey, true);
    (field || $("[data-default]", overlay)).focus();
  });
}
const alertBox = (message, title = "Person ID") => dialog({ title, message });

/* ---------- polling ---------- */
async function refresh() {
  try {
    S.state = await api("/api/state");
    S.offline = 0;
  } catch (_) {
    if (++S.offline === 3) alertBox("The dashboard has stopped.\nYou can close this window.");
    return;
  }
  render();
}

function render() {
  const { engine, job, people, here, camera } = S.state;
  if (S.view === "person" && !people.some((p) => p.name === S.person)) showView("home");  // removed elsewhere
  renderStatus(engine, camera, people);
  renderLaunch(engine);
  renderPeople(people);
  renderPerson(people, job);
  renderJob(job);
  renderCamera(engine, camera);
  renderActivity(engine, here);
  if (S.state.settings_error && S.shownSettingsError !== S.state.settings_error) {  // hand-edited or half-written dashboard.json
    S.shownSettingsError = S.state.settings_error;
    alertBox(`dashboard.json cannot be used, so defaults are shown:\n${S.state.settings_error}\n\nFix or delete that file.`);
  }
  if (S.view === "person" && S.files === null) loadFiles();
  if (S.tab === "activity" && Date.now() - S.eventsAt > 3000) loadSessions();
  watchEngineExit(engine);
  watchJob(job);
}

/* ---------- status display and launch ---------- */
function camMatches(cam, setting) {
  if (setting.device) return cam.select.device === setting.device || cam.node === setting.device;
  return setting.index !== undefined && cam.number === setting.index;
}
const camName = (cam) => cam.name.replace(/_/g, " ");  // the system names cameras like "Integrated_Webcam_HD"
function launchState(engine) {
  if (engine.running && engine.ready) return "running";
  if (S.starting || engine.running) return "starting";  // spawned, but the models are still loading
  return "idle";
}
function renderStatus(engine, setting, people) {
  const state = launchState(engine);
  $("#lcd-word").textContent = { idle: "READY", starting: "STARTING", running: "RUNNING" }[state];
  $("#lamp-text").textContent = { idle: "idle", starting: "loading", running: "live" }[state];
  $("#lamp").className = `lamp${state === "idle" ? "" : " on"}${state === "starting" ? " pulse" : ""}`;
  const cam = S.cams.find((c) => camMatches(c, setting));
  $("#lcd-cam").textContent = cam ? camName(cam) : (setting.device || (setting.index !== undefined ? `camera ${setting.index}` : "default camera"));
  $("#lcd-res").textContent = setting.width ? `${setting.width}×${setting.height}` : "";
  const looking = people.filter((p) => p.enabled && p.photos > 0).length;
  $("#lcd-people").textContent = `${looking} of ${people.length} ${people.length === 1 ? "person" : "people"}`;
}
function renderLaunch(engine) {
  const state = launchState(engine);
  memo("launch", state, () => {
    const b = $("#btn-launch");
    b.className = `key big ${state === "running" ? "run" : "go"}${state === "starting" ? " starting" : ""}`;
    b.disabled = state !== "idle";
    b.setAttribute("aria-busy", String(state === "starting"));
    if (state === "idle") b.replaceChildren(icon(["M6 3l15 9-15 9z"], { size: 16, fill: "currentColor", stroke: "none" }), "Launch");
    else if (state === "starting") {
      const spinner = icon(["M21 12a9 9 0 1 1-9-9"], { width: 2.4 }); spinner.classList.add("spin");
      b.replaceChildren(spinner, "Starting…", h("span", { class: "sweep", "aria-hidden": "true" }));
    } else b.replaceChildren(h("span", { class: "dot pulse" }), "Running");
  });
  $("#btn-stop").disabled = !engine.running || S.stopping;
}
function watchEngineExit(engine) {  // detection that dies on its own (camera unplugged, bad config) must say why
  if (S.wasRunning && !engine.running && !S.stopping && !S.starting && engine.exit_code) {
    const tail = engine.log.filter((l) => l.trim()).slice(-3).join("\n");
    alertBox(`Detection stopped unexpectedly (exit code ${engine.exit_code}).${tail ? `\n\n${tail}` : ""}`, "Detection stopped");
  }
  if (!engine.running) S.stopping = false;
  S.wasRunning = engine.running;
}

/* ---------- people list ---------- */
function summary(p) {
  const parts = [`${p.photos} ${p.photos === 1 ? "photo" : "photos"}`];
  if (p.weak) parts.push(`${p.weak} weak`);
  if (p.videos) parts.push(`${p.videos} ${p.videos === 1 ? "video" : "videos"}`);
  if (!p.enabled) parts.push("not looked for");
  return parts.join(", ");
}
function switchButton(name, on, cls = "switch") {
  return h("button", { class: cls, role: "switch", "aria-checked": String(on), "aria-label": `Look for ${name}`,
                       onclick: () => togglePerson(name, !on) }, h("span"));
}
function renderPeople(people) {
  $("#search-wrap").hidden = people.length <= 5;
  const q = people.length > 5 ? S.query.trim().toLowerCase() : "";
  const shown = people.filter((p) => !q || p.name.toLowerCase().includes(q));
  memo("people", [shown, q, people.length], () => {
    const list = $("#people-list");
    if (!people.length) { list.replaceChildren(h("li", { class: "empty" }, "No one yet. Add a person to start.")); return; }
    if (!shown.length) { list.replaceChildren(h("li", { class: "empty" }, "No one by that name.")); return; }
    list.replaceChildren(...shown.map((p) => h("li", {},
      h("button", { class: "row", onclick: () => openPerson(p.name) },
        h("span", { class: "avatar" }, p.name.slice(0, 1).toUpperCase()),
        h("span", { class: "name" }, h("b", {}, p.name), h("span", {}, summary(p))),
        icon(["M9 6l6 6-6 6"])),
      switchButton(p.name, p.enabled))));
  });
}

/* ---------- one person ---------- */
function showView(view) {
  S.view = view;
  $("#people-home").hidden = view !== "home";
  $("#person-view").hidden = view !== "person";
  $("#add-view").hidden = view !== "add";
  if (view === "add") { $("#add-name").value = ""; $("#add-name").focus(); }
}
function openPerson(name) {
  if (S.person !== name) { S.person = name; S.files = null; $("#photos-details").open = false; $("#videos-details").open = false; delete SIG.files; }
  showView("person");
  history.replaceState(null, "", `#person:${enc(name)}`);
  if (S.state) render();
}
function busyJob(job) { return job && ["queued", "running"].includes(job.state); }
function renderPerson(people, job) {
  if (S.view !== "person") return;
  const p = people.find((x) => x.name === S.person);
  if (!p) return;
  $("#pv-initial").textContent = p.name.slice(0, 1).toUpperCase();
  $("#pv-name").textContent = p.name;
  $("#pv-summary").textContent = summary(p);
  const sw = $("#pv-switch");
  sw.setAttribute("aria-checked", String(p.enabled));
  sw.setAttribute("aria-label", `Look for ${p.name}`);
  $("#pv-photo-count").textContent = p.weak ? `${p.photos}, ${p.weak} weak` : String(p.photos);
  $("#pv-video-count").textContent = String(p.videos);
  $("#btn-remove-person").textContent = `Remove ${p.name}`;
  const busy = busyJob(job) || S.uploading;
  [$("#btn-add-photos"), $("#btn-add-video"), $("#btn-recheck"), $("#btn-remove-person")].forEach((b) => (b.disabled = busy));
  $("#dropzone").setAttribute("aria-disabled", String(busy));
}
async function loadFiles() {
  const name = S.person;
  if (!name) return;
  S.files = { loading: true };
  try {
    const data = await api(`/api/people/${enc(name)}/files`);
    if (name !== S.person) return;
    S.files = data;
    renderFiles(name, data);
  } catch (_) { S.files = null; }
}
function renderFiles(name, data) {
  memo("files", [name, data], () => {
    $("#thumbs").replaceChildren(...(data.photos.length ? data.photos.map((p) => h("div", { class: `thumb${p.status === "weak" ? " weak" : ""}` },
        h("img", { loading: "lazy", alt: p.file, title: p.file + (p.note ? `\n${p.note}` : ""), src: `/api/people/${enc(name)}/photo/${enc(p.file)}?thumb=1` }),
        p.status === "weak" ? h("span", { class: "tag weak" }, "Weak") : p.status === "ok" ? null : h("span", { class: "tag" }, "Not checked"),
        h("button", { class: "x", "aria-label": `Delete ${p.file}`, title: "Delete this photo", onclick: () => deletePhoto(name, p.file) }, "×")))
      : [h("p", { class: "empty" }, "No photos yet.")]));
    $("#vids").replaceChildren(...(data.videos.length ? data.videos.map((v) => h("li", {},
        h("span", {}, v.file), h("span", { class: "muted mono" }, `${(v.size / 1048576).toFixed(1)} MB`),
        h("button", { class: "key small", onclick: () => processStored([v.file], false) }, "Take photos again")))
      : [h("li", { class: "empty" }, "No stored videos.")]));
  });
}
async function deletePhoto(name, file) {
  const { button } = await dialog({ title: "Delete photo", message: `Delete this photo of ${name}?\n${file}`, buttons: ["Delete", "Cancel"] });
  if (button !== "Delete") return;
  try { await api(`/api/people/${enc(name)}/photo/${enc(file)}`, { method: "DELETE" }); S.files = null; }
  catch (error) { alertBox(error.message); }
  refresh();
}
async function togglePerson(name, enabled) {
  try { await api(`/api/people/${enc(name)}/enabled`, { method: "POST", json: { enabled } }); }
  catch (error) { alertBox(error.message); }
  refresh();
}
async function createPerson(event) {
  event.preventDefault();
  const name = $("#add-name").value.trim();
  if (!name) { $("#add-name").focus(); return; }
  try { await api("/api/people", { method: "POST", json: { name } }); }
  catch (error) { alertBox(error.message); return; }
  await refresh();
  openPerson(name);
}
async function removePerson() {
  const name = S.person;
  const { button } = await dialog({ title: `Remove ${name}`, message: `This deletes ${name}'s photos, videos and event history. It cannot be undone.`, buttons: ["Remove", "Cancel"] });
  if (button !== "Remove") return;
  try { await api(`/api/people/${enc(name)}`, { method: "DELETE" }); S.person = null; S.files = null; showView("home"); history.replaceState(null, "", "#"); }
  catch (error) { alertBox(error.message); }
  refresh();
}

/* ---------- uploads and jobs ---------- */
function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length || !S.person) return;
  if (busyJob(S.state && S.state.job) || S.uploading) { alertBox("Wait for the current job to finish first."); return; }
  const name = S.person;
  const form = new FormData();
  files.forEach((f) => form.append("files", f, f.name));
  form.append("delete_video", $("#chk-del-video").checked ? "1" : "0");
  S.uploading = true;
  showUpload(0, files.length);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/people/${enc(name)}/upload`);
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) showUpload(Math.round((e.loaded / e.total) * 100), files.length); };
  xhr.onload = () => {
    S.uploading = false;
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch (_) { /* not JSON */ }
    if (xhr.status !== 200) alertBox((data.error || `Upload failed (${xhr.status}).`) + skippedText(data));
    else if (data.skipped && data.skipped.length) alertBox("Some files were not used:" + skippedText(data));
    S.files = null; refresh();
  };
  xhr.onerror = () => { S.uploading = false; alertBox("The upload failed. Is the dashboard still running?"); refresh(); };
  xhr.send(form);
}
function showUpload(pct, count) {
  $("#job-strip").hidden = false;
  $("#job-strip-text").textContent = `Uploading ${count} ${count === 1 ? "file" : "files"}: ${pct}%`;
  $("#job-strip-bar").style.width = `${pct}%`;
}
const skippedText = (data) => (data.skipped || []).map((s) => `\n- ${s.file}: ${s.note}`).join("");

async function processStored(videos, check) {
  try { await api(`/api/people/${enc(S.person)}/process`, { method: "POST", json: { videos, check, delete_video: $("#chk-del-video").checked } }); }
  catch (error) { alertBox(error.message); }
  refresh();
}
function renderJob(job) {
  const busy = busyJob(job);
  if (!S.uploading) $("#job-strip").hidden = !busy;
  if (busy && !S.uploading) {
    $("#job-strip-text").textContent = `${job.label}: ${job.percent}%`;
    $("#job-strip-bar").style.width = `${job.percent}%`;
  }
  $("#btn-job-cancel").hidden = !busy;
  $("#job-bar").parentElement.hidden = $("#job-log").hidden = !job;
  if (!job) return;
  $("#job-title").textContent = `${job.label}: ${job.state}${job.state === "running" ? ` (step ${job.step} of ${job.steps}: ${job.step_label})` : ""}`;
  $("#job-bar").style.width = `${job.percent}%`;
  const text = job.lines.join("\n") + (job.error ? `\n${job.error}` : "");
  const log = $("#job-log");
  if (log.textContent !== text) { log.textContent = text; log.scrollTop = log.scrollHeight; }
}
function watchJob(job) {
  const finished = job && ["done", "failed", "cancelled"].includes(job.state);
  if (!S.seenFirstState) {  // a job that finished before this page opened (a reload, a reopened window) is history, not news
    S.seenFirstState = true;
    if (job) { S.lastJobId = job.id; S.lastJobState = job.state; }
    return;
  }
  if (!job) return;
  const changed = job.id !== S.lastJobId || S.lastJobState !== job.state;
  S.lastJobId = job.id; S.lastJobState = job.state;
  if (changed && finished) jobFinished(job);
}
function jobFinished(job) {
  S.files = null;
  if (job.state === "failed") { alertBox(job.error || "The job failed.", "Job failed"); return; }
  if (job.state === "cancelled") return;
  const lines = job.results.map((r) => {
    if (r.saved === 0) return `${r.person || ""}: no new photos. ${r.already_have ? `All ${r.usable + r.already_have} usable frames were already stored.` : "No usable frames: try a longer or better-lit video."}`;
    const check = r.check || r;
    const saved = r.saved !== undefined ? `Saved ${r.saved} ${r.saved === 1 ? "photo" : "photos"} from the video. ` : "";
    return `${r.person || ""}: ${saved}${check.accepted ?? "?"} of ${check.total ?? "?"} photos accepted${check.weak && check.weak.length ? `, ${check.weak.length} weak (open Photos to see them)` : ""}${check.healthy ? ". Looks healthy." : "."}`;
  });
  if (lines.length) alertBox(lines.join("\n"), "Done");
}

/* ---------- camera and live preview ---------- */
async function loadCameras(probe = false) {
  try { S.cams = (await api(`/api/cameras${probe ? "?probe=1" : ""}`)).cameras; delete SIG.camera; }
  catch (error) { alertBox(error.message); }
}
async function scanCameras() {
  S.scanning = true; stopPreview(); render();
  await loadCameras(true);
  S.scanning = false; refresh();
}
function renderCamera(engine, setting) {
  const lock = engine.running || S.scanning;
  const select = $("#cam-select"), res = $("#res-select");
  if (document.activeElement !== select && document.activeElement !== res) memo("camera", [S.cams, setting], () => {
    const current = S.cams.findIndex((c) => camMatches(c, setting));
    select.replaceChildren(
      ...(current < 0 ? [h("option", { value: "-1" }, "Camera from config.toml")] : []),
      ...S.cams.map((c, i) => h("option", { value: String(i) }, `${camName(c)}${c.infrared ? " (infrared, not recommended)" : ""}`)));
    select.value = String(current);
    const cam = S.cams[current];
    const modes = cam && cam.modes.length ? cam.modes : [{ width: 1280, height: 720 }, { width: 1920, height: 1080 }];
    const wanted = `${setting.width || modes[modes.length - 1].width}x${setting.height || modes[modes.length - 1].height}`;
    const list = modes.map((m) => `${m.width}x${m.height}`);
    if (!list.includes(wanted)) list.push(wanted);
    res.replaceChildren(...list.map((v) => h("option", { value: v }, v.replace("x", "×"))));
    res.value = wanted;
  });
  [select, res, $("#btn-scan")].forEach((n) => (n.disabled = lock));
  if (engine.running && S.preview) stopPreview();
  $("#btn-preview").hidden = engine.running;
  const note = $("#cam-note");
  if (engine.running) { note.hidden = false; note.textContent = "Preview is off while detection is using the camera."; }
  else if (S.scanning) { note.hidden = false; note.textContent = "Looking for cameras and the resolutions they support…"; }
  else if (note.dataset.kind !== "error") note.hidden = true;
}
async function applyCamera() {
  const cam = S.cams[Number($("#cam-select").value)];
  if (!cam) return;
  const [width, height] = $("#res-select").value.split("x").map(Number);
  try { await api("/api/camera", { method: "POST", json: { select: cam.select, width, height } }); }
  catch (error) { alertBox(error.message); }
  await refresh();
  if (S.preview) startPreview();  // show the newly chosen camera
}
function startPreview() {
  const note = $("#cam-note");
  note.hidden = true; delete note.dataset.kind;
  S.preview = true;
  const img = $("#preview-img");
  img.onerror = () => {
    if (!S.preview) return;
    stopPreview();
    note.hidden = false; note.dataset.kind = "error"; note.textContent = "No picture from this camera. Is it plugged in, or used by another program?";
  };
  img.src = `/api/camera/live?n=${Date.now()}`;  // a new address each time, so the browser opens a fresh stream
  const cam = S.cams[Number($("#cam-select").value)];
  $("#preview-tag").textContent = `LIVE${cam ? `  ${camName(cam)}` : ""}`;
  $("#preview-box").hidden = false;
  $("#preview-label").textContent = "Stop preview";
}
function stopPreview() {
  S.preview = false;
  const img = $("#preview-img");
  img.onerror = null;
  img.removeAttribute("src");  // closes the stream, so the server lets go of the camera
  $("#preview-box").hidden = true;
  $("#preview-label").textContent = "Live preview";
}

/* ---------- activity ---------- */
function renderActivity(engine, here) {
  const rows = here.here || [];
  memo("here", [engine.running, rows], () => {
    const list = $("#here-list");
    if (!engine.running) list.replaceChildren(h("li", { class: "empty" }, "Detection is not running."));
    else if (!rows.length) list.replaceChildren(h("li", { class: "empty" }, "Nobody is here right now."));
    else list.replaceChildren(...rows.map((r) => h("li", {}, h("span", { class: "dot" }), r.name, h("span", { class: "muted mono" }, `since ${(r.since || "").slice(11, 16)}`))));
  });
  const text = engine.log.join("\n") || "Nothing yet. Messages from detection appear here while it runs.";
  const elog = $("#engine-log");
  if (elog.textContent !== text) { elog.textContent = text; elog.scrollTop = elog.scrollHeight; }
}
/* Sessions: one per launch (events/sessions/<id>.json). Each is a fold-out with its summary and its own events. */
const hhmm = (iso) => (iso || "").slice(11, 16);
function duration(seconds) {
  if (seconds == null) return "";
  const m = Math.round(seconds / 60);
  return m < 1 ? `${Math.round(seconds)} s` : m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}
const sum = (values) => values.reduce((a, b) => a + b, 0);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
function sessionFacts(s) {
  const r = s.summary || {};
  const lines = [];
  const visits = Object.entries(r.visits || {}).map(([name, v]) => `${name}: ${plural(v.visits, "visit")}, ${duration(v.seconds)}`);
  if (visits.length) lines.push(visits.join(" · "));
  const unknown = Object.entries(r.unknown || {}).map(([why, n]) => `${why} ${n}`);
  lines.push(unknown.length ? `Unknown: ${unknown.join(", ")}` : "No unknown people.");
  if (r.named_pct != null) {
    const by = Object.entries(r.named_by || {}).map(([how, pct]) => `${how} ${pct}%`).join(", ");
    lines.push(`Named ${r.named_pct}% of the time${by ? ` (${by})` : ""} · median face ${r.median_face_px ?? "?"} px · ${r.fps} fps`);
  }
  const cam = s.camera || {};
  if (s.liveness_min_face_px) lines.push(`Tuned for this camera${s.camera_profile ? ` (learned from ${s.camera_profile.sessions} earlier sessions)` : ""}: faces from ${s.liveness_min_face_px} px, outfit from ${s.outfit_similarity}`);
  const size = cam.actual ? `${cam.actual[0]}×${cam.actual[1]}` : `${cam.width}×${cam.height}`;
  lines.push(`Ended: ${s.exit}${cam.width ? ` · camera ${cam.device || `#${cam.index}`} ${size}` : ""}${s.replay ? ` · replay of ${s.replay}` : ""}`);
  return lines;
}
function sessionRow(s, i, running) {
  const r = s.summary || {};
  const when = `${(s.started || "").slice(0, 10)}  ${hhmm(s.started)}–${s.ended ? hhmm(s.ended) : "now"}`;
  const tag = !s.ended ? (i === 0 && running ? "running" : "no end recorded") : [plural(sum(Object.values(r.visits || {}).map((v) => v.visits)), "visit"),
    `${sum(Object.values(r.unknown || {}))} unknown`, duration(s.duration_s)].join(" · ") + (s.keep ? " · kept" : "");
  return h("details", { "data-session": s.id, open: S.openSessions.has(s.id), ontoggle: (e) => toggleSession(s.id, e.target.open) },
    h("summary", {}, h("span", {}, s.name), h("span", { class: "muted mono" }, `${when}  ${tag}`)),
    h("div", { class: "session-body" },
      ...(s.ended ? sessionFacts(s).map((line) => h("p", { class: "muted" }, line)) : []),
      h("div", { class: "lcd log tall-log" }, h("table", { class: "events" }, h("tbody", { "data-events": s.id }))),
      h("div", { class: "session-keys" },
        h("button", { class: "key small", onclick: () => renameSession(s) }, "Rename"),
        h("button", { class: "key small", "aria-pressed": String(Boolean(s.keep)), onclick: () => keepSession(s, !s.keep) },
          s.keep ? "Kept" : "Keep"))));
}
async function loadSessions() {
  S.eventsAt = Date.now();
  try {
    const { sessions, retention_days: days } = await api("/api/sessions");
    $("#sessions-note").textContent = days > 0 ? `newest first · deleted after ${days} days unless kept` : "newest first";
    const running = Boolean(S.state && S.state.engine.running);
    memo("sessions", [sessions, running], () => {
      $("#sessions").replaceChildren(...sessions.map((s, i) => sessionRow(s, i, running)), h("details", { "data-session": "legacy", open: S.openSessions.has("legacy"),
        ontoggle: (e) => toggleSession("legacy", e.target.open) }, h("summary", {}, h("span", {}, "Before sessions")),
        h("div", { class: "session-body" }, h("div", { class: "lcd log tall-log" }, h("table", { class: "events" }, h("tbody", { "data-events": "legacy" }))))));
      for (const key of Object.keys(SIG)) if (key.startsWith("events:")) delete SIG[key];  // the tables were rebuilt empty
    });
    for (const id of S.openSessions) loadSessionEvents(id);
  } catch (_) { /* shown next poll */ }
}
function toggleSession(id, open) {
  if (open) { S.openSessions.add(id); loadSessionEvents(id); } else S.openSessions.delete(id);
}
function eventText(e) {
  const who = e.person || "";
  switch (e.event) {
    case "arrival": return `${who} by ${e.matched_by}${e.strength_pct != null ? ` ${e.strength_pct}%` : ""}${e.time_to_id_s != null ? `, named after ${e.time_to_id_s} s` : ""}${e.face_px ? `, face ${e.face_px} px` : ""}`;
    case "departure": return `${who}${e.visit_s != null ? ` after ${duration(e.visit_s)}` : ""}`;
    case "unknown": return e.reason || "";
    case "recognised_late": return `${who} by ${e.matched_by} after ${e.after_s} s`;
    case "camera": return e.message || "";
    case "session_start": return e.name || "";
    case "session_end": return `${e.exit || ""}, ${duration(e.duration_s)}`;
    default: return who;
  }
}
const EVENT_LABEL = { arrival: "arrived", departure: "left", unknown: "unknown", recognised_late: "named late", camera: "camera",
                      person_on: "looking for", person_off: "stopped looking for", session_start: "started", session_end: "ended" };
async function loadSessionEvents(id) {
  try {
    const { events: rows } = await api(`/api/events?n=500&session=${id === "legacy" ? "none" : enc(id)}`);
    const body = $(`[data-events="${CSS.escape(id)}"]`);
    if (!body) return;
    memo(`events:${id}`, rows, () => body.replaceChildren(...(rows.length ? rows.slice().reverse().map((e) => h("tr", {},
      h("td", {}, id === "legacy" ? `${(e.ts || "").slice(0, 10)} ${(e.ts || "").slice(11, 19)}` : (e.ts || "").slice(11, 19)),
      h("td", {}, EVENT_LABEL[e.event] || e.event || "arrival"), h("td", {}, eventText(e)),
      h("td", {}, e.snapshot ? h("a", { href: `/api/snapshots/${enc(e.snapshot)}`, target: "_blank", rel: "noopener" },
        h("img", { src: `/api/snapshots/${enc(e.snapshot)}`, alt: `snapshot, track ${e.track}`, loading: "lazy" })) : null)))
      : [h("tr", {}, h("td", {}, "Nothing recorded."))])));
  } catch (_) { /* shown next poll */ }
}
async function keepSession(s, keep) {
  try { await api(`/api/sessions/${enc(s.id)}`, { method: "POST", json: { keep } }); } catch (error) { alertBox(error.message); }
  loadSessions();
}
async function renameSession(s) {
  const { button, value } = await dialog({ title: "Rename session", message: "Session name", input: s.name, buttons: ["Save", "Cancel"] });
  if (button !== "Save" || !value) return;
  try { await api(`/api/sessions/${enc(s.id)}`, { method: "POST", json: { name: value } }); } catch (error) { alertBox(error.message); }
  loadSessions();
}
function showTab(tab) {
  S.tab = tab;
  $$("[data-tab]").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  $("#view-control").hidden = tab !== "control";
  $("#view-activity").hidden = tab !== "activity";
  if (tab === "activity") loadSessions();
}

/* ---------- launch, stop, quit ---------- */
async function launch() {
  stopPreview();
  S.starting = true; if (S.state) render();
  try { await api("/api/engine/start", { method: "POST", json: { session: $("#session-name").value.trim() } }); $("#session-name").value = ""; }
  catch (error) { alertBox(error.message, "Detection did not start"); }
  S.starting = false; refresh();
}
async function stop() {
  S.stopping = true; $("#btn-stop").disabled = true;
  try { await api("/api/engine/stop", { method: "POST" }); } catch (error) { alertBox(error.message); }
  refresh();
}
async function quit() {
  const job = S.state && S.state.job;
  if (busyJob(job)) {
    const { button } = await dialog({ title: "Quit", message: "A job is still running. Quit anyway?", buttons: ["Quit", "Cancel"] });
    if (button !== "Quit") return;
  }
  S.offline = -1000;  // we are about to disappear: no "dashboard stopped" notice
  stopPreview();
  try { await api("/api/quit", { method: "POST" }); } catch (_) { /* already closing */ }
  document.body.replaceChildren(h("div", { class: "overlay" }, h("div", { class: "dialog" }, h("h3", {}, "Person ID has quit"), h("p", {}, "You can close this window."))));
  window.close();
}

/* ---------- wiring ---------- */
function wire() {
  $("#btn-launch").onclick = launch; $("#btn-stop").onclick = stop; $("#btn-quit").onclick = quit;
  $$("[data-theme-pick]").forEach((b) => (b.onclick = () => setTheme(b.dataset.themePick)));
  $$("[data-tab]").forEach((b) => (b.onclick = () => showTab(b.dataset.tab)));
  $$("[data-go='home']").forEach((b) => (b.onclick = () => { showView("home"); history.replaceState(null, "", "#"); }));
  $("#btn-add-person").onclick = () => showView("add");
  $("#add-form").onsubmit = createPerson;
  $("#people-search").oninput = (e) => { S.query = e.target.value; if (S.state) render(); };
  $("#pv-switch").onclick = () => { const p = S.state && S.state.people.find((x) => x.name === S.person); if (p) togglePerson(p.name, !p.enabled); };
  $("#btn-add-photos").onclick = () => $("#in-photos").click();
  $("#btn-add-video").onclick = () => $("#in-video").click();
  ["#in-photos", "#in-video"].forEach((id) => ($(id).onchange = (e) => { uploadFiles(e.target.files); e.target.value = ""; }));
  $("#btn-recheck").onclick = () => processStored([], true);
  $("#btn-remove-person").onclick = removePerson;
  $("#btn-job-more").onclick = () => showTab("activity");
  $("#btn-job-cancel").onclick = async () => { try { await api("/api/job/cancel", { method: "POST" }); } catch (error) { alertBox(error.message); } refresh(); };
  $("#btn-scan").onclick = scanCameras;
  $("#btn-preview").onclick = () => (S.preview ? stopPreview() : startPreview());
  $("#cam-select").onchange = applyCamera;
  $("#res-select").onchange = applyCamera;
  const zone = $("#dropzone");
  ["dragenter", "dragover"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove("over"); }));
  zone.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));
  zone.addEventListener("click", () => $("#in-photos").click());
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#in-photos").click(); } });
  ["dragover", "drop"].forEach((t) => window.addEventListener(t, (e) => e.preventDefault()));  // a stray drop must not navigate away
}

setTheme(initialTheme());
wire();
{ const hash = location.hash.slice(1);  // deep links: #activity or #person:<name>
  if (hash === "activity") showTab("activity");
  else if (hash.startsWith("person:")) { S.person = decodeURIComponent(hash.slice(7)); showView("person"); } }
window.addEventListener("pagehide", () => navigator.sendBeacon("/api/closed"));  // lets the server quit when the window is closed
loadCameras().then(refresh);
setInterval(refresh, 1000);
