"use strict";
/* Person ID dashboard. Plain JavaScript, no framework. The page polls /api/state every second; the live video is NOT
   here: Launch starts the detection program, which opens its own native window. Text from the server (names, file
   names, log lines) is always inserted with textContent, never as HTML. */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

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

class ApiError extends Error {}
async function api(path, { method = "GET", json, body, raw = false } = {}) {
  const options = { method, headers: {} };
  if (json !== undefined) { options.body = JSON.stringify(json); options.headers["Content-Type"] = "application/json"; }
  else if (body) options.body = body;
  const response = await fetch(path, options);
  if (raw && response.ok) return response;
  let data = {};
  try { data = await response.json(); } catch (_) { /* not JSON */ }
  if (!response.ok) throw new ApiError(data.error || `The server answered ${response.status}`);
  return data;
}

const S = { state: null, person: null, cams: [], files: null, lastJobId: 0, lastJobState: "", tab: "files", offline: 0,
            uploading: false, scanning: false, testing: false, starting: false, eventsAt: 0 };

/* Rebuild a part of the page only when its data changed. Replacing a list every second would swallow clicks: the
   mouse-down lands on an element that is gone by the time the mouse-up arrives, and the browser drops the click. */
const SIG = {};
function memo(key, value, build) {
  const signature = JSON.stringify(value);
  if (SIG[key] === signature) return;
  build();
  SIG[key] = signature;
}

/* ---------- dialogs (Windows 98 style message boxes) ---------- */
function dialog({ title = "Person ID", message = "", buttons = ["OK"], icon = "warning", input = null }) {
  return new Promise((resolve) => {
    const field = input === null ? null : h("input", { type: "text", value: input, "aria-label": message });
    const close = (button) => { overlay.remove(); document.removeEventListener("keydown", onKey, true); resolve({ button, value: field ? field.value.trim() : "" }); };
    const onKey = (event) => {
      if (event.key === "Escape") { event.preventDefault(); close(buttons[buttons.length - 1]); }
      if (event.key === "Enter" && document.activeElement && document.activeElement.tagName !== "BUTTON") { event.preventDefault(); close(buttons[0]); }
    };
    const overlay = h("div", { class: "overlay" },
      h("div", { class: "window dialog", role: "dialog", "aria-modal": "true", "aria-label": title },
        h("div", { class: "title-bar" }, h("div", { class: "title-bar-text" }, title),
          h("div", { class: "title-bar-controls" }, h("button", { "aria-label": "Close", onclick: () => close(buttons[buttons.length - 1]) }))),
        h("div", { class: "window-body" },
          h("div", { class: "dbody" }, h("img", { class: "dicon", src: `/static/icons/${icon}.svg`, alt: "" }),
            h("div", { style: "flex:1" }, h("p", { class: "dmsg" }, message), field)),
          h("div", { class: "dbtns" }, buttons.map((label, i) => h("button", { class: i === 0 ? "default" : "", onclick: () => close(label) }, label))))));
    $("#modal-root").append(overlay);
    document.addEventListener("keydown", onKey, true);
    (field || $("button.default", overlay)).focus();
  });
}
const alertBox = (message, icon = "warning", title = "Person ID") => dialog({ title, message, icon });

/* ---------- state polling ---------- */
async function refresh() {
  try {
    S.state = await api("/api/state");
    S.offline = 0;
  } catch (error) {
    if (++S.offline === 3) offlineNotice();
    return;
  }
  render();
}
function offlineNotice() {
  dialog({ title: "Person ID", icon: "warning", message: "The dashboard has stopped.\nYou can close this window.", buttons: ["OK"] });
}

/* ---------- rendering ---------- */
function render() {
  const { engine, job, people, here, camera } = S.state;
  if (!people.some((p) => p.name === S.person)) { S.person = people.length ? people[0].name : null; S.files = null; }
  renderToolbar(engine, job);
  renderCameraSection(engine, camera);
  renderPeople(people);
  renderJob(job, engine);
  renderHere(here);
  if (S.state.settings_error) {  // dashboard.json was hand-edited or half-written: say so once, keep working on defaults
    $("#st-camera").textContent = "Settings file problem (see message)";
    if (S.shownSettingsError !== S.state.settings_error) { S.shownSettingsError = S.state.settings_error; alertBox(`dashboard.json cannot be used, so defaults are shown:\n${S.state.settings_error}\n\nFix or delete that file.`); }
  }
  const looking = people.filter((p) => p.enabled && p.photos > 0).length;
  $("#st-people").textContent = `Looking for: ${looking} of ${people.length}`;
  if (S.person && S.files === null) loadFiles();
  if (S.tab === "here" && Date.now() - S.eventsAt > 3000) loadEvents();
  const finished = job && ["done", "failed", "cancelled"].includes(job.state);
  if (!S.seenFirstState) {  // a job that finished before this page opened (a reload, a reopened window) is history, not news
    S.seenFirstState = true;
    if (job) { S.lastJobId = job.id; S.lastJobState = job.state; }
  }
  if (job && job.id !== S.lastJobId) { S.lastJobId = job.id; S.lastJobState = job.state; if (finished) jobFinished(job); }
  else if (job && finished && S.lastJobState !== job.state) { S.lastJobState = job.state; jobFinished(job); }
  else if (job) S.lastJobState = job.state;
}

function renderToolbar(engine, job) {
  const jobBusy = job && ["queued", "running"].includes(job.state);
  $("#btn-launch").disabled = engine.running || S.starting;
  $("#btn-stop").disabled = !engine.running;
  $("#tb-state").textContent = engine.running ? "Detection is running" : "Detection is stopped";
  $("#tb-state").classList.toggle("on", engine.running);
  $("#st-engine").textContent = engine.running ? "Detection: RUNNING" : "Detection: stopped";
  $("#st-job").textContent = jobBusy ? `${job.label}: ${job.percent}%` : "Idle";
  $$('[data-action="launch"]').forEach((b) => (b.disabled = engine.running));
  $$('[data-action="stop"]').forEach((b) => (b.disabled = !engine.running));
}

function camMatches(cam, setting) {
  if (setting.device) return cam.select.device === setting.device || cam.node === setting.device;
  return setting.index !== undefined && cam.number === setting.index;
}
function renderCameraSection(engine, setting) {
  const lock = engine.running || S.scanning || S.testing;
  const select = $("#cam-select");
  if (document.activeElement !== select && document.activeElement !== $("#res-select")) memo("camera", [S.cams, setting], () => {
    const current = S.cams.findIndex((c) => camMatches(c, setting));
    select.replaceChildren(
      ...(current < 0 ? [h("option", { value: "-1" }, "(default from config.toml)")] : []),
      ...S.cams.map((c, i) => h("option", { value: String(i) }, `${c.name}${c.infrared ? " (infrared, not recommended)" : ""}  /dev/video${c.number}`)));
    select.value = String(current);
    const cam = S.cams[current];
    const modes = cam && cam.modes.length ? cam.modes : [{ width: 1280, height: 720 }, { width: 1920, height: 1080 }];
    const res = $("#res-select");
    const wanted = `${setting.width || modes[modes.length - 1].width}x${setting.height || modes[modes.length - 1].height}`;
    const list = modes.map((m) => `${m.width}x${m.height}`);
    if (!list.includes(wanted)) list.push(wanted);
    res.replaceChildren(...list.map((v) => h("option", { value: v }, v)));
    res.value = wanted;
  });
  [$("#cam-select"), $("#res-select"), $("#btn-scan"), $("#btn-test")].forEach((n) => (n.disabled = lock));
  const cam = S.cams.find((c) => camMatches(c, setting));
  $("#st-camera").textContent = `Camera: ${cam ? cam.name : "default"}${setting.width ? ` ${setting.width}x${setting.height}` : ""}`;
  $$('[data-action="scan"],[data-action="test"]').forEach((b) => (b.disabled = lock));
}

function renderPeople(people) {
  const list = $("#people-list");
  memo("people", [people, S.person], () => list.replaceChildren(...(people.length ? people : [null]).map((p) => {
    if (!p) return h("li", { class: "hint" }, "No one yet. Press Add...");
    const id = `p-${p.name}`;
    const box = h("input", { type: "checkbox", id, "aria-label": `Look for ${p.name}`, onchange: (e) => togglePerson(p.name, e.target.checked) });
    box.checked = p.enabled;
    return h("li", { class: p.name === S.person ? "selected" : "" }, box, h("label", { for: id }, "​"),
      h("a", { href: "#", onclick: (e) => { e.preventDefault(); selectPerson(p.name); } }, p.name),
      h("span", { class: "count" }, `(${p.photos})`),
      p.weak ? h("img", { src: "/static/icons/warning.svg", alt: "has weak photos", title: `${p.weak} weak photo(s)` }) : "");
  })));
  $("#btn-remove-person").disabled = !S.person;
  $("#add-target").textContent = S.person || "nobody";
}

function renderJob(job, engine) {
  const bar = $("#job-bar"), log = $("#job-log");
  if (job) {
    $("#job-title").textContent = `${job.label}: ${job.state}${job.state === "running" ? ` (step ${job.step} of ${job.steps}: ${job.step_label})` : ""}`;
    bar.style.width = `${job.percent}%`;
    const text = job.lines.join("\n") + (job.error ? `\n${job.error}` : "");
    if (log.textContent !== text) { log.textContent = text; log.scrollTop = log.scrollHeight; }
  }
  const engineText = engine.log.join("\n");
  const elog = $("#engine-log");
  if (elog.textContent !== engineText) { elog.textContent = engineText; elog.scrollTop = elog.scrollHeight; }
  const busy = job && ["queued", "running"].includes(job.state);
  $("#add-progress").hidden = !(busy || S.uploading);
  if (busy) { $("#add-progress-text").textContent = `${job.label}: ${job.percent}%`; $("#add-progress-bar").style.width = `${job.percent}%`; }
  [$("#btn-recheck"), $("#btn-extract"), $("#btn-browse")].forEach((b) => (b.disabled = !!busy || S.uploading || !S.person));
}

function renderHere(here) {
  const list = $("#here-list");
  const rows = here.here || [];
  memo("here", [S.state.engine.running, rows], () => {
    if (!S.state.engine.running) list.replaceChildren(h("li", { class: "hint" }, "Detection is not running."));
    else if (!rows.length) list.replaceChildren(h("li", { class: "hint" }, "Nobody is here."));
    else list.replaceChildren(...rows.map((r) => h("li", {}, h("img", { src: "/static/icons/person.svg", alt: "" }), ` ${r.name}  since ${(r.since || "").slice(11, 16)}`)));
  });
}

async function loadEvents() {
  S.eventsAt = Date.now();
  try {
    const { events } = await api("/api/events?n=30");
    $("#events").replaceChildren(...events.slice().reverse().map((e) => h("tr", {}, h("td", {}, (e.ts || "").slice(11, 19)), h("td", {}, e.event || "arrival"), h("td", {}, e.person || ""))));
  } catch (_) { /* shown next poll */ }
}

/* ---------- files tab ---------- */
async function loadFiles() {
  const name = S.person;
  if (!name) return;
  S.files = { loading: true };
  try {
    const data = await api(`/api/people/${encodeURIComponent(name)}/files`);
    if (name !== S.person) return;
    S.files = data;
    renderFiles(name, data);
  } catch (error) { S.files = null; }
}
function renderFiles(name, data) {
  const check = data.check || {};
  const summary = check.total === undefined ? "not checked yet" : `${check.accepted}/${check.total} photos accepted${check.weak && check.weak.length ? `, ${check.weak.length} weak` : ""}${check.healthy ? ", looks healthy" : ""}`;
  $("#files-head").replaceChildren(h("img", { class: "ico", src: "/static/icons/person.svg", alt: "" }), h("b", {}, name), h("span", { class: "hint" }, `${data.photos.length} photos, ${data.videos.length} videos, ${summary}`));
  $("#thumbs").replaceChildren(...(data.photos.length ? data.photos.map((p) => h("div", { class: "thumb" },
      h("img", { class: "pic", loading: "lazy", alt: p.file, title: p.file + (p.note ? `\n${p.note}` : ""), src: `/api/people/${encodeURIComponent(name)}/photo/${encodeURIComponent(p.file)}?thumb=1` }),
      h("button", { class: "x", "aria-label": `Delete ${p.file}`, title: "Delete this photo", onclick: () => deletePhoto(name, p.file) }),
      h("div", { class: `badge ${p.status === "weak" ? "weak" : ""}` },
        h("img", { src: `/static/icons/${p.status === "weak" ? "warning" : p.status === "ok" ? "check" : "photo"}.svg`, alt: "" }),
        p.status === "weak" ? "WEAK" : p.status === "ok" ? "OK" : "unchecked")))
    : [h("p", { class: "hint" }, "No photos yet. Use the Add media tab.")]));
  $("#vids").replaceChildren(...(data.videos.length ? data.videos.map((v) => h("tr", {},
      h("td", {}, h("input", { type: "checkbox", id: `v-${v.file}`, "data-video": v.file }), h("label", { for: `v-${v.file}` }, v.file)),
      h("td", { class: "size" }, `${(v.size / 1048576).toFixed(1)} MB`)))
    : [h("tr", {}, h("td", { class: "hint" }, "No stored videos."))]));
}
async function deletePhoto(name, file) {
  const { button } = await dialog({ message: `Delete this photo?\n${file}`, buttons: ["Delete", "Cancel"], icon: "warning" });
  if (button !== "Delete") return;
  try { await api(`/api/people/${encodeURIComponent(name)}/photo/${encodeURIComponent(file)}`, { method: "DELETE" }); S.files = null; }
  catch (error) { alertBox(error.message); }
}

/* ---------- actions ---------- */
function selectPerson(name) { S.person = name; S.files = null; render(); }
async function togglePerson(name, enabled) {
  try { await api(`/api/people/${encodeURIComponent(name)}/enabled`, { method: "POST", json: { enabled } }); }
  catch (error) { alertBox(error.message); }
  refresh();
}
async function addPerson() {
  const { button, value } = await dialog({ message: "Name of the new person:", input: "", buttons: ["OK", "Cancel"], icon: "person" });
  if (button !== "OK" || !value) return;
  try { await api("/api/people", { method: "POST", json: { name: value } }); S.person = value; S.files = null; showTab("add"); }
  catch (error) { alertBox(error.message); }
  refresh();
}
async function removePerson() {
  if (!S.person) return;
  const name = S.person;
  const { button } = await dialog({ message: `Remove ${name}?\nThis deletes their photos, videos and event history. It cannot be undone.`, buttons: ["Remove", "Cancel"], icon: "warning" });
  if (button !== "Remove") return;
  try { await api(`/api/people/${encodeURIComponent(name)}`, { method: "DELETE" }); S.person = null; S.files = null; }
  catch (error) { alertBox(error.message); }
  refresh();
}
async function launch() {
  S.starting = true; render();
  try { await api("/api/engine/start", { method: "POST" }); }
  catch (error) { alertBox(error.message); }
  S.starting = false; refresh();
}
async function stop() {
  $("#btn-stop").disabled = true;
  try { await api("/api/engine/stop", { method: "POST" }); } catch (error) { alertBox(error.message); }
  refresh();
}
async function quit() {
  const job = S.state && S.state.job;
  if (job && ["queued", "running"].includes(job.state)) {
    const { button } = await dialog({ message: "A job is still running. Quit anyway?", buttons: ["Quit", "Cancel"], icon: "warning" });
    if (button !== "Quit") return;
  }
  S.offline = -1000;  // we are about to disappear: no "dashboard stopped" notice
  try { await api("/api/quit", { method: "POST" }); } catch (_) { /* already closing */ }
  document.body.replaceChildren(h("div", { class: "overlay" }, h("div", { class: "window dialog" },
    h("div", { class: "title-bar" }, h("div", { class: "title-bar-text" }, "Person ID")),
    h("div", { class: "window-body" }, h("div", { class: "dbody" }, h("img", { class: "dicon", src: "/static/icons/check.svg", alt: "" }), h("p", { class: "dmsg" }, "Person ID has quit.\nYou can close this window."))))));
  window.close();
}

/* ---------- camera ---------- */
async function loadCameras(probe = false) {
  try { S.cams = (await api(`/api/cameras${probe ? "?probe=1" : ""}`)).cameras; }
  catch (error) { alertBox(error.message); }
}
async function scanCameras() {
  S.scanning = true; $("#cam-note").textContent = "Scanning cameras..."; render();
  await loadCameras(true);
  S.scanning = false; $("#cam-note").textContent = "Scan done."; refresh();
}
async function applyCamera() {
  const cam = S.cams[Number($("#cam-select").value)];
  if (!cam) return;
  const [width, height] = $("#res-select").value.split("x").map(Number);
  try { await api("/api/camera", { method: "POST", json: { select: cam.select, width, height } }); }
  catch (error) { alertBox(error.message); }
  refresh();
}
async function testCamera() {
  S.testing = true; $("#cam-preview").hidden = true; $("#cam-note").hidden = false; $("#cam-note").textContent = "Taking a picture..."; render();
  try {
    const response = await api("/api/camera/test", { method: "POST", raw: true });
    const url = URL.createObjectURL(await response.blob());
    $("#cam-preview").onload = () => URL.revokeObjectURL(url);
    $("#cam-preview").src = url; $("#cam-preview").hidden = false; $("#cam-note").hidden = true;
  } catch (error) { $("#cam-note").textContent = error.message; }
  S.testing = false; refresh();
}

/* ---------- uploads and jobs ---------- */
function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  if (!S.person) { alertBox("Pick or add a person first (People list, left)."); return; }
  const name = S.person;
  const form = new FormData();
  files.forEach((f) => form.append("files", f, f.name));
  form.append("delete_video", $("#chk-del-video").checked ? "1" : "0");
  S.uploading = true; $("#add-progress").hidden = false; render();
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `/api/people/${encodeURIComponent(name)}/upload`);
  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    const pct = Math.round((e.loaded / e.total) * 100);
    $("#add-progress-text").textContent = `Uploading ${files.length} file(s): ${pct}%`; $("#add-progress-bar").style.width = `${pct}%`;
  };
  xhr.onload = () => {
    S.uploading = false;
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch (_) { /* not JSON */ }
    if (xhr.status !== 200) alertBox((data.error || `Upload failed (${xhr.status}).`) + skippedText(data), "warning");
    else if (data.skipped && data.skipped.length) alertBox("Some files were not used:" + skippedText(data), "warning");
    S.files = null; showTab("activity"); refresh();
  };
  xhr.onerror = () => { S.uploading = false; alertBox("The upload failed. Is the dashboard still running?"); refresh(); };
  xhr.send(form);
}
const skippedText = (data) => (data.skipped || []).map((s) => `\n- ${s.file}: ${s.note}`).join("");

async function processStored(videos, check) {
  const json = { videos, check, delete_video: $("#chk-del-stored").checked };
  try { await api(`/api/people/${encodeURIComponent(S.person)}/process`, { method: "POST", json }); showTab("activity"); }
  catch (error) { alertBox(error.message); }
  refresh();
}
function jobFinished(job) {
  S.files = null;
  if (job.state === "failed") { alertBox(job.error || "The job failed.", "warning", "Job failed"); return; }
  if (job.state === "cancelled") return;
  const lines = job.results.map((r) => {
    if (r.saved === 0) return `${r.person || ""}: no new photos. ${r.already_have ? `All ${r.usable + r.already_have} usable frames were already stored.` : "No usable frames: try a longer or better-lit video."}`;
    const check = r.check || r;
    const saved = r.saved !== undefined ? `Saved ${r.saved} photo(s) from the video. ` : "";
    return `${r.person || ""}: ${saved}${check.accepted ?? "?"}/${check.total ?? "?"} photos accepted${check.weak && check.weak.length ? `, ${check.weak.length} weak (see the Files tab)` : ""}${check.healthy ? ". Looks healthy." : "."}`;
  });
  if (lines.length) alertBox(lines.join("\n"), job.results.some((r) => (r.check || r).healthy === false) ? "warning" : "check", "Done");
}

/* ---------- tabs and menus ---------- */
function showTab(tab) {
  S.tab = tab;
  $$("#tabs li").forEach((li) => li.setAttribute("aria-selected", String($("a", li).dataset.tab === tab)));
  $$(".tab").forEach((section) => (section.hidden = section.id !== `tab-${tab}`));
  if (tab === "here") loadEvents();
}
function closeMenus() { $$(".menu.open").forEach((m) => { m.classList.remove("open"); $(".menu-items", m).hidden = true; }); }
const actions = {
  launch, stop, quit, scan: scanCameras, test: testCamera, "add-person": addPerson, "remove-person": removePerson,
  "add-media": () => showTab("add"),
  about: () => alertBox("Person ID\nA local face and body recognition dashboard.\n\nStyle: 98.css (MIT). Pixel font \"MS Sans Serif\" by lou (CC BY-SA 3.0). Icons: original.\nSee static/vendor/NOTICE.txt.", "check", "About Person ID"),
};

function wire() {
  $("#btn-launch").onclick = launch; $("#btn-stop").onclick = stop; $("#btn-quit").onclick = quit; $("#btn-close").onclick = quit;
  $("#btn-scan").onclick = scanCameras; $("#btn-test").onclick = testCamera;
  $("#cam-select").onchange = () => { S.cams[Number($("#cam-select").value)] && applyCamera(); };
  $("#res-select").onchange = applyCamera;
  $("#btn-add-person").onclick = addPerson; $("#btn-remove-person").onclick = removePerson;
  $("#btn-recheck").onclick = () => processStored([], true);
  $("#btn-extract").onclick = () => {
    const videos = $$("#vids input[data-video]:checked").map((c) => c.dataset.video);
    if (!videos.length) { alertBox("Tick at least one stored video first.", "warning"); return; }
    processStored(videos, false);
  };
  $("#btn-browse").onclick = () => $("#file-input").click();
  $("#btn-stored").onclick = () => showTab("files");
  $("#file-input").onchange = (e) => { uploadFiles(e.target.files); e.target.value = ""; };
  $$("#tabs a").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); showTab(a.dataset.tab); }));
  const zone = $("#dropzone");
  ["dragenter", "dragover"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove("over"); }));
  zone.addEventListener("drop", (e) => uploadFiles(e.dataTransfer.files));
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#file-input").click(); } });
  ["dragover", "drop"].forEach((t) => window.addEventListener(t, (e) => e.preventDefault()));  // a stray drop must not navigate away
  $$(".menu").forEach((menu) => {
    $(".menu-btn", menu).onclick = (e) => { e.stopPropagation(); const open = menu.classList.contains("open"); closeMenus(); if (!open) { menu.classList.add("open"); $(".menu-items", menu).hidden = false; } };
    $$("[data-action]", menu).forEach((b) => (b.onclick = () => { closeMenus(); actions[b.dataset.action](); }));
  });
  document.addEventListener("click", closeMenus);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenus(); });
}

wire();
{ const [tab, person] = location.hash.slice(1).split(":");  // deep link: /#add or /#files:ann
  if (["files", "add", "here", "activity"].includes(tab)) showTab(tab);
  if (person) S.person = decodeURIComponent(person); }
window.addEventListener("pagehide", () => navigator.sendBeacon("/api/closed"));  // lets the server quit when the window is closed
loadCameras().then(refresh);
setInterval(refresh, 1000);
