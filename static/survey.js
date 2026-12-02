"use strict";

const element = id => document.getElementById(id);
const state = { workspaces: [], captures: [], survey: null, current: null, spots: [], tools: {}, points: [], pixel: null, results: [], active: null, tab: "measure", batch: null, clip: { card: null, a: null, b: null } };
const labels = {
  minimum_cover:"Required coverage", min_coverage:"Required scale support",
  minimum_support:"Required image support", cobalt_glass_threshold:"Cobalt glass-cue threshold",
  half_width_mm:"Sample half-width (mm)", spacing_mm:"Station spacing (mm)",
  min_change:"Minimum crossing contrast", shift_x:"Horizontal shift (px)", shift_y:"Vertical shift (px)",
  second_shift_x:"Second photo horizontal shift (px)", second_shift_y:"Second photo vertical shift (px)",
  descriptor:"Image cue", radius:"Sampling radius (px)", gain_limit:"Maximum channel gain",
  max_conflict:"Maximum luminance difference", delta_light:"Luminance change limit",
  footprint_px:"Search footprint (px)", minimum_pixels:"Minimum pixels", reference_area_mm2:"Known area (mm²)",
  magenta_floor:"Amber glass colour cue", cyan_floor:"Cyan contrast", threshold_margin:"Cue ambiguity",
  minimum_clearance_mm:"Minimum image margin (mm)", maximum_cobalt_glass_cue:"Maximum cobalt glass cue",
  min_ticks:"Each path minimum current (ticks/刻)",
};
const palettes = {
  relief:"linear-gradient(90deg,#171e35,#363f69,#61528b,#b8809b,#fbddb5)",
  icefire:"linear-gradient(90deg,#0a2953,#61b4de,#f5f6f1,#bb3a45,#5b0a21)",
  gray:"linear-gradient(90deg,#161719,#f8f8f8)",
  moss:"linear-gradient(90deg,#0a181a,#167053,#abc069,#f9efa7)",
};
const tabs = ["measure", "results", "exchange"];

const fetchJSON = async (url, opts = {}) => {
  const response = await fetch(url, opts);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request did not complete.");
  return data;
};
const json = (body, method = "POST") => ({ method, headers: {"Content-Type":"application/json"}, body: JSON.stringify(body) });
const capURL = (id, suffix) => "/api/captures/" + id + "/" + suffix;
const resURL = (id, suffix = "") => "/api/results/" + id + (suffix ? "/" + suffix : "");
const surveyURL = (suffix = "") => "/api/workspaces/" + state.survey.id + (suffix ? "/" + suffix : "");
const operation = () => element("operation").value;
const op = () => state.tools[operation()];
const make = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
};
const itemLabel = (key) => labels[key] || key.replaceAll("_", " ");
const valueLabel = value => value === null || value === undefined ? "—" : typeof value === "boolean" ? (value ? "Yes" : "No") : typeof value === "object" ? JSON.stringify(value) : String(value);
const err = error => notice(error.message, true);

function notice(value, error = false) {
  element("notice").textContent = value;
  element("notice").classList.toggle("error", error);
}
function longDate(value) {
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString([], {hour12:false});
}
function option(value, title) {
  const item = make("option", title);
  item.value = value;
  return item;
}
function settings(values) {
  return new URLSearchParams(values).toString();
}
function setTools(tools) {
  state.tools = tools;
  const groups = new Map();
  const options = [];
  for (const [id, tool] of Object.entries(tools)) {
    if (!groups.has(tool.group)) {
      const group = make("optgroup");
      group.label = tool.group;
      groups.set(tool.group, group);
      options.push(group);
    }
    groups.get(tool.group).append(option(id, tool.title));
  }
  const selector = element("operation");
  selector.replaceChildren(...options);
  if (tools.transect) selector.value = "transect";
}
async function listSurveys() {
  const data = await fetchJSON("/api/workspaces");
  state.workspaces = data.workspaces;
  const picker = element("survey-select");
  picker.replaceChildren(option("", "Choose a survey"), ...data.workspaces.map(item => option(item.id, item.title)));
  if (state.survey) picker.value = state.survey.id;
}
async function loadSurvey(id, selected) {
  const data = await fetchJSON("/api/workspaces/" + id);
  state.survey = data.workspace;
  state.captures = data.captures;
  state.current = null;
  state.active = null;
  state.spots = [];
  state.clip = { card: null, a: null, b: null };
  element("survey-select").value = id;
  element("survey-title").textContent = data.workspace.title;
  element("survey-location").textContent = data.workspace.location || "Local survey";
  element("upload-capture").disabled = false;
  element("saved-detail").hidden = true;
  resetMarks();
  paintCaptures();
  if (state.captures.length) {
    await selectCapture(state.captures.find(item => item.id === selected) || state.captures[0]);
  } else {
    element("figure").hidden = true;
    element("empty-view").hidden = false;
    element("capture-name").textContent = "Panel photo viewer";
    element("capture-info").textContent = "Upload the first panel photo image for this survey.";
    updateFields();
  }
  await listFindings();
  remember();
}
function remember() {
  if (state.survey) localStorage.setItem("cameledger-last", JSON.stringify({survey:state.survey.id,capture:state.current?.id}));
}
function paintCaptures() {
  const current = state.current?.id;
  const list = state.captures.map(item => {
    const button = make("button", undefined, "capture-button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(item.id === current));
    const preview = make("img");
    preview.alt = "";
    preview.loading = "lazy";
    preview.src = capURL(item.id, "view.png") + "?view=original";
    const desc = make("span");
    const name = make("strong", item.measurement.name);
    const timestamp = make("small", item.measurement.captured_at.substring(11,16) + " UTC · " + item.width + "×" + item.height);
    desc.append(name, timestamp);
    button.append(preview, desc);
    button.addEventListener("click", () => selectCapture(item).catch(err));
    return button;
  });
  element("capture-list").replaceChildren(...list);
}
async function selectCapture(item) {
  state.current = item;
  resetMarks();
  paintCaptures();
  element("capture-name").textContent = item.measurement.name;
  const stock = item.measurement.glass_style === "unrecorded" ? "" : " · " + item.measurement.glass_style;
  const light = item.measurement.light_mode === "unrecorded" ? "" : " · " + item.measurement.light_mode + stock;
  element("capture-info").textContent = longDate(item.measurement.captured_at) + light + " · " + item.measurement.mm_per_pixel + " mm/px · " + Math.round(item.valid_fraction * 100) + "% valid" + (item.measurement.synthetic ? " · Synthetic exercise" : "");

  element("empty-view").hidden = true;
  element("figure").hidden = false;
  updateFields();
  showTab("measure");
  await Promise.all([paintView(), listSpots()]);
  remember();
  if (clipIsActive()) {
    state.clip = { card: null, a: null, b: null };
    renderClipControls();
    measure(false).catch(err => notice(err.message, true));
  }
}
async function paintView() {
  const item = state.current;
  if (!item) return;
  const view = element("view-style").value;
  const palette = element("palette").value;
  const response = await fetch(capURL(item.id,"view.png") + "?" + settings({view,palette}));
  if (!response.ok) throw new Error("The selected frame could not be displayed.");
  const blob = await response.blob();
  if (state.current?.id !== item.id || view !== element("view-style").value || palette !== element("palette").value) return;
  const image = element("capture-image");
  const fresh = URL.createObjectURL(blob);
  if (image.dataset.blob) URL.revokeObjectURL(image.dataset.blob);
  image.dataset.blob = fresh;
  image.src = fresh;
  const lower = response.headers.get("X-Display-Lower"), upper = response.headers.get("X-Display-Upper");
  element("scale-left").textContent = lower === null ? (view === "support" ? "Detector support" : "Original image") : lower + " luminance";
  element("scale-right").textContent = upper === null ? "" : upper;
  element("gradient").hidden = lower === null;
  element("gradient").style.background = palettes[palette];
  drawOverlay();
}
function resetMarks() {
  state.points = [];
  state.pixel = null;
  element("clear-marks").disabled = true;
  element("save-spot").disabled = true;
  element("point-reading").textContent = "";
  element("marks-status").textContent = "";
  drawOverlay();
}
function drawOverlay() {
  const canvas = element("overlay");
  const active = state.current;
  if (!active) return;
  canvas.width = active.width;
  canvas.height = active.height;
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  if (!state.points.length) return;
  const coords = state.points;
  context.strokeStyle = "#ecf4c2";
  context.fillStyle = "#e9d48d55";
  context.lineWidth = Math.max(1, canvas.width / 450);
  context.beginPath();
  context.moveTo(coords[0][0], coords[0][1]);
  for (const [x,y] of coords.slice(1)) context.lineTo(x,y);
  if (op()?.drawing === "polygon" && coords.length >= 3) {
    context.closePath();
    context.fill();
  }
  context.stroke();
  for (const [x,y] of coords) {
    context.fillStyle = "#faeec7";
    context.beginPath();
    context.arc(x,y,Math.max(2,canvas.width / 200),0,2*Math.PI);
    context.fill();
  }
}
function pointer(event) {
  const bounds = element("overlay").getBoundingClientRect();
  const item = state.current;
  if (!item || !bounds.width || !bounds.height) return null;
  const x = Math.max(0, Math.min(item.width - 1, Math.floor((event.clientX - bounds.left) * item.width / bounds.width)));
  const y = Math.max(0, Math.min(item.height - 1, Math.floor((event.clientY - bounds.top) * item.height / bounds.height)));
  return [x,y];
}
async function pick(event) {
  const item = state.current;
  const mark = pointer(event);
  if (!mark || !item) return;
  state.pixel = mark;
  if (op().drawing !== "none") {
    if ((op().drawing === "pair" && state.points.length === 2) || op().drawing === "point") state.points = [];
    if (state.points.length < 24) state.points.push(mark);
    element("clear-marks").disabled = !state.points.length;
    element("marks-status").textContent = state.points.length + (state.points.length === 1 ? " mark" : " marks");
    drawOverlay();
  }
  const observed = await fetchJSON(capURL(item.id,"read") + "?" + settings({x:mark[0],y:mark[1]}));
  if (state.current?.id !== item.id || state.pixel !== mark) return;
  element("point-reading").textContent = "Pixel " + mark.join(", ") + " · " + (observed.centre_rgb === null ? "Unmeasured" : "RGB " + observed.centre_rgb.join(" / "));
  element("save-spot").disabled = !observed.valid;
}
async function listSpots() {
  const item = state.current;
  if (!item) {
    element("spots").replaceChildren();
    return;
  }
  const data = await fetchJSON(capURL(item.id,"spots"));
  if (state.current?.id !== item.id) return;
  state.spots = data.spots;
  const sheet = element("spot-contact");
  sheet.hidden = !state.spots.length;
  sheet.href = capURL(item.id,"spot-sheet.png");
  element("spots").replaceChildren(...data.spots.map(spot => {
    const marker = make("div", spot.title, "spot-item");
    marker.append(make("small", spot.x + ", " + spot.y + " · " + "RGB " + valueLabel(spot.observed.median_rgb)));
    return marker;
  }));
}
function configureField(key, initial) {
  const label = make("label", itemLabel(key), "field");
  const options = {descriptor:["cobalt_glass","amber_glass","shade"], model:["translation","rigid","affine"], palette:Object.keys(palettes)};
  const entry = options[key] ? make("select") : make("input");
  if (options[key]) entry.append(...options[key].map(value => option(value,value)));
  if (typeof initial === "number") {
    entry.type = "number";
    entry.step = "any";
  }
  entry.value = initial;
  entry.dataset.parameter = key;
  label.append(entry);
  return label;
}
function updateFields() {
  const tool = op();
  if (!tool) return;
  const instructions = {
    polygon:"Click three or more vertices to draw a measurement area. No marks selects the full frame.",
    line:"Click along the trace to add vertices. No marks uses the suggested line.",
    pair:"Click the two required locations on the image.",
    point:"Choose the measured source pixel.",
    none:"Click a pixel for a RGB reading.",
  };
  element("drawing-instructions").textContent = instructions[tool.drawing];
  element("parameter-fields").replaceChildren(...Object.entries(tool.defaults).map(([field, value]) => configureField(field,value)));
  element("advanced").value = "";
  const examples = {
    overlap: {tiles:[{x:0,y:0},{x:25,y:3}]},
    classify:{training:[{land:"cobalt_glass",points:[[36,58],[52,58],[52,74],[36,74]]},
                        {land:"amber_glass",points:[[253,58],[272,58],[272,74],[253,74]]}]},
    scale:{references:[{points:[[30,278],[62,278]],length_mm:.64}]},
    "came-width":{points:[[24,70],[432,70]]},
    "lead-gaps":{points:[[45,253],[412,253]]},
    "pane-colour":{points:[[36,58],[168,58],[168,122],[36,122]]},
    "solder-light":{x:230,y:150},
  };
  element("advanced").placeholder = JSON.stringify(examples[operation()] || {});
  configureControlPatches(state.current?.measurement.synthetic && examples[operation()]);
  const others = state.captures.filter(item => item.id !== state.current?.id);
  const extra = element("other-captures");
  if (tool.maximum === 2) {
    const choice = make("select");
    choice.id = "secondary";
    choice.append(option("","Choose a capture"), ...others.map(x => option(x.id,x.measurement.name)));
    const label = make("label","Second capture");
    label.append(choice);
    extra.replaceChildren(label);
  } else if (tool.maximum > 2) {
    const listing = make("div", undefined, "check-list");
    for (const item of others) {
      const label = make("label", item.measurement.name, "check");
      const check = make("input");
      check.value = item.id;
      check.type = "checkbox";
      check.className = "timed-choice";
      label.prepend(check);
      listing.append(label);
    }
    extra.replaceChildren(make("p","Additional captures"), listing);
  } else {
    extra.replaceChildren();
  }
  element("preview").disabled = !state.current;
  element("save").disabled = !state.current;
  element("analysis-result").hidden = true;
  renderClipControls();
  renderSolderClipBridge();
}
function configureControlPatches(example) {
  const container = element("control-patches");
  container.replaceChildren();
  container.hidden = !example;
  if (!example) return;
  const demo = make("button", "Load exercise positions");
  demo.type = "button";
  demo.addEventListener("click", () => {
    element("advanced").value = JSON.stringify(example,null,2);
    element("clear-marks").click();
    notice("Exercise positions loaded.");
  });
  container.append(demo);
}

function inputForMeasurement(save) {
  const selected = state.current;
  const tool = op();
  if (!selected) throw new Error("Choose a capture first.");
  const captures = [selected.id];
  if (tool.maximum === 2 && element("secondary")?.value) captures.push(element("secondary").value);
  if (tool.maximum > 2) captures.push(...Array.from(document.querySelectorAll(".timed-choice:checked")).map(item => item.value));
  if (captures.length < tool.minimum) throw new Error("Select at least " + tool.minimum + " captures.");
  const params = {};
  for (const input of document.querySelectorAll("[data-parameter]")) {
    if (!input.value) continue;
    params[input.dataset.parameter] = input.type === "number" ? Number(input.value) : input.value;
  }
  const custom = element("advanced").value.trim();
  if (custom || ["overlap","classify","scale"].includes(operation())) {
    const advanced = JSON.parse(custom || element("advanced").placeholder);
    if (!advanced || typeof advanced !== "object" || Array.isArray(advanced)) throw new Error("Advanced parameters must be a JSON object.");
    Object.assign(params, advanced);
  }
  if (state.points.length) {
    if (tool.drawing === "pair" && state.points.length !== 2) throw new Error("Mark two locations on the image.");
    if (tool.drawing === "line" && state.points.length < 2) throw new Error("Mark at least two profile points.");
    if (tool.drawing === "polygon" && state.points.length < 3) throw new Error("Mark at least three polygon vertices.");
    if (tool.drawing === "pair") params.markers = state.points;
    else if (tool.drawing === "point") [params.x,params.y] = state.points[0];
    else if (tool.drawing !== "none") params.points = state.points;
  }
  return { operation:operation(), captures, params, save };
}
function metrics(target, statistics) {
  const stats = make("div",undefined,"metrics");
  for (const [name,value] of Object.entries(statistics || {})) {
    const metric = make("div", undefined, "metric");
    metric.append(make("strong",valueLabel(value)), make("small",itemLabel(name)));
    stats.append(metric);
  }
  target.replaceChildren(stats);
}
function profileChart(item) {
  const values =  item.cobalt_glass_cue || item.reference_cobalt_glass_cue || item.luminance;
  if (!Array.isArray(values)) return null;
  const finite = values.filter(x => x !== null);
  if (!finite.length) return null;
  const canvas = make("canvas",undefined,"profile-chart");
  canvas.width = 360;
  canvas.height = 120;
  const draw = canvas.getContext("2d");
  const min = Math.min(...finite), max = Math.max(...finite);
  draw.strokeStyle = "#a9e5ae";
  draw.lineWidth = 1.7;
  draw.beginPath();
  let pen = false;
  for (const [index,value] of values.entries()) {
    if (value === null) {pen = false; continue;}
    const x = 8 + index / Math.max(1, values.length - 1) * 344;
    const y = 109 - (value - min) / Math.max(0.01,max - min) * 98;
    if (!pen) draw.moveTo(x,y);
    else draw.lineTo(x,y);
    pen = true;
  }
  draw.stroke();
  return canvas;
}
function reportData(target, report) {
  const result = [];
  if (report.legend) result.push(make("p",report.legend));
  if (report.decision?.reason) result.push(make("p",report.decision.reason));
  if (report.profile) {
    const profile = profileChart(report.profile);
    if (profile) result.push(profile);
  }
  for (const [key, rows] of Object.entries(report)) {
    if (key === "captures" || !Array.isArray(rows) || !rows.length || Array.isArray(rows[0]) || typeof rows[0] !== "object") continue;
    const detail = make("details",undefined,"data-block");
    const summary = make("summary",itemLabel(key) + " · " + rows.length);
    const content = make("div",undefined,"table-scroll");
    const table = make("table");
    const header = make("tr");
    const cols = Object.keys(rows[0]);
    header.append(...cols.map(name => make("th",itemLabel(name))));
    table.append(header);
    for (const row of rows.slice(0, 120)) {
      const tr = make("tr");
      tr.append(...cols.map(name => make("td",valueLabel(row[name]))));
      table.append(tr);
    }
    content.append(table);
    detail.append(summary,content);
    result.push(detail);
  }
  target.replaceChildren(...result);
}

// ---------------------------------------------------------------------------
// Low-voltage clip sheet (低压试夹单)
// ---------------------------------------------------------------------------

const CLIP_OP = "clip-sheet";

function clipIsActive() { return operation() === CLIP_OP; }

function renderSolderClipBridge() {
  const container = element("control-patches");
  if (!container) return;
  if (operation() !== "solder-light") return;
  // configureControlPatches may already have added the exercise-position button
  // for the synthetic CL-22 card; append the reusable clip-sheet entry.
  if (container.querySelector("#solder-to-clip")) return;
  const bridge = make("button", "低压试夹单 · 选 A/B 实际夹法并 Save finding", "clip-bridge");
  bridge.id = "solder-to-clip";
  bridge.type = "button";
  bridge.addEventListener("click", () => {
    element("operation").value = CLIP_OP;
    element("operation").dispatchEvent(new Event("change"));
    notice("已切换到低压试夹单：读取原片阻签灰码后选择 A/B 夹法。");
  });
  container.append(bridge);
  container.hidden = false;
}

function clipCandidateSelect(path, selected) {
  const card = state.clip.card;
  const candidates = card?.candidates || [];
  const select = make("select");
  select.id = "clip-" + path.toLowerCase() + "-select";
  select.dataset.parameter = "clip_" + path.toLowerCase();
  select.setAttribute("aria-label", path + " 路实际夹法");
  if (!candidates.length) {
    select.append(option("", "先点 Preview 读取原片阻签灰码"));
    return select;
  }
  select.append(option("", `选择 ${path} 路阻签…`));
  for (const candidate of candidates) {
    const item = option(String(candidate.value), `${candidate.role} · 阻值 ${candidate.value}（灰 ${candidate.gray}）`);
    if (String(selected ?? "") === String(candidate.value)) item.selected = true;
    select.append(item);
  }
  return select;
}

function renderClipControls() {
  const container = element("clip-controls");
  if (!container) return;
  container.replaceChildren();
  container.hidden = !clipIsActive();
  if (!clipIsActive()) return;

  const hint = make("p", "两条铅框试路 A/B 共节点、同一趟通电；每路只夹一件候选阻签，同件不得两路复用。灰码按页面给定格位实读：原签 y=10 的 x=70/88/106/124，电源 x=142、共用阻 x=160，灰码减 96 为数值。", "clip-hint");
  container.append(hint);

  const rowA = make("label", "A 路 · 接续检查（至少 5 刻）", "clip-field");
  const selectA = clipCandidateSelect("A", state.clip.a);
  rowA.append(selectA);
  const rowB = make("label", "B 路 · 支路检测（至少 5 刻）", "clip-field");
  const selectB = clipCandidateSelect("B", state.clip.b);
  rowB.append(selectB);
  container.append(rowA, rowB);

  const bridge = make("button", "查看普通焊点暗/亮原照（Solder light check）", "clip-bridge");
  bridge.type = "button";
  bridge.addEventListener("click", () => {
    element("operation").value = "solder-light";
    element("operation").dispatchEvent(new Event("change"));
  });
  container.append(bridge);

  selectA.addEventListener("change", () => {
    state.clip.a = selectA.value ? Number(selectA.value) : null;
    if (selectA.value && selectB.value && selectA.value === selectB.value) {
      notice("同一件候选阻签不能同时夹给 A、B 两路。", true);
    }
  });
  selectB.addEventListener("change", () => {
    state.clip.b = selectB.value ? Number(selectB.value) : null;
    if (selectA.value && selectB.value && selectA.value === selectB.value) {
      notice("同一件候选阻签不能同时夹给 A、B 两路。", true);
    }
  });
}

function clipVerdictBanner(verdict, headline) {
  const banner = make("div", headline || "", "clip-banner clip-" + verdict);
  const tag = make("strong", {
    accepted: "核收通过", rejected: "退回", pending: "待核",
  }[verdict] || verdict);
  banner.prepend(tag);
  return banner;
}

function clipTable(rows, columns) {
  const scroll = make("div", undefined, "table-scroll clip-table-scroll");
  const table = make("table");
  const header = make("tr");
  for (const [key, title] of columns) header.append(make("th", title));
  table.append(header);
  for (const row of rows) {
    const tr = make("tr");
    for (const [key] of columns) {
      const value = row[key];
      let text;
      if (typeof value === "boolean") text = value ? "是" : "否";
      else if (value === null || value === undefined) text = "—";
      else if (Array.isArray(value)) text = value.join(" / ");
      else text = String(value);
      const td = make("td", text);
      if (key === "ok" || key === "handable" || key === "meets_requirement" || key === "true_read" || key === "A_pass" || key === "B_pass" || key === "both_pass") {
        td.className = value ? "clip-ok" : "clip-bad";
      }
      tr.append(td);
    }
    table.append(tr);
  }
  scroll.append(table);
  return scroll;
}

function renderClipPlan(report, target) {
  const sheet = report.clip_sheet;
  if (!sheet) return;
  state.clip.card = sheet.card;
  state.clip.a = sheet.assignment?.A?.value ?? null;
  state.clip.b = sheet.assignment?.B?.value ?? null;
  if (clipIsActive()) renderClipControls();

  const wrap = make("div", undefined, "clip-plan");
  const statusClass = report.decision?.status || "";
  wrap.append(clipVerdictBanner(statusClass === "none_ready" ? "rejected" : statusClass === "partial_ready" ? "pending" : "accepted", report.decision?.reason || sheet.headline));

  const card = sheet.card;
  const cardLine = make("p", "原卡真读候选：" + card.candidates.map(c => `${c.role}=${c.value}（灰${c.gray}）`).join("、") +
    `；电源=${sheet.supply.value}（灰${sheet.supply.gray_code}）；共用阻=${sheet.shared_resistor.value}（灰${sheet.shared_resistor.gray_code}）。`, "clip-line");
  wrap.append(cardLine);

  const branchCards = make("div", undefined, "clip-branch-cards");
  for (const branch of sheet.branches || []) {
    const cardNode = make("div", undefined, "clip-branch " + (branch.handable ? "clip-pass" : "clip-fail"));
    cardNode.append(make("strong", `${branch.path} · ${branch.role}`));
    cardNode.append(make("span", `装入阻签 ${branch.label_value ?? "—"} · 预测 ${branch.ticks ?? "—"} / ${branch.required_ticks} 刻`));
    const bar = make("div", undefined, "tick-bar");
    const fill = make("div", undefined, "tick-fill" + (branch.handable ? " fill-ok" : " fill-bad"));
    const ratio = Math.min(1, (branch.ticks || 0) / Math.max(1, branch.required_ticks * 2));
    fill.style.width = Math.round(ratio * 100) + "%";
    bar.append(fill);
    cardNode.append(bar);
    cardNode.append(make("small", branch.reason));
    branchCards.append(cardNode);
  }
  wrap.append(branchCards);

  if (Array.isArray(sheet.recommendation) === false && sheet.recommendation) {
    const rec = sheet.recommendation;
    wrap.append(make("p", `建议夹法：A=${rec.A_label}（${rec.A_slot}，${rec.A_ticks} 刻）/ B=${rec.B_label}（${rec.B_slot}，${rec.B_ticks} 刻）` +
      (rec.both_pass ? "，两路均达标。" : "，未能两路兼保。"), "clip-line"));
  }
  target.append(wrap);
}

function renderClipCheckOutput(check, target) {
  target.replaceChildren();
  if (!check) {
    target.append(make("p", "重开此单后，在上方选择带实表回照照片并点「读取回照并核验」。", "clip-empty"));
    return;
  }
  target.append(clipVerdictBanner(check.verdict, check.headline));

  const summary = make("div", undefined, "clip-check-summary");
  const installed = check.actual_installed || {};
  const adoption = check.adoption || {};
  summary.append(make("p", `回照实夹：A=${installed.A ?? "—"}、B=${installed.B ?? "—"}；原单采用：A=${adoption.A ?? "—"}、B=${adoption.B ?? "—"}；` +
    `采用与回照一致：${check.adoption_match === true ? "是" : check.adoption_match === false ? "否" : "—"}。`, "clip-line"));
  if (check.kcl) {
    summary.append(make("p", `本趟分流 KCL：实测总电流 ${check.kcl.measured_total_ticks} 刻 vs 实测 A+B ${check.kcl.measured_branch_sum_ticks} 刻（差 ${check.kcl.difference_ticks} 刻，容差 ${check.kcl.tolerance_ticks}）→ ${check.kcl.ok ? "成立" : "不成立"}。`,
      "clip-line " + (check.kcl.ok ? "clip-ok-text" : "clip-bad-text")));
  }
  summary.append(make("p", "可交支路：" + (check.handover_paths?.length ? check.handover_paths.join("、") : "无") +
    (check.withheld_paths?.length ? "；未交保留原因：" + check.withheld_paths.join("、") : ""), "clip-line"));
  target.append(summary);

  const cellRows = (check.cells || []).map(cell => ({
    cell: `${cell.role} (${cell.x},${cell.y})`,
    gray: cell.gray_code ?? "—",
    rgb: cell.rgb_center ? cell.rgb_center.join("/") : "—",
    equal: cell.channels_equal ? "相等" : "不等",
    supported: cell.supported ? "有" : "无",
    read: cell.true_read ? "真读" : "非真读",
    decoded: cell.decode || "—",
  }));
  const cellDetail = make("details", undefined, "data-block");
  cellDetail.append(make("summary", "回照六格真读明细 · " + cellRows.length));
  cellDetail.append(clipTable(cellRows, [["cell", "格子"], ["gray", "灰码"], ["rgb", "RGB"], ["equal", "通道"], ["supported", "支持"], ["read", "判定"], ["decoded", "解码"]]));
  target.append(cellDetail);

  if (check.model_checks?.length) {
    const modelDetail = make("details", undefined, "data-block");
    modelDetail.open = true;
    modelDetail.append(make("summary", "与电源 / 共用阻 / 原采用的同组电值核对（一格舍入容差）"));
    modelDetail.append(clipTable(check.model_checks, [
      ["label", "电量"], ["measured_ticks", "实读刻"], ["predicted_ticks", "预测刻"],
      ["difference_ticks", "差"], ["tolerance_ticks", "容差"], ["ok", "一致"],
    ]));
    target.append(modelDetail);
  }

  const branchRows = (check.branches || []).map(row => {
    const pending = row.ticks === null || row.ticks === undefined;
    return {
      path: `${row.path} · ${row.role}`,
      ticks: pending ? "—" : String(row.ticks),
      required: row.required_ticks,
      verdict: row.handable ? "可交" : pending ? "待核" : "未交",
      ok: Boolean(row.handable),
      reason: row.reason,
    };
  });
  const branchDetail = make("details", undefined, "data-block");
  branchDetail.open = true;
  branchDetail.append(make("summary", "按本次真实支路电流判定交付（不用计算值替代）"));
  const tableScroll = make("div", undefined, "table-scroll");
  const table = make("table");
  const header = make("tr");
  for (const title of ["支路", "实测刻数", "要求刻数", "结论", "原因"]) header.append(make("th", title));
  table.append(header);
  for (const row of branchRows) {
    const tr = make("tr");
    const verdictCell = make("td", row.verdict);
    verdictCell.className = row.ok ? "clip-ok" : "clip-bad";
    tr.append(make("td", row.path), make("td", row.ticks), make("td", String(row.required)),
      verdictCell, make("td", row.reason));
    table.append(tr);
  }
  tableScroll.append(table);
  branchDetail.append(tableScroll);
  target.append(branchDetail);

  if (check.reasons?.length) {
    const reasons = make("div", undefined, "clip-reasons");
    reasons.append(make("strong", "保留原因："));
    for (const reason of check.reasons) reasons.append(make("p", "• " + reason));
    target.append(reasons);
  }
}

function renderClipSaved(data) {
  const panel = element("clip-verify");
  if (!panel) return;
  const isClip = data.operation === CLIP_OP;
  panel.hidden = !isClip;
  if (!isClip) return;
  const sheet = data.report?.clip_sheet;
  element("clip-plan-line").textContent = sheet
    ? `原单采用 A=${sheet.assignment?.A?.value ?? "—"}（${sheet.assignment?.A?.slot ?? "—"}）、B=${sheet.assignment?.B?.value ?? "—"}（${sheet.assignment?.B?.slot ?? "—"}）；电源 ${sheet.supply?.value ?? "—"}、共用阻 ${sheet.shared_resistor?.value ?? "—"}。保存于 ${longDate(data.created_at)}。`
    : "";
  const select = element("clip-rephoto");
  const latest = data.clip_check ? clipCheckReport(data.clip_check) : null;
  const current = data.clip_check?.rephoto_capture_id || select.value;
  select.replaceChildren(option("", "选择带实表回照照片…"));
  for (const item of state.captures) {
    const meta = item.measurement || {};
    const opt = option(item.id, `${item.measurement.name} · ${item.width}×${item.height} · ${meta.light_mode || ""}`);
    if (item.id === current) opt.selected = true;
    select.append(opt);
  }
  renderClipCheckOutput(latest, element("clip-output"));
  refreshClipSignoff(data);
}

function clipCheckReport(record) {
  if (!record) return null;
  return record.report || record;
}

function refreshClipSignoff(data) {
  const active = data || state.active;
  const check = clipCheckReport(active?.clip_check);
  const ok = check?.verdict === "accepted";
  element("clip-sign").disabled = !ok;
  element("clip-sign-hint").textContent = ok
    ? "本次回照核验通过，填写师傅初签后可签发核收。"
    : check ? `当前核验结论：${check.verdict === "pending" ? "待核" : "退回"}；须先取得通过的本次真实回照。`
            : "尚未读取本次带实表回照，签发按钮锁定。";
  const verifyButton = element("verify-result");
  if (active?.operation === CLIP_OP) {
    verifyButton.disabled = !ok;
    const eligibility = element("eligible");
    if (eligibility) {
      eligibility.textContent = ok
        ? "低压试夹单已有本次真实回照且核验通过；填写初签后可 Verify finding 核收。"
        : (check ? `低压试夹单回照核验为「${check.verdict === "accepted" ? "通过" : check.verdict === "pending" ? "待核" : "退回"}」，暂不能 Verify finding。`
                 : "低压试夹单签发必须看到本次带实表回照并通过核验。");
    }
  }
}

async function runClipCheck() {
  if (!state.active?.id) throw new Error("先重开已保存的低压试夹单。");
  const rephotoId = element("clip-rephoto").value;
  if (!rephotoId) throw new Error("选择同件阻签的另一张带实表回照。");
  notice("正在读取回照灰码并核验…");
  const record = await fetchJSON(resURL(state.active.id, "clip-check"), json({ rephoto_capture_id: rephotoId }));
  state.active.clip_check = record;
  const check = clipCheckReport(record);
  renderClipCheckOutput(check, element("clip-output"));
  refreshClipSignoff(state.active);
  if (check?.verdict === "accepted") {
    const note = element("review-note");
    if (!note.value.trim()) note.value = check.headline;
  }
  notice(check?.verdict === "accepted" ? "回照核验通过。" : check?.verdict === "pending" ? "回照缺格，待核。" : "回照核验不合，已退回并保留原因。", check?.verdict !== "accepted");
}

async function measure(save) {
  const body = inputForMeasurement(save);
  notice(save ? "Saving finding…" : "Measuring…");
  element("save").disabled = element("preview").disabled = true;
  try {
    const response = await fetchJSON(surveyURL("measure"), json(body));
    const report = response.report;
    element("analysis-result").hidden = false;
    element("analysis-title").textContent = report.title;
    metrics(element("analysis-stats"), report.statistics);
    reportData(element("analysis-details"), report);
    if (operation() === CLIP_OP) renderClipPlan(report, element("analysis-details"));
    notice(save ? "Finding saved." : "Measurement complete.");
    if (save) {
      await listFindings();
      await showFinding(response.id);
      showTab("results");
    }
  } finally {
    element("save").disabled = element("preview").disabled = !state.current;
  }
}
function showTab(key) {
  state.tab = key;
  for (const tab of tabs) {
    element(tab + "-panel").hidden = tab !== key;
    if (tab === key) element(tab + "-tab").setAttribute("aria-current", "page");
    else element(tab + "-tab").removeAttribute("aria-current");
  }
}
async function listFindings() {
  if (!state.survey) return;
  const data = await fetchJSON(surveyURL("results"));
  state.results = data.results;
  element("result-count").textContent = data.results.length || "";
  paintFindings();
}
function paintFindings() {
  const choices = state.results.map(item => {
    const button = make("button",item.title + (item.review ? " · " + item.review.status : ""));
    button.setAttribute("aria-pressed", String(item.id === state.active?.id));
    button.addEventListener("click", () => showFinding(item.id).catch(err));
    return button;
  });
  element("saved-list").replaceChildren(...choices.length ? choices : [make("p","No findings have been saved.")]);
  element("exchange-items").replaceChildren(...state.results.map(item => {
    const label = make("label",item.title,"check");
    const checkbox = make("input");
    checkbox.type = "checkbox";
    checkbox.value = item.id;
    label.prepend(checkbox);
    return label;
  }));
}
async function showFinding(id) {
  const [data, layers] = await Promise.all([fetchJSON(resURL(id)),fetchJSON(resURL(id,"layers"))]);
  state.active = data;
  element("saved-detail").hidden = false;
  element("saved-title").textContent = data.report.title;
  element("saved-info").textContent = longDate(data.created_at) + " · " + data.report.unit + " · " + data.report.captures.map(cap => cap.name).join(", ");
  element("result-layer").replaceChildren(option("none","Measurements only"), ...layers.layers.map(layer => option(layer,itemLabel(layer))));
  if (layers.layers.includes(data.report.default_layer)) element("result-layer").value = data.report.default_layer;
  element("table-choice").replaceChildren(...data.tables.map(table => option(table,itemLabel(table))));
  element("eligible").textContent = data.review.eligibility.reason;
  element("verify-result").disabled = !data.review.eligibility.eligible;
  element("status-history").replaceChildren(...data.review.history.map(row => make("p",row.status + " · " + row.reviewer + " · " + longDate(row.recorded_at) + (row.note ? " · " + row.note : ""))));
  metrics(element("saved-stats"), data.report.statistics);
  reportData(element("saved-data"), data.report);
  updateEvidenceLinks();
  paintFindings();
  renderClipSaved(data);
}
function updateEvidenceLinks() {
  const id = state.active?.id;
  if (!id) return;
  const layer = element("result-layer").value;
  const selected = {layer};
  element("saved-image").src = resURL(id,"view.png") + "?" + settings(selected);
  element("download-plate").href = resURL(id,"plate.png") + "?" + settings(selected);
  element("download-grid").href = resURL(id,"grid.csv");
  element("download-table").href = resURL(id,"table.csv") + "?" + settings({name:element("table-choice").value});
}
async function review(status) {
  const data = state.active;
  if (!data) return;
  const payload = {
    status, revision:data.review.decision?.revision || 0, reviewer:element("reviewer").value,
    note:element("review-note").value,
  };
  await fetchJSON(resURL(data.id,"review"),json(payload));
  await listFindings();
  await showFinding(data.id);
  notice("Inspection decision saved.");
}
async function saveBundle() {
  if (!state.survey) return;
  const ids = Array.from(element("exchange-items").querySelectorAll(":checked")).map(input => input.value);
  if (!ids.length) throw new Error("Mark the findings to include first.");
  const response = await fetch(surveyURL("exchange"), json({results:ids,include_captures:element("with-original").checked}));
  if (!response.ok) throw new Error((await response.json()).error);
  await saveDownload(response,"cameledger-evidence.zip");
}
async function saveDownload(response, name) {
  const anchor = make("a");
  const href = URL.createObjectURL(await response.blob());
  anchor.href = href;
  anchor.download = name;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(href),3000);
}
const on = (id,event,handler) => element(id).addEventListener(event,handler);
const click = (id,action) => on(id,"click",() => Promise.resolve().then(action).catch(err));
const submit = (id,action) => on(id,"submit",ev => {ev.preventDefault(); Promise.resolve().then(action).catch(err);});
on("overlay","pointermove",ev => {
  const point = pointer(ev);
  if (point) element("cursor-position").textContent = "x " + point[0] + " · y " + point[1];
});
on("overlay","click",ev => pick(ev).catch(err));
on("capture-image","load",drawOverlay);
on("operation","change",() => {
  resetMarks();
  if (operation() === CLIP_OP) state.clip = { card: null, a: null, b: null };
  updateFields();
  if (clipIsActive() && state.current) measure(false).catch(err => notice(err.message, true));
});
on("survey-select","change",ev => {if (ev.target.value) loadSurvey(ev.target.value).catch(err);});
on("view-style","change",() => paintView().catch(err));
on("palette","change",() => paintView().catch(err));
on("result-layer","change",updateEvidenceLinks);
on("table-choice","change",updateEvidenceLinks);
click("clear-marks",resetMarks);
click("open-demo",async () => {
  notice("Opening the surface plate…");
  const survey = await fetchJSON("/api/workspaces/demo",json({}));
  await listSurveys();
  await loadSurvey(survey.id);
  notice("Demo strip ready.");
});
click("new-survey",() => element("survey-dialog").showModal());
click("upload-capture",() => element("upload-dialog").showModal());
click("save-spot",() => element("spot-dialog").showModal());
for (const key of tabs) click(key + "-tab",() => showTab(key));
for (const button of document.querySelectorAll("[data-close]")) button.addEventListener("click",() => element(button.dataset.close).close());
click("preview",() => measure(false));
click("save",() => measure(true));
click("retake-result",() => review("retake"));
click("clip-run",() => runClipCheck());
click("clip-sign",async () => {
  if (!state.active) return;
  if (!element("reviewer").value.trim()) {
    notice("请先在「Inspection decision」填写师傅初签，再签发核收。", true);
    element("reviewer").focus();
    return;
  }
  element("verify-result").click();
});
click("reproduce-result",async () => {
  if (!state.active) return;
  const data = await fetchJSON(resURL(state.active.id,"reproduce"),json({}));
  notice(data.match ? "The rerun matches the saved report and all measurement planes." : "One or more saved measurements differ from a rerun.", !data.match);
});
click("export-exchange",saveBundle);
click("export-field-sheet",async () => {
  if (!state.survey) return;
  const ids = Array.from(element("exchange-items").querySelectorAll(":checked")).map(input => input.value);
  if (!ids.length) throw new Error("Mark the findings to include first.");
  const response = await fetch(surveyURL("field-sheet.pdf"),json({results:ids}));
  if (!response.ok) throw new Error((await response.json()).error);
  await saveDownload(response,"cameledger-field-sheet.pdf");
});
submit("batch-form",async () => {
  if (!state.survey) throw new Error("Open the target survey first.");
  const form = element("batch-form");
  const data = await fetchJSON(surveyURL("intake/preview"),{method:"POST",body:new FormData(form)});
  state.batch = {survey:state.survey.id, file:form.elements.bundle.files[0], checksum:data.checksum};
  element("batch-verification").replaceChildren(
    make("p",data.title + " · " + data.count + " capture(s)"),
    ...data.captures.map(item => make("p",item.name + " · " + item.measured_pixels + " measured pixels"))
  );
  element("batch-commit").disabled = false;
});
click("batch-commit",async () => {
  const form = element("batch-form");
  const batch = state.batch;
  if (!state.survey || !batch || batch.survey !== state.survey.id || batch.file !== form.elements.bundle.files[0]) {
    throw new Error("Preview the selected capture archive in this survey first.");
  }
  const body = new FormData(form);
  body.set("checksum",batch.checksum);
  const data = await fetchJSON(surveyURL("intake/commit"),{method:"POST",body});
  await loadSurvey(state.survey.id);
  element("batch-commit").disabled = true;
  notice(data.previously_imported ? "This capture archive was previously imported." : "Capture archive imported.");
});
submit("survey-form",async () => {
  const form = element("survey-form");
  const survey = await fetchJSON("/api/workspaces",json(Object.fromEntries(new FormData(form))));
  element("survey-dialog").close();
  form.reset();
  await listSurveys();
  await loadSurvey(survey.id);
});
submit("upload-form",async () => {
  if (!state.survey) return;
  const form = element("upload-form");
  const item = await fetchJSON(surveyURL("captures"),{method:"POST",body:new FormData(form)});
  element("upload-dialog").close();
  form.reset();
  await listSurveys();
  await loadSurvey(state.survey.id,item.id);
  notice("Capture saved.");
});
submit("spot-form",async () => {
  if (!state.current || !state.pixel) return;
  const form = element("spot-form");
  const body = Object.fromEntries(new FormData(form));
  [body.x,body.y] = state.pixel;
  await fetchJSON(capURL(state.current.id,"spots"),json(body));
  element("spot-dialog").close();
  form.reset();
  await listSpots();
});
submit("review-form",() => review("verified"));
submit("check-exchange",async () => {
  const form = element("check-exchange");
  const response = await fetchJSON("/api/exchange/verify",{method:"POST",body:new FormData(form)});
  element("restore-exchange").hidden = !response.originals.every(item => item.original_included);
  element("exchange-verification").replaceChildren(
    make("p",response.survey + " · " + response.results.length + " findings · all declared checksums verified."),
    ...response.originals.map(item => make("p",item.name + " · " + (item.original_included ? "Original plane checked" : "Reference only")))
  );
});
click("restore-exchange",async () => {
  const form = element("check-exchange");
  const data = await fetchJSON("/api/exchange/restore",{method:"POST",body:new FormData(form)});
  await listSurveys();
  await loadSurvey(data.survey.id);
  notice("Restored " + data.results + " findings for independent review.");
});
async function boot() {
  const toolData = await fetchJSON("/api/tools");
  setTools(toolData.tools);
  updateFields();
  await listSurveys();
  let recent = null;
  try { recent = JSON.parse(localStorage.getItem("cameledger-last")); } catch {}
  if (recent?.survey && state.workspaces.some(item => item.id === recent.survey)) await loadSurvey(recent.survey,recent.capture);
}
boot().catch(err);
