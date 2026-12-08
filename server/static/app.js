const $ = (id) => document.getElementById(id);
const form = $("form"), fileInput = $("file"), drop = $("drop");
let pollTimer = null;

function showFile(file) {
  if (!file) return;
  $("thumb").src = URL.createObjectURL(file);
  $("thumb").hidden = false;
  $("drop-text").textContent = file.name;
}
fileInput.addEventListener("change", () => showFile(fileInput.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault(); drop.classList.remove("over");
  if (e.dataTransfer.files.length) { fileInput.files = e.dataTransfer.files; showFile(fileInput.files[0]); }
});

// Friendly names for known values; anything else shows as the pipeline names it.
const NICE = {
  style: { both: "Fills and lines", lineart: "Line art only", fill: "Fills only" },
  line_method: { canny: "Edges (photos, any image)", dark: "Ink tracing (inked drawings)" },
  line_color: { fixed: "Fixed dark ink", sample: "Sampled from the image" },
  vectorizer: { builtin: "Built-in (k-means)", vtracer: "vtracer" },
  bg: { auto: "Auto", rembg: "rembg (U²-Net)", threshold: "Border colour threshold", alpha: "Use image alpha", none: "None" },
  engine: { eevee: "EEVEE", workbench: "Workbench (fast)", cycles: "Cycles" },
};

// Every pipeline option with a fixed set of choices comes from /api/options, which reads
// main.py's CLI (and its model registry, when there is one). Options the page doesn't place
// itself (new models) go under "Models"; extra on/off switches go under "Fine tuning".
const pipeline = () => form.querySelector('input[name="pipeline"]:checked').value;

// Show the fieldsets of the chosen pipeline; hidden ones are disabled so they aren't submitted.
function showPipeline(p) {
  for (const fs of form.querySelectorAll("fieldset[data-pipeline]")) {
    const on = fs.dataset.pipeline === p;
    fs.hidden = !on;
    fs.disabled = !on;
  }
  form.querySelectorAll(".dyn").forEach((el) => el.remove());
  $("go").textContent = p === "3d" ? "Generate 3D character" : "Generate";
  loadChoices(p);
}
for (const r of form.querySelectorAll('input[name="pipeline"]')) r.addEventListener("change", () => showPipeline(pipeline()));

async function loadChoices(p = "2d") {
  const res = await fetch(`/api/options?pipeline=${p}`);
  if (!res.ok) return;
  const { choices, flags = [] } = await res.json();
  if (p !== pipeline()) return;  // switched again while loading
  const box3d = $("models3d");
  for (const c of choices) {
    let sel = form.querySelector(`fieldset:not([hidden]) select[name="${c.name}"], fieldset:not([data-pipeline]) select[name="${c.name}"]`);
    if (!sel) {
      const label = document.createElement("label");
      label.className = "dyn";
      label.append(c.label);
      sel = document.createElement("select");
      sel.name = c.name;
      label.append(sel);
      (p === "3d" ? box3d : $("models")).append(label);
    }
    sel.innerHTML = "";
    for (const o of c.choices) {
      let text = o.label !== o.id ? o.label : ((NICE[c.name] || {})[o.id] || o.id);
      if (!o.available) text += " (not installed)";
      const opt = new Option(text, o.id, false, o.id === c.default);
      opt.disabled = !o.available;
      opt.title = o.description || "";
      opt.dataset.description = describe(o);
      sel.append(opt);
    }
    if (c.help) sel.parentElement.title = c.help;
    let note = sel.parentElement.querySelector("small.note");
    if (!note) { note = document.createElement("small"); note.className = "note"; sel.after(note); }
    const update = () => { note.textContent = sel.selectedOptions[0]?.dataset.description || ""; };
    sel.addEventListener("change", update);
    update();
  }
  const box = $("flags");
  box.hidden = flags.length === 0;
  for (const fl of flags) {
    const label = document.createElement("label");
    label.className = "check dyn";
    label.title = fl.help;
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.name = fl.name;
    cb.checked = fl.inverted;  // "--no-x" shows as an "X" box, ticked by default
    label.append(cb, " " + fl.label);
    // An inverted flag's help describes turning the feature off, so keep it as a tooltip only.
    if (fl.help && !fl.inverted) { const n = document.createElement("small"); n.className = "note"; n.textContent = fl.help; label.append(n); }
    box.append(label);
  }
}

function describe(o) {
  const parts = [];
  if (o.description) parts.push(o.description);
  if (o.vram_gb) parts.push(`Needs about ${o.vram_gb} GB of GPU memory.`);
  if (o.download_mb) parts.push(`${o.download_mb >= 1000 ? (o.download_mb / 1000).toFixed(1) + " GB" : o.download_mb + " MB"} download on first use.`);
  if (o.license) parts.push(`Licence: ${o.license}.`);
  if (!o.available) parts.push("Not installed in this server (see README: 3D pipeline).");
  return parts.join(" ");
}

// Rig is required by the animation; skipping Blender disables the Blender-only options.
const f = form.elements;
f.animate.addEventListener("change", () => { if (f.animate.checked) f.rig.checked = true; });
f.rig.addEventListener("change", () => { if (!f.rig.checked) f.animate.checked = false; });
f.json_only.addEventListener("change", () => {
  for (const n of ["rig", "animate", "render", "resolution", "opaque"]) f[n].disabled = f.json_only.checked;
});

// Detail presets (docs/MANUAL.md, section 9). Pixel-based values scale with the working size.
const PRESETS = {
  default: { max_size: 1024, epsilon: 1, smooth: 1, min_area: 30, line_width: 2, colors: 8 },
  high: { max_size: 2048, epsilon: 0.5, smooth: 2, min_area: 60, line_width: 4, colors: 20 },
  light: { max_size: 768, epsilon: 1.5, smooth: 1, min_area: 20, line_width: 1.5, colors: 8 },
};
const presetSel = $("detail-preset");
presetSel.addEventListener("change", () => {
  const p = PRESETS[presetSel.value];
  if (!p) return;
  for (const [k, v] of Object.entries(p)) f[k].value = v;
  $("colors-out").value = f.colors.value;
});
for (const n of ["max_size", "epsilon", "smooth", "min_area"]) {
  f[n].addEventListener("input", () => { presetSel.value = "custom"; });
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!fileInput.files.length) { alertStatus("failed", "Choose an image first."); return; }
  const body = new FormData();
  body.append("image", fileInput.files[0]);
  body.append("pipeline", pipeline());
  for (const el of form.elements) {
    if (!el.name || el.name === "image" || el.name === "pipeline" || el.disabled || el.closest("fieldset:disabled")) continue;
    if (el.type === "checkbox") body.append(el.name, el.checked ? "true" : "false");
    else if (el.type === "file") { if (el.files.length) body.append(el.name, el.files[0]); }
    else body.append(el.name, el.value);
  }
  $("go").disabled = true;
  try {
    const res = await fetch("/api/jobs", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
    location.hash = data.id;
    watch(data.id);
  } catch (err) {
    alertStatus("failed", "Could not start: " + err.message);
    $("go").disabled = false;
  }
});

function alertStatus(cls, text) {
  const s = $("status");
  s.className = "status " + cls;
  s.textContent = text;
}

function watch(id) {
  clearTimeout(pollTimer);
  const tick = async () => {
    const res = await fetch(`/api/jobs/${id}`);
    if (!res.ok) { alertStatus("failed", "Job not found (the server may have restarted)."); $("go").disabled = false; return; }
    const job = await res.json();
    render(job);
    if (job.status === "queued" || job.status === "running") pollTimer = setTimeout(tick, 1000);
    else { $("go").disabled = false; loadHistory(); }
  };
  tick();
}

function render(job) {
  const label = { queued: "Queued", running: "Running", done: "Done", failed: "Failed" }[job.status];
  alertStatus(job.status, `${label}${job.elapsed ? ` (${job.elapsed}s)` : ""}${job.error ? ": " + job.error : ""}`);
  const log = $("log");
  const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
  log.textContent = job.log.join("\n");
  if (atBottom) log.scrollTop = log.scrollHeight;
  if (job.status === "failed") $("log-box").open = true;

  const out = $("outputs");
  out.innerHTML = "";
  for (const o of job.outputs) {
    const card = document.createElement("div");
    card.className = "card";
    const media = document.createElement("div");
    media.className = "media";
    const bust = `?t=${job.elapsed}`;
    if (o.name.endsWith(".png")) {
      const img = document.createElement("img"); img.src = o.url + bust; img.alt = o.label; media.append(img);
    } else if (o.name.endsWith(".mp4")) {
      const v = document.createElement("video"); v.src = o.url + bust; v.controls = v.loop = v.muted = v.autoplay = true; v.playsInline = true; media.append(v);
    } else {
      media.classList.add("file"); media.textContent = o.name.split(".").pop().toUpperCase();
    }
    const foot = document.createElement("footer");
    foot.innerHTML = `<span>${o.label} <small>(${fmtSize(o.size)})</small></span><a href="${o.url}?download=true" download>Download</a>`;
    card.append(media, foot);
    out.append(card);
  }
}

function fmtSize(n) {
  return n > 1e6 ? (n / 1e6).toFixed(1) + " MB" : Math.max(1, Math.round(n / 1e3)) + " KB";
}

async function loadHistory() {
  const res = await fetch("/api/jobs");
  if (!res.ok) return;
  const ul = $("history");
  ul.innerHTML = "";
  for (const j of await res.json()) {
    const li = document.createElement("li");
    const what = j.pipeline === "3d" ? `3D ${(j.options.choices || {}).mesh_model || ""}` : (j.options.choices || {}).style || "";
    li.textContent = `${new Date(j.created * 1000).toLocaleTimeString()} · ${what} · ${j.status}`;
    li.onclick = () => { location.hash = j.id; watch(j.id); };
    ul.append(li);
  }
}

showPipeline(pipeline());
loadHistory();
if (location.hash.length > 1) watch(location.hash.slice(1));
