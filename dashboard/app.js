"use strict";
const workspaces = {
  inference: [
    "Inference",
    "Inspect model sessions, independent windows and synchronized ticks. Production model loading, sessions and token streaming are planned for milestone 5.",
  ],
  agents: [
    "Agents",
    "Persistent projects, specialist tasks and scoped tool execution are planned for milestone 6.",
  ],
  training: [
    "Training",
    "Run full-parameter supervised fine-tuning on registered datasets and models.",
  ],
  evaluation: [
    "Evaluation",
    "Replay correctness, behavioral outcomes and checkpoint comparisons are planned for milestone 7.",
  ],
};
let status = null;
const set = (id, text) => {
  document.getElementById(id).textContent = text;
};
function workspace() {
  const key = Object.hasOwn(workspaces, location.hash.slice(1))
    ? location.hash.slice(1)
    : "inference";
  const [title, description] = workspaces[key];
  document.getElementById("training-panel").hidden =
    key !== "training" || status?.capabilities.training !== "available";
  document.getElementById("tiny-panel").hidden = ![
    "inference",
    "training",
  ].includes(key);
  document.getElementById("echo-panel").hidden = ![
    "inference",
    "training",
  ].includes(key);
  document.getElementById("corpus-panel").hidden = ![
    "inference",
    "training",
    "evaluation",
  ].includes(key);
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash === `#${key}`) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  set("workspace-title", title);
  set("workspace-description", description);
  set(
    "capability",
    status
      ? `Backend: ${status.capabilities[key] ?? "unavailable"}`
      : "Server state unavailable",
  );
  set(
    "capability-detail",
    key === "training"
      ? status?.capabilities.training === "available"
        ? "Jobs and checkpoints are saved on this server."
        : "Start the server with a training catalog to enable jobs."
      : "Use the CLI for the CPU reference and dataset validator.",
  );
}
async function poll() {
  try {
    const [s, d] = await Promise.all([
      fetch("/api/window-v1/system/status"),
      fetch("/api/window-v1/system/devices"),
    ]);
    if (!s.ok || !d.ok) throw new Error(`HTTP ${s.status}/${d.status}`);
    status = await s.json();
    const devices = await d.json();
    set("connection", "● Connected");
    set("server", status.status);
    set("version", `Tesslot ${status.application_version}`);
    set("uptime", `${Math.floor(status.uptime_ms / 1000)} s`);
    const cpu = devices.devices.find((d) => d.kind === "cpu");
    set(
      "cpu",
      cpu?.available_parallelism == null
        ? "Unavailable"
        : `${cpu.available_parallelism} threads`,
    );
    set("platform", cpu ? `${cpu.os} / ${cpu.architecture}` : "Unavailable");
    set("gpu", status.capabilities.cuda);
    set("protocol", `${status.api_version}\n${status.architecture_version}`);
    set("updated", `Last response ${new Date().toLocaleTimeString()}`);
  } catch (error) {
    status = null;
    set("connection", "● Disconnected");
    set("server", "Unavailable");
    for (const id of ["uptime", "cpu", "gpu", "version", "platform"])
      set(id, "—");
    set("protocol", "Server state unavailable");
    set("updated", `Status unavailable: ${error.message}`);
  }
  workspace();
  if (!document.getElementById("training-panel").hidden) await refreshTraining();
  setTimeout(poll, 3000);
}
window.addEventListener("hashchange", workspace);
workspace();
poll();

const tinyBase = "/api/window-v1/";
async function tinyAction(path, body) {
  try {
    const r = await fetch(tinyBase + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const v = await r.json();
    if (!r.ok) throw new Error(v.message || JSON.stringify(v));
    set("tiny-output", JSON.stringify(v, null, 2));
  } catch (e) {
    set("tiny-output", e.message);
  }
}
document.getElementById("tiny-generate").onclick = () =>
  tinyAction("inference/experiments/tiny-qwen/generate", {
    prompt: document.getElementById("tiny-prompt").value,
    max_tokens: 16,
  });
document.getElementById("tiny-train").onclick = () =>
  tinyAction("training/experiments/tiny-qwen/jobs", {
    steps: Number(document.getElementById("tiny-steps").value),
  });
for (const [id, path] of [
  ["tiny-stop", "stop"],
  ["tiny-save", "checkpoint"],
  ["tiny-load", "restore"],
])
  document.getElementById(id).onclick = () =>
    tinyAction("training/experiments/tiny-qwen/" + path);
async function tinyPoll() {
  try {
    const r = await fetch(tinyBase + "inference/experiments/tiny-qwen/status");
    if (!r.ok) throw new Error("Status unavailable");
    const v = await r.json();
    set(
      "tiny-enabled",
      v.enabled
        ? v.busy
          ? "Experiment running"
          : "Experiment ready"
        : "Start the server with --tiny-experiment to enable.",
    );
    for (const id of ["tiny-generate", "tiny-train", "tiny-save"])
      document.getElementById(id).disabled = !v.enabled || v.busy;
    document.getElementById("tiny-load").disabled =
      !v.enabled || v.busy || !v.checkpoint_available;
    document.getElementById("tiny-stop").disabled = !v.enabled || !v.busy;
    if (v.enabled)
      set(
        "tiny-metrics",
        v.error || JSON.stringify(v.metrics.slice(-8), null, 2),
      );
  } catch (e) {
    set("tiny-enabled", e.message);
    for (const id of [
      "tiny-generate",
      "tiny-train",
      "tiny-save",
      "tiny-load",
      "tiny-stop",
    ])
      document.getElementById(id).disabled = true;
  }
  setTimeout(tinyPoll, 1000);
}
tinyPoll();

function showEcho(report) {
  if (!report?.replay) return;
  const r = report.replay;
  set("echo-source", r.source);
  set("echo-result", r.echo);
  set(
    "echo-accuracy",
    `Free-running accuracy: ${(100 * r.accuracy).toFixed(1)}% · step ${report.step} · teacher-forced loss ${report.loss.toFixed(4)} · source-masked loss ${report.source_masked_loss.toFixed(4)} · seed ${report.seed}`,
  );
  const tbody = document.getElementById("echo-ticks");
  tbody.replaceChildren();
  const token = (id) =>
    id == null
      ? "—"
      : id >= 32 && id < 127
        ? String.fromCharCode(id)
        : `\\x${id.toString(16).padStart(2, "0")}`;
  for (const tick of r.ticks) {
    const row = document.createElement("tr");
    for (const value of [
      tick.tick,
      token(tick.source_token),
      token(tick.echo_token),
    ]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    tbody.append(row);
  }
}
async function echoAction(path, body) {
  try {
    const r = await fetch(tinyBase + path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    const result = await r.json();
    if (!r.ok) throw new Error(result.message || JSON.stringify(result));
    set(
      "echo-output",
      result.replay
        ? `Replayed source and echo at step ${result.step}.`
        : JSON.stringify(result, null, 2),
    );
    showEcho(result);
  } catch (e) {
    set("echo-output", e.message);
  }
}
const echoSeed = () => Number(document.getElementById("echo-seed").value);
document.getElementById("echo-generate").onclick = () =>
  echoAction("inference/experiments/tiny-qwen-echo/generate", {
    seed: echoSeed(),
  });
document.getElementById("echo-train").onclick = () =>
  echoAction("training/experiments/tiny-qwen-echo/jobs", {
    steps: Number(document.getElementById("echo-steps").value),
    seed: echoSeed(),
  });
for (const [id, path] of [
  ["echo-stop", "stop"],
  ["echo-save", "checkpoint"],
  ["echo-load", "restore"],
])
  document.getElementById(id).onclick = () =>
    echoAction("training/experiments/tiny-qwen-echo/" + path);
async function echoPoll() {
  try {
    const r = await fetch(
      tinyBase + "inference/experiments/tiny-qwen-echo/status",
    );
    if (!r.ok) throw new Error("Echo status unavailable");
    const v = await r.json();
    set(
      "echo-enabled",
      !v.enabled
        ? "Start the server with --tiny-experiment to enable."
        : v.busy
          ? "Echo experiment running"
          : "Echo experiment ready",
    );
    for (const id of ["echo-generate", "echo-train", "echo-save"])
      document.getElementById(id).disabled = !v.enabled || v.busy;
    document.getElementById("echo-load").disabled =
      !v.enabled || v.busy || !v.checkpoint_available;
    document.getElementById("echo-stop").disabled = !v.enabled || !v.busy;
    if (v.enabled) {
      set(
        "echo-metrics",
        v.error || JSON.stringify(v.metrics.slice(-8), null, 2),
      );
      showEcho(v.echo_result);
    }
  } catch (e) {
    set("echo-enabled", e.message);
    for (const id of [
      "echo-generate",
      "echo-train",
      "echo-save",
      "echo-load",
      "echo-stop",
    ])
      document.getElementById(id).disabled = true;
  }
  setTimeout(echoPoll, 1000);
}
echoPoll();

function showCorpusReport(report) {
  const tbody = document.getElementById("corpus-cases");
  tbody.replaceChildren();
  if (report?.format !== "echo-evaluation/1") {
    set("corpus-evaluation", "No held-out evaluation yet.");
    for (const id of ["corpus-accuracy", "corpus-masked"]) set(id, "—");
    set("corpus-exact", "Entire patterns: —");
    set("corpus-loss", "Teacher-forced loss: —");
    return;
  }
  const percent = (value) => `${(100 * value).toFixed(1)}%`;
  set(
    "corpus-evaluation",
    `${report.split} · ${report.samples} patterns · ${report.target_weight} target letters · measured at model step ${report.model_step}`,
  );
  set("corpus-accuracy", percent(report.free_running_accuracy));
  set(
    "corpus-exact",
    `Entire patterns: ${percent(report.exact_match_rate)} · teacher-forced accuracy: ${percent(report.teacher_forced_accuracy)}`,
  );
  set("corpus-masked", percent(report.source_masked_accuracy));
  set(
    "corpus-loss",
    `Teacher-forced loss: ${report.loss.toFixed(4)} · source-masked loss: ${report.source_masked_loss.toFixed(4)}`,
  );
  for (const c of report.cases) {
    const tr = document.createElement("tr");
    for (const value of [
      c.seed,
      c.replay.source,
      c.replay.echo,
      percent(c.replay.accuracy),
    ]) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.append(td);
    }
    tbody.append(tr);
  }
}
async function corpusAction(action, body) {
  try {
    const r = await fetch(
      tinyBase + "training/experiments/tiny-qwen-echo-corpus/" + action,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
      },
    );
    const value = await r.json();
    if (!r.ok) throw new Error(value.message || JSON.stringify(value));
    set(
      "corpus-output",
      value.format === "echo-evaluation/1"
        ? `Completed ${value.split} evaluation at step ${value.model_step}.`
        : JSON.stringify(value),
    );
    if (value.format === "echo-evaluation/1") showCorpusReport(value);
  } catch (e) {
    set("corpus-output", e.message);
  }
}
document.getElementById("corpus-train").onclick = () =>
  corpusAction("jobs", {
    steps: Number(document.getElementById("corpus-steps").value),
  });
for (const [id, action] of [
  ["corpus-stop", "stop"],
  ["corpus-save", "checkpoint"],
  ["corpus-load", "restore"],
])
  document.getElementById(id).onclick = () => corpusAction(action);
const corpusCounts = { development: 16, test: 16 };
for (const [id, split] of [
  ["corpus-dev", "development"],
  ["corpus-test", "test"],
])
  document.getElementById(id).onclick = () =>
    corpusAction("evaluate", { split, samples: corpusCounts[split] });
async function corpusPoll() {
  const controls = [
    "corpus-train",
    "corpus-dev",
    "corpus-test",
    "corpus-save",
    "corpus-load",
    "corpus-stop",
  ];
  try {
    const r = await fetch(
      tinyBase + "inference/experiments/tiny-qwen-echo-corpus/status",
    );
    if (!r.ok) throw new Error("Corpus status unavailable");
    const v = await r.json();
    set(
      "corpus-enabled",
      !v.enabled
        ? "Start the server with --tiny-experiment to enable."
        : v.busy
          ? "Corpus experiment running"
          : "Corpus experiment ready",
    );
    for (const id of controls)
      document.getElementById(id).disabled = !v.enabled || v.busy;
    document.getElementById("corpus-stop").disabled = !v.enabled || !v.busy;
    document.getElementById("corpus-load").disabled =
      !v.enabled || v.busy || !v.checkpoint_available;
    if (v.enabled) {
      const c = v.corpus;
      corpusCounts.development = c.dataset.development_size;
      corpusCounts.test = c.dataset.test_size;
      set("corpus-dev", `Evaluate development (${corpusCounts.development})`);
      set("corpus-test", `Evaluate test (${corpusCounts.test})`);
      set(
        "corpus-progress",
        `${c.completed_samples} pattern updates committed · ${c.dataset.train_size} training patterns · optimizer ${v.optimizer}`,
      );
      set(
        "corpus-metrics",
        v.error || JSON.stringify(v.metrics.slice(-8), null, 2),
      );
      showCorpusReport(v.echo_result);
    }
  } catch (e) {
    set("corpus-enabled", e.message);
    for (const id of controls) document.getElementById(id).disabled = true;
  }
  setTimeout(corpusPoll, 1500);
}
corpusPoll();


async function trainingRequest(path, body) {
  const response = await fetch(tinyBase + "training/" + path, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const value = await response.json();
  if (!response.ok) throw new Error(value.message ?? `HTTP ${response.status}`);
  return value;
}

function fillTrainingSelect(id, values) {
  const select = document.getElementById(id);
  const previous = select.value;
  if (values.length === select.options.length &&
      values.every((value, index) => select.options[index].value === value)) return;
  select.replaceChildren(...values.map((value) => new Option(value, value)));
  if (values.includes(previous)) select.value = previous;
}

let trainingCatalog = null;
const jobCards = new Map();
function renderJobs(jobs) {
  const section = document.getElementById("training-jobs");
  const active = jobs.some((job) => ["running", "pausing", "stopping"].includes(job.status));
  document.getElementById("training-start").disabled = active;
  for (const job of jobs) {
    let card = jobCards.get(job.id);
    if (!card) {
      const root = document.createElement("article");
      root.className = "workspace";
      const title = document.createElement("h3");
      const metrics = document.createElement("p");
      const runtime = document.createElement("select");
      runtime.setAttribute("aria-label", "Resume runtime");
      runtime.append(...trainingCatalog.runtimes.map((id) => new Option(id, id)));
      runtime.value = job.runtime_id;
      const actions = {};
      for (const [action, label] of Object.entries({
        pause: "Pause after update", resume: "Resume", stop: "Stop after update"
      })) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        button.onclick = () => mutateTraining(
          `jobs/${encodeURIComponent(job.id)}/${action}`,
          action === "resume" ? { runtime_id: runtime.value } : {},
        );
        actions[action] = button;
      }
      root.append(title, metrics, runtime, ...Object.values(actions));
      section.append(root);
      card = { root, title, metrics, runtime, actions };
      jobCards.set(job.id, card);
    }
    const { title, metrics, runtime, actions } = card;
    title.textContent = `${job.dataset_id} · ${job.model_id} · ${job.status}`;
    const progress = job.progress;
    const detail = [
      `Update ${progress.step} of ${job.steps}`,
      `Saved update ${job.checkpoint_step ?? "—"}`,
      `Runtime ${job.runtime_id}`,
      progress.loss == null ? null : `Loss ${progress.loss.toFixed(4)}`,
      progress.validation_loss == null ? null : `Validation ${progress.validation_loss.toFixed(4)}`,
      job.error,
    ];
    metrics.textContent = detail.filter(Boolean).join(" · ");
    const resumable = ["paused", "interrupted", "failed"].includes(job.status);
    runtime.hidden = !resumable;
    actions.resume.hidden = !resumable;
    actions.resume.disabled = active;
    actions.pause.hidden = job.status !== "running";
    actions.stop.hidden = !["running", "pausing", "paused", "interrupted"].includes(job.status);
  }
  const ids = new Set(jobs.map((job) => job.id));
  for (const [id, card] of jobCards) {
    if (!ids.has(id)) {
      card.root.remove();
      jobCards.delete(id);
    }
  }
}

let trainingRefresh = 0;
async function refreshTraining() {
  const generation = ++trainingRefresh;
  try {
    const [catalog, result] = await Promise.all([
      trainingRequest("datasets"), trainingRequest("jobs")
    ]);
    if (generation !== trainingRefresh) return;
    trainingCatalog = catalog;
    fillTrainingSelect("training-dataset", catalog.datasets);
    fillTrainingSelect("training-model", catalog.models);
    fillTrainingSelect("training-runtime", catalog.runtimes);
    renderJobs(result.jobs);
  } catch (error) {
    if (generation === trainingRefresh) {
      set("training-message", error.message);
      document.getElementById("training-start").disabled = true;
    }
  }
}

async function mutateTraining(path, body) {
  try {
    await trainingRequest(path, body);
    set("training-message", "");
  } catch (error) {
    set("training-message", error.message);
  }
  await refreshTraining();
}

document.getElementById("training-form").onsubmit = (event) => {
  event.preventDefault();
  const value = (id) => document.getElementById("training-" + id).value;
  document.getElementById("training-start").disabled = true;
  mutateTraining("jobs", {
    dataset_id: value("dataset"),
    model_id: value("model"),
    runtime_id: value("runtime"),
    steps: Number(value("steps")),
    checkpoint_every: Number(value("interval")),
    optimizer: value("optimizer"),
    mode: "full_parameter_sft",
  });
};
