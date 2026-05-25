const players = ["North", "East", "South", "West"];
const teamNames = ["N/S", "E/W"];
let state = null;
let runTimer = null;
let currentModelPath = null;

const $ = (id) => document.getElementById(id);

async function api(path, payload = null) {
  const options = payload
    ? {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    : {};
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}

async function refresh() {
  state = await api("/api/state");
  render();
}

async function fetchModels() {
  const data = await api("/api/models");
  currentModelPath = data.current;
  const sel = $("modelSelect");
  sel.innerHTML = "";
  if (!data.models.length) {
    sel.innerHTML = '<option value="">No models available yet</option>';
    $("loadModelBtn").disabled = true;
    return;
  }
  $("loadModelBtn").disabled = false;
  data.models.forEach((m) => {
    const opt = document.createElement("option");
    opt.value = m.path;
    opt.textContent = `${m.label}  (${m.size_mb} MB)`;
    if (m.path === data.current) opt.selected = true;
    sel.appendChild(opt);
  });
}

async function loadSelectedModel() {
  const path = $("modelSelect").value;
  if (!path) return;
  const btn = $("loadModelBtn");
  btn.disabled = true;
  btn.textContent = "Loading…";
  try {
    const result = await api("/api/load_model", { path });
    currentModelPath = result.current;
    $("modelStatus").textContent = result.model_status;
    if (!result.current) showToast(result.model_status);
  } catch (e) {
    showToast(e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Load";
  }
}

async function newRound(mode) {
  stopRun();
  state = await api("/api/new", { mode });
  render();
}

async function sendAction(action) {
  stopRun();
  state = await api("/api/action", { action });
  render();
}

async function stepAuto(maxSteps = 1) {
  state = await api("/api/auto", { max_steps: maxSteps });
  render();
}

function toggleRun() {
  if (runTimer) {
    stopRun();
    return;
  }
  $("runBtn").textContent = "Pause";
  runTimer = setInterval(async () => {
    try {
      await stepAuto(state?.mode === "self" ? 8 : 128);
      if (!state || state.phase === "DONE" || state.is_human_turn) stopRun();
    } catch (error) {
      showToast(error.message);
      stopRun();
    }
  }, 450);
}

function stopRun() {
  if (runTimer) {
    clearInterval(runTimer);
    runTimer = null;
  }
  $("runBtn").textContent = "Run";
}

function render() {
  if (!state) return;
  if (state.error) showToast(state.error);
  renderHeader();
  renderSeats();
  renderTrick();
  renderActions();
  renderLogs();
  renderSummary();
}

function renderHeader() {
  const turn = `${state.current_player_name} (${teamNames[state.current_team]})`;
  const mode = state.mode === "human" ? "Human vs Model" : "Model Self-Play";
  $("statusLine").textContent = `${mode} · ${state.phase} · ${state.auction_mode} · turn ${turn}`;
  $("team0Score").textContent = state.team_points[0];
  $("team1Score").textContent = state.team_points[1];
  $("team0Tricks").textContent = `${state.team_trick_wins[0]} tricks`;
  $("team1Tricks").textContent = `${state.team_trick_wins[1]} tricks`;
  $("modelStatus").textContent = state.model_status;

  const bid = state.highest_bid;
  const bidLabel = bid.value === 500 ? "Capot" : bid.value;
  const surmancheTag = bid.surmanche ? " (surmanche)" : "";
  $("contractText").textContent =
    bid.bidder >= 0 ? `${bidLabel} ${bid.trump_name} by ${bid.bidder_name}${surmancheTag}` : "none";
  $("doubleText").textContent = bid.surmanche
    ? "surmanche"
    : ["plain", "contre", "surcontre"][bid.double_state] || "plain";

  $("stepBtn").disabled = state.phase === "DONE";
  $("runBtn").disabled = state.phase === "DONE";
}

function renderSeats() {
  for (let player = 0; player < 4; player += 1) {
    const seat = $(`seat-${player}`);
    const hand = state.hands[String(player)];
    const isHuman = state.human_players.includes(player);
    const active = player === state.current_player;
    const legalPlayIds = new Set(state.legal_actions.filter((a) => a.kind === "play").map((a) => a.id));
    const handHtml = hand
      ? `<div class="hand">${hand.map((card) => cardView(card, state.is_human_turn && active && legalPlayIds.has(card.id))).join("")}</div>`
      : `<div class="concealed">${state.hand_counts[player]} cards</div>`;

    seat.className = `seat seat-${["north", "east", "south", "west"][player]}`;
    seat.innerHTML = `
      <div class="seat-head">
        <div>
          <div class="seat-name">${players[player]}</div>
          <div class="muted">${teamNames[stateTeam(player)]}</div>
        </div>
        <div class="seat-meta">
          ${isHuman ? `<span class="pill team${stateTeam(player)}">You</span>` : `<span class="pill team${stateTeam(player)}">Model</span>`}
          ${active ? '<span class="pill active">Turn</span>' : ""}
          ${player === state.dealer ? '<span class="pill">Dealer</span>' : ""}
        </div>
      </div>
      ${handHtml}
    `;

    seat.querySelectorAll("[data-card-action]").forEach((node) => {
      node.addEventListener("click", () => sendAction(Number(node.dataset.cardAction)));
    });
  }
}

function renderTrick() {
  $("currentTrick").innerHTML =
    state.current_trick.length === 0
      ? '<div class="muted">No cards on table</div>'
      : state.current_trick
          .map(
            (item) => `
              <div class="trick-item">
                <div class="muted">${item.player_name}</div>
                ${cardView(item.card, false)}
              </div>
            `
          )
          .join("");
}

function renderActions() {
  const box = $("actionList");
  if (state.phase === "DONE") {
    box.innerHTML = '<span class="muted">Round finished</span>';
    return;
  }
  if (state.mode === "human" && !state.is_human_turn) {
    box.innerHTML = '<span class="muted">Model turn</span>';
    return;
  }
  if (state.mode === "self") {
    box.innerHTML = '<span class="muted">Use Step or Run</span>';
    return;
  }
  box.innerHTML = state.legal_actions
    .map((action) => `<button type="button" class="action-${action.kind}" data-action="${action.id}">${actionLabel(action)}</button>`)
    .join("");
  box.querySelectorAll("[data-action]").forEach((button) => {
    button.addEventListener("click", () => sendAction(Number(button.dataset.action)));
  });
}

function renderLogs() {
  $("auctionLog").innerHTML = state.auction_history.length
    ? state.auction_history.map((event) => logRow(event.player_name, actionLabel(event.action))).join("")
    : '<span class="muted">No auction calls</span>';

  $("playLog").innerHTML = state.play_history.length
    ? state.play_history.map((event) => logRow(event.player_name, event.card.label)).join("")
    : '<span class="muted">No cards played</span>';

  $("lastLog").innerHTML = state.last_actions.length
    ? [...state.last_actions].reverse().map((event) => logRow(event.player_name, `${event.kind}: ${event.label}`)).join("")
    : '<span class="muted">No actions yet</span>';
}

function renderSummary() {
  const panel = $("summary");
  if (!state.summary) {
    panel.classList.add("hidden");
    panel.innerHTML = "";
    return;
  }
  const summary = state.summary;
  panel.classList.remove("hidden");
  panel.innerHTML = `
    <strong>Round complete</strong>
    <span class="muted">
      raw ${summary.raw_points[0]}-${summary.raw_points[1]},
      settled ${summary.settled_points[0]}-${summary.settled_points[1]},
      winner ${summary.winner_team >= 0 ? teamNames[summary.winner_team] : "none"}
    </span>
  `;
}

function cardView(card, clickable) {
  const rank = card.label.split("-")[0];
  const suit = card.suit_name;
  const attr = clickable ? ` data-card-action="${card.id}"` : "";
  return `
    <button type="button" class="card${clickable ? " clickable" : ""}"${attr}>
      <span class="rank">${rank}</span>
      <span class="suit">${suit}</span>
    </button>
  `;
}

function actionLabel(action) {
  if (action.kind === "bid") {
    return `${action.bid_value === 500 ? "Capot" : action.bid_value} ${action.trump_name}`;
  }
  if (action.kind === "belote") return "Belote";
  if (action.kind === "play" && action.card) return action.card.label;
  return action.label;
}

function logRow(left, right) {
  return `<div class="log-row"><strong>${left}</strong><span>${right}</span></div>`;
}

function stateTeam(player) {
  return player % 2 === 0 ? 0 : 1;
}

function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.remove("hidden");
  setTimeout(() => toast.classList.add("hidden"), 3200);
}

$("newHumanBtn").addEventListener("click", () => newRound("human"));
$("newSelfBtn").addEventListener("click", () => newRound("self"));
$("stepBtn").addEventListener("click", () => stepAuto(state?.mode === "self" ? 1 : 128));
$("runBtn").addEventListener("click", toggleRun);
$("loadModelBtn").addEventListener("click", loadSelectedModel);
$("refreshModelsBtn").addEventListener("click", () => fetchModels().catch((e) => showToast(e.message)));

refresh().catch((error) => showToast(error.message));
fetchModels().catch((error) => showToast(error.message));
