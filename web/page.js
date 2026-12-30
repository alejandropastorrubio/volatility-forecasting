"use strict";
// Shows the numbers of data.js. The only thing it does to them is to change the
// sign when the two models are picked in the other order, and to round.

const HORIZONS = ["1", "5", "22"];
const PERIODS = { all: "days", calm: "calm days", turbulent: "turbulent days" };
const ANSWERS = {
  wins: "AI model wins",
  "cannot tell": "Too close to call",
  loses: "Formula wins",
};
const LEVEL = 0.05;

const $ = (id) => document.getElementById(id);
const models = RESULTS.models;
const state = readAddress();

function gap(first, second) {
  // [first minus second, low end, high end, p-value]
  const pairs = RESULTS.runs[state.run].pairs[`${state.horizon} ${state.period}`];
  const kept = pairs[`${first} ${second}`];
  if (kept) return kept;
  const [difference, low, high, p] = pairs[`${second} ${first}`];
  return [-difference, -high, -low, p];
}

function size(value) {
  const text = Math.abs(value).toFixed(3);
  return text === "0.000" ? "less than 0.001" : text;
}

function signed(value) {
  const text = Math.abs(value).toFixed(3);
  if (text === "0.000") return text;
  return (value < 0 ? "\u2212" : "+") + text;
}

const side = (value) => (value < 0 ? "lower" : "higher");
const ahead = (horizon) => (horizon === "1" ? "1 day ahead" : `${horizon} days ahead`);
const capital = (text) => text[0].toUpperCase() + text.slice(1);

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

// Controls

function buildControls() {
  const grid = $("grid");
  grid.append(element("span"));
  for (const horizon of HORIZONS) {
    grid.append(element("span", { className: "head" }, ahead(horizon)));
  }
  for (const [run, { title, learns, answers }] of Object.entries(RESULTS.runs)) {
    const note = element("span", { className: "note" }, learns);
    grid.append(element("span", { className: "run" }, title, note));
    for (const horizon of HORIZONS) {
      const answer = answers[horizon];
      const input = element("input", {
        type: "radio",
        name: "case",
        value: `${run} ${horizon}`,
      });
      input.setAttribute("aria-label", `${title}, ${ahead(horizon)}: ${ANSWERS[answer]}`);
      const words = element("span", { className: `cell ${answer.replace(" ", "-")}` });
      words.append(ANSWERS[answer]);
      grid.append(element("label", {}, input, words));
    }
  }
  for (const id of ["first", "second"]) {
    for (const [model, { name }] of Object.entries(models)) {
      $(id).append(element("option", { value: model }, name));
    }
  }
  $("controls").addEventListener("change", ({ target }) => {
    if (target.name === "case") [state.run, state.horizon] = target.value.split(" ");
    else if (target.id === "period") state.period = target.value;
    else pick(target.id, target.value);
    show();
  });
}

function pick(which, model) {
  // Picking the model of the other list swaps the two.
  const other = which === "first" ? "second" : "first";
  if (state[other] === model) state[other] = state[which];
  state[which] = model;
}

// The address keeps the choice, so that a comparison can be linked.

function readAddress() {
  const asked = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  const start = {
    run: "expanding",
    horizon: "1",
    period: "all",
    first: "transformer",
    second: "har-qlike",
  };
  const allowed = {
    run: Object.keys(RESULTS.runs),
    horizon: HORIZONS,
    period: Object.keys(PERIODS),
    first: Object.keys(models),
    second: Object.keys(models),
  };
  const found = { ...start };
  for (const key of Object.keys(start)) {
    if (allowed[key].includes(asked[key])) found[key] = asked[key];
  }
  if (found.first === found.second) {
    [found.first, found.second] = [start.first, start.second];
  }
  return found;
}

// Answer

function show() {
  const { run, horizon, period, first, second } = state;
  for (const input of document.querySelectorAll("#grid input")) {
    input.checked = input.value === `${run} ${horizon}`;
  }
  $("period").value = period;
  $("first").value = first;
  $("second").value = second;
  $("ideas").replaceChildren(
    ...[first, second].map((model) =>
      element(
        "div",
        {},
        element("dt", {}, `${models[model].name}: `),
        element("dd", {}, `${models[model].idea}.`),
      ),
    ),
  );
  showAnswer();
  showRivals();
  history.replaceState(null, "", `#${new URLSearchParams(state)}`);
}

function showAnswer() {
  const { title, days } = RESULTS.runs[state.run];
  const [value] = gap(state.first, state.second);
  const [better, worse] =
    value <= 0 ? [state.first, state.second] : [state.second, state.first];
  const [difference, low, high, p] = gap(better, worse);
  const count = `${days[state.period].toLocaleString("en")} ${PERIODS[state.period]}`;
  const [winner, loser] = [models[better].words, models[worse].words];

  $("context").textContent = `${title}, ${ahead(state.horizon)}, ${count}`;
  if (p < LEVEL) {
    $("headline").textContent = capital(`${winner} was clearly better than ${loser}`);
    $("meaning").textContent =
      `Its average error was ${size(difference)} lower. The 95% interval goes from ` +
      `${size(low)} to ${size(high)} lower. It leaves out zero, so luck alone is an ` +
      "unlikely reason.";
  } else {
    $("headline").textContent = "Too close to call";
    $("meaning").textContent =
      `${capital(winner)} had a lower average error than ${loser}, by ` +
      `${size(difference)}. But the 95% interval goes from ${size(low)} ${side(low)} ` +
      `to ${size(high)} ${side(high)}. It includes zero, so the gap could be luck.`;
  }
  const shown = p < 0.001 ? "below 0.001" : p.toFixed(3);
  $("test").textContent =
    `Diebold-Mariano test: p-value ${shown}, not corrected for the number of pairs.`;
}

// Every other model against the first one

function showRivals() {
  const { first, second } = state;
  const { name, words } = models[first];
  $("others").textContent = capital(`${words} against every other model`);
  $("how-to-read").textContent =
    `Left of zero, the other model had the lower error. Right of zero, ${words} did. ` +
    "If a line crosses zero, the gap could be luck. Pick a model to compare it above.";

  const rivals = Object.keys(models).filter((model) => model !== first);
  const gaps = new Map(rivals.map((model) => [model, gap(model, first)]));
  const { ticks, place } = scaleFor([...gaps.values()]);

  const lines = () =>
    ticks.map((tick) => {
      const line = element("span", { className: tick === 0 ? "tick zero" : "tick" });
      line.style.left = place(tick);
      return line;
    });
  $("scale").replaceChildren(
    ...ticks.map((tick) => {
      const label = element("span", { className: "tick-label" }, tick === 0 ? "0" : tickLabel(tick));
      label.style.left = place(tick);
      return label;
    }),
  );
  const focused = document.activeElement?.dataset?.model;
  document.querySelector("#rivals tbody").replaceChildren(
    ...rivals.map((model) => {
      const [difference, low, high] = gaps.get(model);
      const color = models[model].formula ? "formula" : "network";
      const interval = element("span", { className: `interval ${color}` });
      interval.style.left = place(low);
      interval.style.right = `calc(100% - ${place(high)})`;
      const dot = element("span", { className: `dot ${color}` });
      dot.style.left = place(difference);
      const plot = element("div", { className: "plot" }, ...lines(), interval, dot);
      plot.setAttribute("aria-hidden", "true");

      const button = element("button", { type: "button" }, models[model].name);
      button.dataset.model = model;
      button.setAttribute("aria-pressed", String(model === second));
      button.addEventListener("click", () => {
        state.second = model;
        show();
      });
      const range = element(
        "span",
        { className: "note" },
        `${signed(low)} to ${signed(high)}`,
      );
      const row = element(
        "tr",
        { className: model === second ? "chosen" : "" },
        element("th", { scope: "row" }, button),
        element("td", {}, plot),
        element("td", {}, signed(difference), range),
      );
      return row;
    }),
  );
  // The rows are new, so the button that was pressed needs the focus back.
  if (focused) document.querySelector(`button[data-model="${focused}"]`)?.focus();
}

function scaleFor(gaps) {
  const lowest = Math.min(0, ...gaps.map(([, low]) => low));
  const highest = Math.max(0, ...gaps.map(([, , high]) => high));
  const step = [0.02, 0.05, 0.1, 0.2, 0.5].find((s) => (highest - lowest) / s <= 4) ?? 1;
  const ticks = [];
  for (let k = Math.ceil(lowest / step); k * step <= highest; k++) ticks.push(k * step);
  const room = (highest - lowest) * 0.03;
  const [from, to] = [lowest - room, highest + room];
  return { ticks, place: (value) => `${(100 * (value - from)) / (to - from)}%` };
}

function tickLabel(tick) {
  return (tick < 0 ? "\u2212" : "") + String(Number(Math.abs(tick).toFixed(2)));
}

buildControls();
show();
window.addEventListener("hashchange", () => {
  Object.assign(state, readAddress());
  show();
});
