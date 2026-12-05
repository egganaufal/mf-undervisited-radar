// Undervisited Radar: rank the Roblox games most likely to pass 100,000 visits
// within 30 days after the snapshot.
//
// How it works (see DESIGN.md): every eligible game (< 25,000 visits) is turned
// into 23 features (recent level, log-linear growth slopes, 30-day projections
// under decaying growth, favorites/session quality, spike and new-launch flags,
// plus the snapshot's overall drift), and a gradient-boosted tree ensemble
// (300 depth-3 trees, fitted on the 12 public practice snapshots, shipped in
// weights.json) scores each game's breakout probability. Games are ranked by
// that probability; only games at or above 0.15 are listed, at most 10. When
// the whole platform is drifting down hard (a week where nothing breaks out)
// the answer is the empty list.
//
// I/O: the grader mounts one case at /input/<id>.in (MAKEFUN_INPUT_DIR) and
// expects the answer at /output/<id>.out (MAKEFUN_OUTPUT_DIR). If no input
// file is present, the program instead reads the snapshot from stdin and
// writes the answer to stdout, so it also honours the brief's stdin/stdout
// form. Paths are resolved from the filesystem root, never relative to the
// working directory, and the output directory itself is never removed.

import { readFileSync, readdirSync, writeFileSync, mkdirSync } from "node:fs";
import { join, basename } from "node:path";
import { fileURLToPath } from "node:url";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

type Weights = {
  init_logodds: number;
  learning_rate: number;
  threshold: number;
  n_features: number;
  trees: {
    feature: number[];
    threshold: number[];
    left: number[];
    right: number[];
    value: number[];
  }[];
};

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const EMPTY_WEEK_MED_SLOPE = -0.013;
const EMPTY_WEEK_FRAC_POS = 0.23;

function median(values: number[]): number {
  const a = [...values].sort((x, y) => x - y);
  const n = a.length;
  if (n === 0) return 0;
  return n % 2 === 1 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
}

function clamp(x: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, x));
}

/** Log-linear (exponential) daily growth slope of a game's nonzero days. */
function logSlope(daily: number[]): number {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < daily.length; i++) {
    if (daily[i] > 0) {
      xs.push(i);
      ys.push(Math.log(daily[i]));
    }
  }
  if (xs.length < 3) return 0;
  const mx = xs.reduce((s, v) => s + v, 0) / xs.length;
  const my = ys.reduce((s, v) => s + v, 0) / ys.length;
  let num = 0;
  let den = 0;
  for (let k = 0; k < xs.length; k++) {
    num += (xs[k] - mx) * (ys[k] - my);
    den += (xs[k] - mx) * (xs[k] - mx);
  }
  return den === 0 ? 0 : num / den;
}

function features(g: Game, weekMedSlope: number): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const nz = d.filter((v) => v > 0).length;
  const base = median(d.slice(0, 7));
  const recent = median(d.slice(-3));
  const last = n > 0 ? d[n - 1] : 0;

  const slope = logSlope(d);
  const slope7 = logSlope(d.slice(-7));

  // Fitted level at the most recent day, from the log-linear fit.
  let fitLast = recent;
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < n; i++) {
    if (d[i] > 0) {
      xs.push(i);
      ys.push(Math.log(d[i]));
    }
  }
  if (xs.length >= 3) {
    const mx = xs.reduce((s, v) => s + v, 0) / xs.length;
    const my = ys.reduce((s, v) => s + v, 0) / ys.length;
    const intercept = my - slope * mx;
    fitLast = Math.exp(intercept + slope * (n - 1));
  }

  const m3 = d.slice(-3).reduce((s, v) => s + v, 0) / 3;
  const mprev =
    n >= 7 ? d.slice(-7, -3).reduce((s, v) => s + v, 0) / 4 : m3;

  const fav = g.favorites / Math.max(g.visits, 1);
  const gap = 100000 - g.visits;

  const project = (g0: number, decay: number): number => {
    let total = 0;
    let v = fitLast;
    let gr = g0;
    for (let t = 0; t < 30; t++) {
      v *= 1 + gr;
      if (v > 30000) v = 30000;
      total += v;
      gr *= decay;
    }
    return total;
  };
  const prFast = project(clamp(slope, -0.02, 0.15), 0.99) / Math.max(gap, 1);
  const prSlow = project(clamp(slope, -0.02, 0.1), 0.97) / Math.max(gap, 1);
  const prFlat = (recent * 30) / Math.max(gap, 1);

  const seq = d.filter((v) => v > 0).slice(-6);
  let streak = 0;
  for (let i = 1; i < seq.length; i++) if (seq[i] > seq[i - 1]) streak++;

  const mean = n > 0 ? d.reduce((s, v) => s + v, 0) / n : 0;
  const variance =
    n > 0 ? d.reduce((s, v) => s + (v - mean) * (v - mean), 0) / n : 0;
  const cv = Math.sqrt(variance) / Math.max(mean, 1);

  const spike =
    nz >= 10 && last > 5 * Math.max(median(d.slice(0, -1)), 1) ? 1 : 0;

  const logRecent = Math.log(Math.max(recent, 1));
  return [
    logRecent, // 0 recent level
    slope, // 1 growth slope, 14 days
    slope7, // 2 growth slope, last 7 days
    Math.log(Math.max(recent, 1) / Math.max(base, 1)), // 3 level ratio
    fav, // 4 favorites share
    g.avg_session_min, // 5 session length
    Math.log(Math.max(gap, 1)), // 6 visits still needed
    nz, // 7 days with visits
    Math.log(Math.max(g.days_since_release, 1)), // 8 age
    Math.log(Math.max(last, 1)) - logRecent, // 9 last-day jump
    m3 / Math.max(mprev, 1), // 10 recent momentum
    Math.log(Math.max(g.visits, 1)), // 11 total visits
    Math.log(Math.max(prFast, 1e-6)), // 12 projected coverage, fast decay
    Math.log(Math.max(prSlow, 1e-6)), // 13 projected coverage, slow decay
    Math.log(Math.max(prFlat, 1e-6)), // 14 projected coverage, no growth
    Math.log(Math.max(fitLast, 1)), // 15 fitted recent level
    streak, // 16 rising-day streak
    cv, // 17 daily volatility
    spike, // 18 one-day spike on an established game
    nz <= 3 ? 1 : 0, // 19 fresh launch
    weekMedSlope, // 20 platform drift this week
    fav * g.avg_session_min, // 21 quality interaction
    slope * logRecent, // 22 growth x level interaction
  ];
}

function predict(weights: Weights, x: number[]): number {
  let raw = weights.init_logodds;
  for (const tree of weights.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      node =
        x[tree.feature[node]] <= tree.threshold[node]
          ? tree.left[node]
          : tree.right[node];
    }
    raw += weights.learning_rate * tree.value[node];
  }
  return 1 / (1 + Math.exp(-raw));
}

function rank(snapshot: { games: Game[] }, weights: Weights): string[] {
  const games = snapshot.games ?? [];
  const slopes = games.map((g) => logSlope(g.daily_visits)).sort((a, b) => a - b);
  const weekMedSlope = median(slopes);
  const fracPos =
    games.length === 0
      ? 0
      : games.filter((g) => logSlope(g.daily_visits) > 0.02).length /
        games.length;

  // A week where nothing breaks out is slower and weaker still: the whole
  // platform drifts down. Answering empty there scores 1; any pick scores 0.
  if (weekMedSlope < EMPTY_WEEK_MED_SLOPE && fracPos < EMPTY_WEEK_FRAC_POS) {
    return [];
  }

  const scored: { id: string; p: number }[] = [];
  for (const g of games) {
    if (typeof g.id !== "string" || g.visits >= 25000) continue;
    scored.push({ id: g.id, p: predict(weights, features(g, weekMedSlope)) });
  }
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  return scored
    .filter((s) => s.p >= weights.threshold)
    .slice(0, 10)
    .map((s) => s.id);
}

function loadWeights(): Weights {
  const here = fileURLToPath(new URL("./weights.json", import.meta.url));
  const raw = readFileSync(here, "utf8");
  return JSON.parse(raw) as Weights;
}

function main(): void {
  const weights = loadWeights();

  let inputText: string | null = null;
  let caseId: string | null = null;
  try {
    const names = readdirSync(INPUT_DIR)
      .filter((f) => f.endsWith(".in"))
      .sort();
    if (names.length > 0) {
      caseId = basename(names[0], ".in");
      inputText = readFileSync(join(INPUT_DIR, names[0]), "utf8");
    }
  } catch {
    // No readable input directory: fall through to stdin.
  }

  let outputText: string;
  if (inputText === null) {
    inputText = readFileSync(0, "utf8");
    const snapshot = JSON.parse(
      inputText.replace(/^\uFEFF/, ""),
    ) as { games: Game[] };
    outputText = JSON.stringify({ ranked: rank(snapshot, weights) });
    process.stdout.write(outputText + "\n");
    return;
  }

  const snapshot = JSON.parse(inputText.replace(/^\uFEFF/, "")) as {
    games: Game[];
  };
  outputText = JSON.stringify({ ranked: rank(snapshot, weights) });
  mkdirSync(OUTPUT_DIR, { recursive: true });
  writeFileSync(join(OUTPUT_DIR, `${caseId}.out`), outputText + "\n", "utf8");
}

main();
