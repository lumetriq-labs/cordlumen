import { drawGuide, drawMeasure, drawPosts, verdict } from "./draw";
import { watchForUpdates } from "./freshness";
import { setupInstall } from "./install";
import { loadDetector, type Detector } from "./keypoints";
import { log, logEnvironment } from "./log";
import { analyze, type Result } from "./pipeline";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const fileInput = $<HTMLInputElement>("file");
const status = $<HTMLParagraphElement>("status");
const verdictEl = $<HTMLDivElement>("verdict");
const view = $<HTMLCanvasElement>("view");
const timingsEl = $<HTMLTableElement>("timings");
const menu = $<HTMLElement>("menu");
const menuError = $<HTMLParagraphElement>("menuError");

const DISPLAY_W = 1600;

// Screens in one page: the menu, plus one section per `data-screen` name, opened by the URL hash (#result,
// #legend, ...). Each screen is a history entry, so the browser's back button and the iOS edge swipe return to
// the menu. Sections carry no matching id, so the browser never scrolls to them on its own.
const screens = [...document.querySelectorAll<HTMLElement>("[data-screen]")];
const RESULT_HASH = "#result";
/** A tab's own screen (the menu included) has been shown, so there is a history entry to go back to. */
let tabScreenShown = false;

// The tab bar: one link per top-level screen ("#" is the menu, then "#howto" and "#install").
const tabs = [...document.querySelectorAll<HTMLAnchorElement>("#tabs .tab")];
const isTabScreen = (name: string) => tabs.some((t) => t.hash.slice(1) === name);

/** The tab a screen belongs to: its own, or the tab whose screen links to it (e.g. #tips is listed on #howto). */
function tabOf(name: string): string {
  if (isTabScreen(name)) return name;
  const link = `a[href="#${CSS.escape(name)}"]`;
  const parent = screens.find((s) => isTabScreen(s.dataset.screen ?? "") && s.querySelector(link));
  return parent?.dataset.screen ?? "";
}

// The menu's tab: a plain "#" link would leave a stray "#" in the address, so go to the bare address instead.
tabs
  .find((t) => t.hash === "")
  ?.addEventListener("click", (e) => {
    e.preventDefault();
    if (!location.hash) return;
    history.pushState(null, "", location.pathname + location.search);
    showScreen();
  });

function showScreen() {
  const name = location.hash.slice(1);
  let found = false;
  for (const s of screens) {
    s.hidden = s.dataset.screen !== name;
    found ||= !s.hidden;
  }
  menu.hidden = found;
  const tab = found ? tabOf(name) : "";
  for (const t of tabs) {
    if (t.hash.slice(1) === tab) t.setAttribute("aria-current", "page");
    else t.removeAttribute("aria-current");
  }
  tabScreenShown ||= !found || isTabScreen(name);
  scrollTo(0, 0);
}

function openResult() {
  menuError.hidden = true;
  if (location.hash !== RESULT_HASH) history.pushState(null, "", RESULT_HASH);
  showScreen();
}

/** Back to where the screen was opened from; when it was opened directly (nothing of this site behind it), go to
 *  its tab's own screen instead. */
function goBack() {
  if (tabScreenShown) {
    history.back();
  } else {
    const tab = tabOf(location.hash.slice(1));
    history.replaceState(null, "", tab ? `#${tab}` : location.pathname + location.search);
    showScreen();
  }
}

// A reload on #result has no photo to show; #help is a screen that no longer exists.
if (location.hash === RESULT_HASH || location.hash === "#help") {
  history.replaceState(null, "", location.pathname + location.search);
}
showScreen();
addEventListener("popstate", showScreen);
addEventListener("hashchange", showScreen);
for (const b of document.querySelectorAll(".nav-back")) b.addEventListener("click", goBack);
$("again").addEventListener("click", () => fileInput.click());

$("build").textContent = `${__BUILD_ID__} · ${__BUILD_TIME__}`;
watchForUpdates();
setupInstall();
void logEnvironment();

// Temporary (2026-12-07): viewport numbers under the build label, to find out why the home-screen app
// sits 44 pt too high after landscape → portrait. Remove once the numbers are in, `strayScrollFixes` included.
let strayScrollFixes = 0;
{
  const probe = document.body.appendChild(document.createElement("div"));
  probe.style.cssText =
    "position:fixed;top:0;left:0;width:0;height:0;visibility:hidden;" +
    "padding:env(safe-area-inset-top) 0 env(safe-area-inset-bottom)";
  const n = Math.round;
  const showViewport = (): void => {
    const pad = getComputedStyle(probe);
    const vv = window.visualViewport;
    const root = document.documentElement;
    const mainTop = document.querySelector("main")?.getBoundingClientRect().top ?? NaN;
    $("build").textContent =
      `${__BUILD_ID__} · ${__BUILD_TIME__}\n` +
      `in ${innerWidth}x${innerHeight} cl ${root.clientHeight} sc ${screen.width}x${screen.height}\n` +
      `sy ${n(scrollY)} sh ${root.scrollHeight} vv ${vv ? `${n(vv.height)}/${n(vv.offsetTop)}` : "-"}\n` +
      `sat ${n(parseFloat(pad.paddingTop))} sab ${n(parseFloat(pad.paddingBottom))} main ${n(mainTop)} fix ${strayScrollFixes}`;
  };
  showViewport();
  setInterval(showViewport, 500);
}
addEventListener("error", (e) => log("error", e.message));
addEventListener("unhandledrejection", (e) => log("unhandledrejection", e.reason));

const params = new URLSearchParams(location.search);

let detector: Promise<{ det: Detector; ms: number }> | null = null;

function getDetector() {
  if (!detector) {
    const t = performance.now();
    detector = loadDetector().then((det) => ({ det, ms: performance.now() - t }));
    detector.catch(() => (detector = null));
  }
  return detector;
}

async function readImage(file: Blob): Promise<ImageData> {
  const bmp = await createImageBitmap(file);
  const c = document.createElement("canvas");
  c.width = bmp.width;
  c.height = bmp.height;
  const ctx = c.getContext("2d")!;
  ctx.drawImage(bmp, 0, 0);
  bmp.close();
  const data = ctx.getImageData(0, 0, c.width, c.height);
  c.width = c.height = 0;
  return data;
}

function showTimings(rows: [string, string][]) {
  const body = timingsEl.tBodies[0]!;
  body.replaceChildren(
    ...rows.map(([k, v]) => {
      const tr = document.createElement("tr");
      for (const text of [k, v]) tr.append(Object.assign(document.createElement("td"), { textContent: text }));
      return tr;
    }),
  );
  timingsEl.hidden = false;
}

const sec = (ms: number | undefined) => (ms === undefined ? "-" : `${(ms / 1000).toFixed(2)} 秒`);

async function run(file: Blob) {
  verdictEl.hidden = true;
  timingsEl.hidden = true;
  view.width = view.height = 0;
  try {
    log("判定開始", file.type, `${(file.size / 1e6).toFixed(1)} MB`);
    status.textContent = "写真を読み込み中…";
    const image = await readImage(file);
    log("写真の読み込み完了", `${image.width}x${image.height}`);
    const s = Math.min(1, DISPLAY_W / image.width);
    view.width = Math.round(image.width * s);
    view.height = Math.round(image.height * s);
    const ctx = view.getContext("2d")!;
    const bmp = await createImageBitmap(image);
    ctx.drawImage(bmp, 0, 0, view.width, view.height);
    bmp.close();

    status.textContent = "モデルを準備中…";
    const { det, ms: loadMs } = await getDetector();
    const t = performance.now();
    const r = await analyze(image, det, (label) => {
      log(label);
      status.textContent = label;
    });
    const total = performance.now() - t;
    log("判定終了", r.ok ? `中央 ${(r.center * 100).toFixed(1)} cm` : r.reason, r.timings);

    showTimings([
      ["実行環境", "WebAssembly（CPU）"],
      ["モデルの準備（初回のみ）", sec(loadMs)],
      ["ポストの検出", sec(r.timings.posts)],
      ["ネット中央の検出", sec(r.timings.centre)],
      ["判定の合計", sec(total)],
      ["写真のサイズ", `${image.width} × ${image.height}`],
      ...(r.ok ? ([["ポストの確信度", r.scores.map((s) => s.toFixed(2)).join(" / ")]] as [string, string][]) : []),
    ]);

    showResult(ctx, r, s);
  } catch (err) {
    log("例外", err);
    console.error(err);
    status.textContent = `エラー: ${errorText(err)}`;
  }
}

const errorText = (err: unknown) => (err instanceof Error ? err.message : String(err));

function showResult(ctx: CanvasRenderingContext2D, r: Result, s: number) {
  if (!r.ok) {
    verdictEl.hidden = true;
    delete document.body.dataset.level;
    status.textContent = r.reason;
    return;
  }
  const v = verdict(r.center);
  drawGuide(ctx, r.toImg, v, { scale: s });
  drawPosts(ctx, r.posts, s);
  drawMeasure(ctx, r.centerPt, s);
  const el = (tag: string, className: string, textContent: string) =>
    Object.assign(document.createElement(tag), { className, textContent });
  const diff = `${v.diff >= 0 ? "+" : ""}${(v.diff * 100).toFixed(1)} cm`;
  const small = el("small", "", `中央 ${(r.center * 100).toFixed(1)} cm`);
  small.append(el("span", "v-paren", `（${diff}）`));
  verdictEl.className = `verdict ${v.level}`;
  verdictEl.replaceChildren(el("span", "v-diff", diff), el("span", "v-label", v.label), small);
  verdictEl.hidden = false;
  document.body.dataset.level = v.level;
  status.textContent = "";
}

// Live mode: take the newest camera frame, judge it, show it, repeat. Frames that arrive while a frame is being
// judged are never read, so they are dropped.
const liveBtn = $<HTMLButtonElement>("live");
const liveStopBtn = $<HTMLButtonElement>("liveStop");
const cam = $<HTMLVideoElement>("cam");
const liveHint = $<HTMLParagraphElement>("liveHint");
interface LiveSession {
  stop: boolean;
  stream?: MediaStream;
}
let live: LiveSession | null = null;

const nextFrame = () => new Promise<void>((r) => requestAnimationFrame(() => r()));
/** Stops the camera at once; the loop ends at its next check. */
function stopLive() {
  if (!live) return;
  live.stop = true;
  live.stream?.getTracks().forEach((t) => t.stop());
  cam.srcObject = null;
  live = null;
  document.body.classList.remove("live-on");
  delete document.body.dataset.level;
  liveHint.hidden = true;
}

async function startLive() {
  const session: LiveSession = { stop: false };
  live = session;
  document.body.classList.add("live-on");
  scrollTo(0, 0);
  liveHint.hidden = false;
  verdictEl.hidden = true;
  timingsEl.hidden = true;
  view.width = view.height = 0;
  const work = document.createElement("canvas");
  try {
    status.textContent = "カメラを起動中…";
    // Ask for 4K from the back camera; iPhone Safari gives 3840 x 2160 (2160 x 3840 held upright).
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: "environment" }, width: { ideal: 3840 }, height: { ideal: 2160 } },
    });
    session.stream = stream;
    if (session.stop) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    cam.srcObject = stream;
    await cam.play();
    const set = stream.getVideoTracks()[0]!.getSettings();
    log("カメラ", `${set.width}x${set.height}`, `${set.frameRate} fps`);
    status.textContent = "モデルを準備中…";
    const { det } = await getDetector();
    const wctx = work.getContext("2d", { willReadFrequently: true })!;
    while (!session.stop) {
      const w = cam.videoWidth;
      const h = cam.videoHeight;
      if (!w || !h) {
        await nextFrame();
        continue;
      }
      if (work.width !== w || work.height !== h) {
        work.width = w;
        work.height = h;
      }
      wctx.drawImage(cam, 0, 0);
      const image = wctx.getImageData(0, 0, w, h);
      const t = performance.now();
      const r = await analyze(image, det);
      const ms = performance.now() - t;
      if (session.stop) break;
      const s = Math.min(1, DISPLAY_W / w);
      view.width = Math.round(w * s);
      view.height = Math.round(h * s);
      const ctx = view.getContext("2d")!;
      ctx.drawImage(work, 0, 0, view.width, view.height);
      showResult(ctx, r, s);
      showTimings([
        ["カメラ", `${w} × ${h}`],
        ["1 回の判定", sec(ms)],
      ]);
      // One repaint between rounds (about 16 ms; it was a 0.1 s rest until 2026-12-07): the result is shown, taps on
      // the stop button are handled and the camera has a newer frame before the next round starts.
      await nextFrame();
    }
  } catch (err) {
    if (!session.stop) {
      log("例外", err);
      console.error(err);
      menuError.textContent = `カメラを使えませんでした: ${errorText(err)}`;
      menuError.hidden = false;
    }
  } finally {
    if (live === session) stopLive();
    work.width = work.height = 0;
  }
}

liveBtn.addEventListener("click", () => {
  menuError.hidden = true;
  if (!live) void startLive();
});
liveStopBtn.addEventListener("click", stopLive);
document.addEventListener("visibilitychange", () => document.hidden && stopLive());
// iOS Safari hit-tests fixed controls against a stale offset if the page is left scrolled (e.g. after rotating).
// The home-screen app also leaves a page too short to scroll pushed up by the status bar's height after
// landscape → portrait (measured 2026-12-07 on an iPhone: scrollY 44 while scrollHeight equals clientHeight).
function undoStrayScroll(): void {
  const root = document.documentElement;
  const stray = scrollY !== 0 && root.scrollHeight <= root.clientHeight;
  if (stray) strayScrollFixes++;
  if (live || stray) scrollTo(0, 0);
}
addEventListener("resize", () => {
  undoStrayScroll();
  setTimeout(undoStrayScroll, 300);
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  fileInput.value = "";
  stopLive();
  if (!file) return;
  openResult();
  void run(file);
});

// ?src=<image URL> analyzes that image on load (for checking on a device without picking a file).
const src = params.get("src");
if (src) {
  openResult();
  fetch(src)
    .then((r) => (r.ok ? r.blob() : Promise.reject(new Error(`${r.status} ${src}`))))
    .then(run, (err) => (status.textContent = `エラー: ${err.message}`));
}
