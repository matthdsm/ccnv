"""Isolated Node VM DOM harness and HTML parser helpers for viewer integration tests."""

from __future__ import annotations

import functools
import json
import re
import shutil
import subprocess
import unittest
from collections.abc import Mapping, Sequence
from html.parser import HTMLParser
from typing import Final, Literal


class HtmlViewerCollector(HTMLParser):
    """Collect element IDs, initial attributes, and external URLs from rendered HTML."""

    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.elements_meta: dict[str, dict[str, object]] = {}
        self.external_refs: list[tuple[str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        el_id = attr_map.get("id")
        if el_id:
            self.ids.append(el_id)
            self.elements_meta[el_id] = {
                "tag": tag.upper(),
                "className": attr_map.get("class") or "",
                "style": attr_map.get("style") or "",
                "disabled": "disabled" in attr_map,
                "attrs": {k: v for k, v in attrs if v is not None},
            }
        for key, val in attrs:
            if (
                key in {"src", "href", "data", "action"}
                and val is not None
                and val.strip().lower().startswith(("http://", "https://", "//"))
            ):
                self.external_refs.append((tag, key, val))


def _extract_script_body(html: str, script_id: str) -> str:
    match = re.search(rf'<script id="{script_id}"[^>]*>(.*?)</script>', html, re.DOTALL)
    if match is None:
        raise AssertionError(f"{script_id} script tag not found in HTML")
    return match.group(1)


def extract_plot_payload(html: str) -> dict[str, object]:
    """Extract and parse the embedded ``ccnv-data`` JSON object from viewer HTML."""
    loaded = json.loads(
        _extract_script_body(html, "ccnv-data"),
        parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(tok)),
    )
    if not isinstance(loaded, dict):
        raise TypeError("ccnv-data JSON payload is not an object")
    return loaded


def extract_plotly_bundle_b64(html: str) -> str:
    """Extract the base64-encoded gzipped Plotly bundle from viewer HTML."""
    return _extract_script_body(html, "plotly-bundle-gz").strip()


@functools.lru_cache(maxsize=1)
def _probe_node_capabilities() -> tuple[str | None, bool]:
    node_bin = shutil.which("node")
    if node_bin is None:
        return None, False
    js = "process.exit(typeof DecompressionStream==='function'&&typeof Blob==='function'&&typeof Response==='function'?0:1)"
    proc = subprocess.run([node_bin, "-e", js], check=False, capture_output=True)
    return node_bin, proc.returncode == 0


def require_node_binary(
    case: unittest.TestCase, *, require_web_streams: bool = False
) -> str:
    """Return the ``node`` executable path or skip the test cleanly."""
    node_bin, has_streams = _probe_node_capabilities()
    if node_bin is None:
        case.skipTest("node executable is not available")
    if require_web_streams and not has_streams:
        case.skipTest("node runtime lacks DecompressionStream/Blob/Response globals")
    return node_bin


_NODE_VIEWER_HARNESS: Final[str] = """
const fs = require("fs"), vm = require("vm"), realSetTimeout = global.setTimeout;
const input = JSON.parse(fs.readFileSync(0, "utf8")), unhandled = [];
process.on("unhandledRejection", err => unhandled.push(String(err)));
const parseAttrs = raw => {
  const attrs = {}, dataset = {}, re = /([A-Za-z0-9_:-]+)(?:="([^"]*)")?/g;
  for (let m; (m = re.exec(raw)) !== null; ) {
    const k = m[1], v = m[2] === undefined ? "" : m[2];
    attrs[k] = v;
    if (k.startsWith("data-")) dataset[k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase())] = v;
  }
  return { attrs, dataset };
};
const mkClassList = el => ({
  contains: c => el.className.split(/\\s+/).filter(Boolean).includes(c),
  add(c) { if (!this.contains(c)) el.className = (el.className + " " + c).trim(); },
  remove(c) { el.className = el.className.split(/\\s+/).filter(x => x && x !== c).join(" "); },
  toggle(c, f) { const on = f !== undefined ? Boolean(f) : !this.contains(c); if (on) this.add(c); else this.remove(c); return on; }
});
const parseStyle = raw => Object.fromEntries(String(raw || "").split(";").map(p => p.split(":")).filter(a => a.length >= 2).map(([k, ...v]) => [k.trim(), v.join(":").trim()]));
const matchesSel = (n, s) => {
  if (!n || n.nodeType !== 1) return false;
  if (s === "[data-sort]") return "data-sort" in n.attrs;
  if (s === "tr[data-seg-idx]") return n.tagName === "TR" && "data-seg-idx" in n.attrs;
  const m = /^button\\[data-sort-btn="([^"]+)"\\]$/.exec(s);
  return Boolean(m && n.tagName === "BUTTON" && n.attrs["data-sort-btn"] === m[1]);
};
let activeElement = null;
const mkDomNode = (tagName, rawAttrs = "", parent = null) => {
  const { attrs, dataset } = parseAttrs(rawAttrs);
  const node = { nodeType: 1, tagName, parentElement: parent, attrs, dataset, className: attrs.class || "", children: [],
    focus() { activeElement = this; }, getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    closest(s) { for (let c = this; c; c = c.parentElement) if (matchesSel(c, s)) return c; return null; } };
  node.classList = mkClassList(node); node.textNode = { nodeType: 3, parentElement: node }; return node;
};
const parseTableRows = (htmlStr, parent) => {
  const rows = [], trRe = /<tr([^>]*)>([\\s\\S]*?)<\\/tr>/gi;
  for (let tm; (tm = trRe.exec(htmlStr)) !== null; ) {
    const tr = mkDomNode("TR", tm[1], parent), cellRe = /<(th|td)([^>]*)>([\\s\\S]*?)<\\/\\1>/gi;
    for (let cm; (cm = cellRe.exec(tm[2])) !== null; ) {
      const cell = mkDomNode(cm[1].toUpperCase(), cm[2], tr), childRe = /<(span|button)([^>]*)>([\\s\\S]*?)<\\/\\1>/gi;
      for (let km; (km = childRe.exec(cm[3])) !== null; ) cell.children.push(mkDomNode(km[1].toUpperCase(), km[2], cell));
      tr.children.push(cell);
    }
    rows.push(tr);
  }
  return rows;
};
const elements = new Map(), downloads = [], appendedScripts = [], removedScripts = [], revokeDelays = [], calls = [], relayouts = [], restyles = [];
let resizeCalls = 0, lastBlobText = "", pendingRevoke = false;
const findDesc = (rows, sel) => {
  for (const r of rows) { if (matchesSel(r, sel)) return r; for (const c of r.children) { if (matchesSel(c, sel)) return c; for (const k of c.children) if (matchesSel(k, sel)) return k; } }
  return null;
};
const mkEl = (id, meta = {}) => {
  let rawHtml = "";
  const el = { id, nodeType: 1, tagName: meta.tag || "DIV", value: "", textContent: "", className: meta.className || "", style: parseStyle(meta.style), disabled: Boolean(meta.disabled),
    clientWidth: 1000, clientHeight: 500, removed: false, renderCount: 0, attrs: Object.assign({}, meta.attrs || {}), dataset: {}, listeners: {}, plotListeners: {}, rows: [], focus() { activeElement = this; }, blur() { if (activeElement === this) activeElement = null; },
    addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }, setAttribute(k, v) { this.attrs[k] = String(v); }, getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    querySelector(s) { return findDesc(this.rows, s); }, querySelectorAll(s) { return s === "tr[data-seg-idx]" ? this.rows.filter(r => matchesSel(r, s)) : []; },
    click() { if (this.download) downloads.push({ download: this.download, href: this.href }); for (const fn of this.listeners.click || []) fn({ target: this }); },
    remove() { this.removed = true; this.textContent = ""; if (this.tagName === "SCRIPT" && !this.id) removedScripts.push(this.tagName); if (this.id) elements.delete(this.id); },
    on(ev, fn) { (this.plotListeners[ev] ||= []).push(fn); } };
  el.classList = mkClassList(el);
  Object.defineProperty(el, "innerHTML", { get: () => rawHtml, set(v) { rawHtml = String(v); this.renderCount += 1; if (this.id === "ab-thead" || this.id === "ab-tbody") this.rows = parseTableRows(rawHtml, this); } });
  return el;
};
for (const id of input.ids) elements.set(id, mkEl(id, input.elementsMeta[id] || {}));
if (elements.has("ccnv-data")) elements.get("ccnv-data").textContent = input.payload;
if (elements.has("plotly-bundle-gz")) elements.get("plotly-bundle-gz").textContent = input.bundleB64;
const bundleRef = elements.get("plotly-bundle-gz"), panel = elements.get("aberrations-panel");
const snap = tr => tr.map(t => ({
  name: t.name || null, type: t.type, mode: t.mode || null, yaxis: t.yaxis || "y", hasClip: "cliponaxis" in t,
  markerColor: t.marker ? (t.marker.color || null) : null,
  lineColor: t.line ? (t.line.color || null) : null,
  nPts: t.x ? t.x.length : 0, xVals: t.x && t.x.length <= 16 ? Array.from(t.x) : null,
  yVals: t.y && t.y.length <= 16 ? Array.from(t.y) : null,
  textVals: Array.isArray(t.text) && t.text.length <= 16 ? Array.from(t.text) : null,
  fontColors: t.textfont && Array.isArray(t.textfont.color) && t.textfont.color.length <= 16 ? Array.from(t.textfont.color) : null,
  xCtor: t.x && t.x.constructor ? t.x.constructor.name : null
}));
const snapLay = lay => lay ? ({
  xaxisAnchor: lay.xaxis ? (lay.xaxis.anchor || "y") : null,
  yaxisDomain: lay.yaxis ? lay.yaxis.domain : null,
  yaxis2Domain: lay.yaxis2 ? lay.yaxis2.domain : null,
  yaxis3Domain: lay.yaxis3 ? lay.yaxis3.domain : null
}) : null;
const recordCall = (kind, tr, lay) => calls.push({
  kind, nTraces: tr.length, traces: snap(tr), layout: snapLay(lay), panelClassAtCall: panel ? panel.className : "",
  resizeCallsAtCall: resizeCalls, tickText: lay && lay.xaxis && lay.xaxis.ticktext ? Array.from(lay.xaxis.ticktext) : null,
  xaxisTitle: lay && lay.xaxis && lay.xaxis.title ? (typeof lay.xaxis.title === "string" ? lay.xaxis.title : lay.xaxis.title.text || null) : null,
  tickVals: lay && lay.xaxis && lay.xaxis.tickvals ? Array.from(lay.xaxis.tickvals) : null,
  tickAngle: lay && lay.xaxis && lay.xaxis.tickangle !== undefined ? lay.xaxis.tickangle : null,
  yaxisRange: lay && lay.yaxis && lay.yaxis.range ? Array.from(lay.yaxis.range) : null,
  bgShapeYRefs: lay && Array.isArray(lay.shapes) ? lay.shapes.filter(s => s.fillcolor === "#f8fafc").map(s => s.yref) : []
});
class MockBlob {
  constructor(parts, opts) {
    this.buf = Buffer.concat(parts.map(p => Buffer.isBuffer(p) ? p : (ArrayBuffer.isView(p) ? Buffer.from(p.buffer, p.byteOffset, p.byteLength) : Buffer.from(String(p)))));
    if (opts && opts.type && opts.type.includes("tab-separated-values")) lastBlobText = this.buf.toString("utf8");
  }
  stream() { return new Blob([this.buf]).stream(); }
}
const syncMockFullLayout = el => {
  if (!el || !el.layout || !el.layout.xaxis) return;
  const rng = el.layout.xaxis.range || [0, 1];
  const xLen = Math.max(1, el.clientWidth - 75);
  const fl = { xaxis: { range: Array.from(rng), _offset: 55, _length: xLen, p2d: px => rng[0] + (px / xLen) * (rng[1] - rng[0]) } };
  if (el.layout.yaxis2) {
    const dom = el.layout.yaxis2.domain || [0.92, 1];
    const h = Math.max(1, el.clientHeight - 67);
    fl.yaxis2 = { _offset: 12 + (1 - dom[1]) * h, _length: (dom[1] - dom[0]) * h };
  }
  el._fullLayout = fl;
  el.getBoundingClientRect = () => ({ left: 0, top: 0, width: el.clientWidth, height: el.clientHeight });
};
const mockPlotly = {
  newPlot(el, tr, lay) { if (input.newPlotBehavior === "throw") throw new Error("sync WebGL context failure"); if (input.newPlotBehavior === "reject") return Promise.reject(new Error("WebGL context unavailable <script>")); el.layout = lay; syncMockFullLayout(el); recordCall("newPlot", tr, lay); return Promise.resolve(el); },
  react(el, tr, lay) { el.layout = lay; syncMockFullLayout(el); recordCall("react", tr, lay); if (input.reactBehavior === "reject") return Promise.reject(new Error("react WebGL lost")); return Promise.resolve(el); },
  relayout(el, upd) { relayouts.push(upd); if (el && el.layout && el.layout.xaxis && upd["xaxis.range"]) { el.layout.xaxis.range = upd["xaxis.range"]; syncMockFullLayout(el); } return Promise.resolve(el); },
  restyle(_el, upd, indices) { restyles.push({ upd, indices }); return Promise.resolve(_el); },
  Plots: { resize() { resizeCalls += 1; } }
};
const syncOmitWS = input.mode === "sync" && Boolean(input.omitSyncWebStreams);
const winListeners = {};
const bodyEl = mkEl("body", { tag: "BODY" });
bodyEl.appendChild = el => el;
bodyEl.removeChild = el => el;
const ctx = { Buffer, Uint8Array, Uint16Array, Uint32Array, Int8Array, Float32Array, Float64Array, Math, Number, String, Boolean, Array, Map, Set, Object, JSON, RegExp, Promise, Error, parseFloat, parseInt, isNaN, isFinite,
  innerHeight: 900,
  addEventListener(ev, fn) { (winListeners[ev] ||= []).push(fn); },
  removeEventListener(ev, fn) { const arr = winListeners[ev]; if (!arr) return; const i = arr.indexOf(fn); if (i >= 0) arr.splice(i, 1); },
  Response: syncOmitWS ? undefined : (input.mode === "async" ? Response : (typeof Response !== "undefined" ? Response : undefined)), Blob: input.mode === "async" ? Blob : MockBlob,
  DecompressionStream: (input.disableDS || syncOmitWS) ? undefined : (input.mode === "async" ? DecompressionStream : (typeof DecompressionStream !== "undefined" ? DecompressionStream : undefined)),
  URL: { createObjectURL: () => { pendingRevoke = true; return "blob:ccnv-tsv"; }, revokeObjectURL: () => { if (pendingRevoke) { revokeDelays.push(0); pendingRevoke = false; } } },
  atob: s => Buffer.from(s, "base64").toString("binary"), setTimeout: (fn, ms) => { if (pendingRevoke) { revokeDelays.push(Number(ms || 0)); pendingRevoke = false; } fn(); return 1; }, clearTimeout: () => {},
  __recordCall: (k, p, extra) => { if (k === "relayout") relayouts.push(p); else if (k === "restyle") restyles.push({ upd: p, indices: extra }); else recordCall(k, p, extra || null); },
  document: { get activeElement() { return activeElement; }, getElementById: id => elements.get(id) || null, querySelector: sel => sel === ".bar" ? { getBoundingClientRect: () => ({ height: Number(input.toolbarHeight || 48) }) } : null, createElement: tag => mkEl("", { tag: String(tag).toUpperCase() }), body: bodyEl, head: { appendChild: el => { appendedScripts.push(el.tagName); if (el.tagName === "SCRIPT" && el.textContent) vm.runInContext(el.textContent, ctx); return el; } } } };
if (input.mode === "sync") ctx.Plotly = mockPlotly;
ctx.window = ctx; ctx.globalThis = ctx; vm.createContext(ctx); vm.runInContext(input.script, ctx);
if (input.preMountZ !== null) elements.get("z-input").value = String(input.preMountZ);
if (input.preMountR !== null) elements.get("r-input").value = String(input.preMountR);
for (const act of input.preMountActions || []) { if (act.kind === "click_id") elements.get(act.id)?.click(); }
(async () => {
  await Promise.resolve();
  if (input.mode === "async") {
    const plotWait = elements.get("plot"), deadline = Date.now() + 5000;
    while (calls.length === 0 && !(plotWait && plotWait.innerHTML.includes('class="err"')) && unhandled.length === 0) {
      if (Date.now() >= deadline) throw new Error("Viewer async bootstrap timed out before mount or error state");
      await new Promise(r => realSetTimeout(r, 5));
    }
  }
  for (const act of input.actions || []) {
    if (act.kind === "set_z" || act.kind === "set_r" || act.kind === "set_ymin" || act.kind === "set_ymax") {
      const idMap = { set_z: "z-input", set_r: "r-input", set_ymin: "ymin-input", set_ymax: "ymax-input" };
      const el = elements.get(idMap[act.kind]);
      el.value = String(act.value);
      for (const fn of el.listeners.input || []) fn({});
    }
    else if (act.kind === "reset_y") { elements.get("y-reset-btn")?.click(); }
    else if (act.kind === "drag_ab_resize") {
      const hEl = elements.get("ab-resize-handle"), pEl = elements.get("aberrations-panel");
      if (hEl && pEl) {
        pEl.clientHeight = Number(act.startHeight || 240);
        const y0 = Number(act.startY || 500), y1 = Number(act.endY || 350);
        for (const fn of hEl.listeners.mousedown || []) fn({ button: 0, clientY: y0, preventDefault() {} });
        for (const fn of [...(winListeners.mousemove || [])]) fn({ clientY: y1 });
        const endEv = act.endWithBlur ? "blur" : "mouseup";
        for (const fn of [...(winListeners[endEv] || [])]) fn({ clientY: y1 });
      }
    }
    else if (act.kind === "focus_id") { activeElement = elements.get(act.id) || null; }
    else if (act.kind === "blur") { activeElement = null; }
    else if (act.kind === "click_id") { elements.get(act.id)?.click(); }
    else if (act.kind === "keydown_id") { const el = elements.get(act.id); if (el) { for (const fn of el.listeners.keydown || []) fn({ key: act.key, preventDefault() {} }); } }
    else if (act.kind === "sort") { const th = (elements.get("ab-thead").rows[0]?.children || []).find(c => c.dataset.sort === act.key); if (!th) throw new Error("Missing th[data-sort=" + act.key + "]"); const btn = th.children.find(k => k.tagName === "BUTTON"); if (act.targetKind === "button") { if (!btn) throw new Error("Missing sort button in th[data-sort=" + act.key + "]"); btn.focus(); } const tgt = act.targetKind === "button" ? btn : (act.targetKind === "text" ? th.textNode : th); for (const fn of elements.get("ab-thead").listeners.click || []) fn({ target: tgt }); }
    else if (act.kind === "click_row") { const tr = elements.get("ab-tbody").rows.find(r => r.dataset.segIdx === String(act.segIdx)); if (!tr) throw new Error("Missing tr[data-seg-idx=" + act.segIdx + "]"); const cell = tr.children[0] || tr, btn = cell.children.find(k => k.tagName === "BUTTON"), span = tr.children.map(c => c.children[0]).find(Boolean) || cell; if (act.targetKind === "region_btn" && !btn) throw new Error("Missing button.ab-region-btn in Region cell"); const tgt = act.targetKind === "region_btn" ? btn : (act.targetKind === "text" ? span.textNode : (act.targetKind === "span" ? span : (act.targetKind === "td" ? cell : tr))); for (const fn of elements.get("ab-tbody").listeners.click || []) fn({ target: tgt }); }
    else if (act.kind === "search") { elements.get("coord-input").value = String(act.query); for (const fn of elements.get("search-form").listeners.submit || []) fn({}); }
    else if (act.kind === "reset") { elements.get("reset-btn").click(); }
    else if (act.kind === "relayout_ev") {
      const pEl = elements.get("plot");
      if (pEl && pEl.layout && pEl.layout.xaxis && act.ev) {
        if (Array.isArray(act.ev["xaxis.range"])) {
          pEl.layout.xaxis.range = act.ev["xaxis.range"];
          syncMockFullLayout(pEl);
        } else if (act.ev["xaxis.range[0]"] !== undefined || act.ev["xaxis.range[1]"] !== undefined) {
          const prev = Array.from(pEl._fullLayout?.xaxis?.range || pEl.layout.xaxis.range || [0, 1]);
          pEl.layout.xaxis.range = [
            act.ev["xaxis.range[0]"] !== undefined ? Number(act.ev["xaxis.range[0]"]) : prev[0],
            act.ev["xaxis.range[1]"] !== undefined ? Number(act.ev["xaxis.range[1]"]) : prev[1]
          ];
          syncMockFullLayout(pEl);
        } else if (act.ev["xaxis.autorange"] && Array.isArray(act.autorangeRange)) {
          pEl.layout.xaxis.range = act.autorangeRange;
          syncMockFullLayout(pEl);
        }
      }
      for (const fn of pEl?.plotListeners?.plotly_relayout || []) fn(act.ev);
    }
    else if (act.kind === "plotly_click") {
      const pEl = elements.get("plot");
      for (const fn of pEl?.plotListeners?.plotly_click || []) fn(act.ev);
    }
    else if (act.kind === "band_hover" || act.kind === "band_click" || act.kind === "band_drag") {
      const pEl = elements.get("plot"), fl = pEl && pEl._fullLayout;
      if (fl && fl.xaxis && fl.yaxis2) {
        const rng = fl.xaxis.range, gx = Number(act.gx);
        const cx = fl.xaxis._offset + ((gx - rng[0]) / (rng[1] - rng[0])) * fl.xaxis._length;
        const cy = fl.yaxis2._offset + 0.5 * fl.yaxis2._length;
        const target = act.modebar ? { closest: sel => sel.includes("modebar") ? {} : null } : null;
        if (act.kind === "band_hover") {
          for (const fn of pEl.listeners.mousemove || []) fn({ clientX: cx, clientY: cy, target });
        } else {
          const dx = act.kind === "band_drag" ? Number(act.dx || 25) : 0;
          for (const fn of pEl.listeners.mousedown || []) fn({ clientX: cx, clientY: cy, target });
          for (const fn of pEl.listeners.click || []) fn({ clientX: cx + dx, clientY: cy, target });
        }
      }
    }
    else if (act.kind === "set_plot_width") { const pEl = elements.get("plot"); if (pEl) { if (act.width !== undefined) pEl.clientWidth = Number(act.width); if (act.height !== undefined) pEl.clientHeight = Number(act.height); syncMockFullLayout(pEl); } }
    else if (act.kind === "unhandled_reject") { Promise.reject(new Error("synthetic unhandled rejection")); }
    else if (act.kind === "handled_reject") { Promise.reject(new Error("synthetic handled rejection")).catch(() => {}); }
    await Promise.resolve();
  }
  await new Promise(r => realSetTimeout(r, 0)); await new Promise(r => setImmediate(r));
  const tbody = elements.get("ab-tbody"), badge = elements.get("prenatal-badge"), plotEl = elements.get("plot"), errEl = elements.get("search-err"), tipEl = elements.get("bin-tooltip"), thCells = elements.get("ab-thead")?.rows[0]?.children || [];
  process.stdout.write(JSON.stringify({
    calls, relayouts, restyles, resizeCalls, downloads, tsvText: lastBlobText, revokeDelays, unhandled, appendedScripts, removedScripts,
    bundleRemoved: bundleRef ? Boolean(bundleRef.removed || bundleRef.textContent === "") : false, plotHtml: plotEl ? plotEl.innerHTML : "", plotClassName: plotEl ? plotEl.className : "", bodyClassName: bodyEl.className, errText: errEl ? errEl.textContent : "",
    coordInputValue: elements.get("coord-input")?.value ?? "", yMinValue: elements.get("ymin-input")?.value ?? "", yMaxValue: elements.get("ymax-input")?.value ?? "", yMinClassName: elements.get("ymin-input")?.className ?? "", yMaxClassName: elements.get("ymax-input")?.className ?? "",
    tooltipHtml: tipEl ? tipEl.innerHTML : "", tooltipDisplay: tipEl ? (tipEl.style.display || "") : "",
    badgeDisplay: badge ? (badge.style.display || "") : "", badgeHtml: badge ? (badge.innerHTML || "") : "", tickText: calls.length > 0 ? calls[0].tickText : null, panelClass: panel ? panel.className : "", panelHeight: panel ? (panel.style.height || "") : "",
    toggleText: elements.get("ab-toggle-btn")?.textContent || "", toggleExpanded: elements.get("ab-toggle-btn")?.getAttribute("aria-expanded") ?? null,
    customBadgeDisplay: elements.get("ab-custom-badge")?.style.display || "", exportDisabled: elements.has("ab-export-btn") ? Boolean(elements.get("ab-export-btn").disabled) : null,
    theadHtml: elements.get("ab-thead")?.innerHTML || "", tbodyHtml: tbody ? tbody.innerHTML : "", tbodyRenderCount: tbody ? tbody.renderCount : 0,
    thAriaSorts: Object.fromEntries(thCells.map(c => [c.dataset.sort, c.getAttribute("aria-sort")])), focusedSortBtn: activeElement?.attrs?.["data-sort-btn"] || null,
    disabledIds: ["coord-input", "go-btn", "reset-btn", "ymin-input", "ymax-input", "y-reset-btn", "z-input", "r-input"].filter(id => Boolean(elements.get(id)?.disabled)),
    rowSegIndices: tbody ? tbody.rows.filter(r => r.dataset.segIdx !== undefined).map(r => Number(r.dataset.segIdx)) : [],
    activeRowSegIndices: tbody ? tbody.rows.filter(r => r.classList.contains("ab-row-active")).map(r => Number(r.dataset.segIdx)) : [],
    filterAllText: elements.get("ab-filter-all")?.textContent || "", filterGainText: elements.get("ab-filter-gain")?.textContent || "",
    filterLossText: elements.get("ab-filter-loss")?.textContent || "", filterDiscDisplay: elements.get("ab-filter-disc")?.style.display || "", filterDiscText: elements.get("ab-filter-disc")?.textContent || ""
  }));
})();
"""


def run_viewer_in_node(
    case: unittest.TestCase,
    html: str,
    *,
    mode: Literal["sync", "async"] = "sync",
    actions: Sequence[Mapping[str, object]] = (),
    pre_mount_actions: Sequence[Mapping[str, object]] = (),
    search: str | None = None,
    bundle_override_b64: str | None = None,
    disable_decompression_stream: bool = False,
    omit_sync_web_streams: bool = False,
    newplot_behavior: Literal["resolve", "reject", "throw"] = "resolve",
    react_behavior: Literal["resolve", "reject"] = "resolve",
    pre_mount_z: str | None = None,
    pre_mount_r: str | None = None,
) -> dict[str, object]:
    """Execute the embedded viewer script inside an isolated Node ``vm`` DOM harness."""
    node_bin = require_node_binary(case, require_web_streams=(mode == "async"))
    script_matches = re.findall(r"<script>(.*?)</script>", html, re.DOTALL)
    if not script_matches:
        raise AssertionError("Expected inline viewer script in HTML")
    act_list = list(actions)
    if search is not None:
        act_list.append({"kind": "search", "query": search})
    bundle_b64 = (
        bundle_override_b64
        if bundle_override_b64 is not None
        else (extract_plotly_bundle_b64(html) if mode == "async" else "")
    )
    collector = HtmlViewerCollector()
    collector.feed(html)
    payload_json = _extract_script_body(html, "ccnv-data")
    proc = subprocess.run(
        [node_bin, "-e", _NODE_VIEWER_HARNESS],
        input=json.dumps(
            {
                "mode": mode,
                "ids": collector.ids,
                "elementsMeta": collector.elements_meta,
                "payload": payload_json,
                "bundleB64": bundle_b64,
                "script": script_matches[-1],
                "actions": act_list,
                "preMountActions": list(pre_mount_actions),
                "disableDS": disable_decompression_stream,
                "omitSyncWebStreams": omit_sync_web_streams,
                "newPlotBehavior": newplot_behavior,
                "reactBehavior": react_behavior,
                "preMountZ": pre_mount_z,
                "preMountR": pre_mount_r,
            }
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    loaded = json.loads(proc.stdout)
    if not isinstance(loaded, dict):
        raise TypeError("Expected JSON object from Node viewer harness")
    return loaded
