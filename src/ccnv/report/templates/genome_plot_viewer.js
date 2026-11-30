const D = JSON.parse(document.getElementById("ccnv-data").textContent);
const b64 = (s, T) => {
  if (!s) return new T(0);
  const bin = atob(s);
  const u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new T(u8.buffer);
};
const binC = b64(D.bins.c, Uint16Array);
const binS = b64(D.bins.s, Uint32Array);
const binE = b64(D.bins.e, Uint32Array);
const binR = b64(D.bins.r, Float32Array);
const binZ = b64(D.bins.z, Float32Array);
const N = D.n_bins;

const offsets = new Float64Array(D.contigs.length);
let totalLen = 0;
const contigMap = new Map();
const stripChr = s => String(s).toLowerCase().replace(/^chr/, "");
const escRe = s => String(s).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
for (let i = 0; i < D.contigs.length; i++) {
  offsets[i] = totalLen;
  totalLen += D.lengths[i];
  const low = D.contigs[i].toLowerCase();
  if (!contigMap.has(low)) contigMap.set(low, i);
}
for (let i = 0; i < D.contigs.length; i++) {
  const norm = stripChr(D.contigs[i]);
  if (!contigMap.has(norm)) contigMap.set(norm, i);
}
if (totalLen <= 0) totalLen = 1;

const Y_LIM = 2.5;
const clampY = v => Math.max(-Y_LIM, Math.min(Y_LIM, v));

const binX = new Float64Array(N);
const binY = new Float32Array(N);
for (let i = 0; i < N; i++) {
  const ci = binC[i];
  binX[i] = offsets[ci] + 0.5 * (binS[i] + binE[i]);
  binY[i] = clampY(binR[i]);
}

const escHtml = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
const formatBinHover = i => `${escHtml(D.contigs[binC[i]])}:${binS[i].toLocaleString()}-${binE[i].toLocaleString()}<br>Log2R: ${binR[i].toFixed(3)} | Z: ${binZ[i].toFixed(2)}`;

const zInput = document.getElementById("z-input");
const rInput = document.getElementById("r-input");
zInput.value = D.z_thresh;
rInput.value = D.r_thresh;
const readThresholdInputs = () => {
  const rawZ = zInput ? parseFloat(zInput.value) : NaN, rawR = rInput ? parseFloat(rInput.value) : NaN;
  return [Number.isFinite(rawZ) ? Math.max(0, rawZ) : D.z_thresh, Number.isFinite(rawR) ? Math.max(0, rawR) : D.r_thresh];
};

const isPrenatal = Boolean(D.prenatal);
const badgeEl = document.getElementById("prenatal-badge");
const discLegend = document.getElementById("disc-legend");
if (D.prenatal && badgeEl) {
  const p = D.prenatal;
  badgeEl.className = p.is_aneuploid ? "badge badge-alert" : (p.low_ff_warning ? "badge badge-warn" : "badge");
  const fmtPct = v => v !== null && v !== undefined ? `${(v * 100).toFixed(1)}%` : "N/A";
  const sexStr = p.gestation === "twin" && p.fetal_sexes ? escHtml(`Twins (${p.fetal_sexes.join("/")})`) : escHtml(p.fetal_sex);
  const twinFfHtml = p.gestation === "twin" && p.fetal_sexes && p.male_ff !== null && p.male_ff !== undefined && p.female_ff !== null && p.female_ff !== undefined
    ? `<span>|</span><span><strong>Twin FF (M/F):</strong> ${(p.male_ff * 100).toFixed(1)}% / ${(p.female_ff * 100).toFixed(1)}%</span>` : "";
  badgeEl.innerHTML = `<span><strong>Fetal Sex:</strong> ${sexStr}</span><span>|</span><span><strong>Active FF:</strong> ${fmtPct(p.active_ff)} (${escHtml(p.active_ff_source)})</span>` +
    `${twinFfHtml}<span>|</span><span><strong>FF (Y/A/X/Size):</strong> ${fmtPct(p.ffy)} / ${fmtPct(p.ffa)} / ${fmtPct(p.ffx)} / ${fmtPct(p.ff_size)}</span><span>|</span><span><strong>SCA:</strong> ${escHtml(p.sca_call)}</span>`;
  badgeEl.style.display = "inline-flex";
  if (discLegend) discLegend.style.display = "inline";
}

const classify = (r, z, zT, rT) => {
  if (!Number.isFinite(r)) return 0;
  if (z === null || Number.isNaN(z)) return (zT > 0 || Math.abs(r) < rT) ? 0 : (r > 0 ? 1 : (r < 0 ? -1 : 0));
  if (Math.abs(z) >= zT && Math.abs(r) >= rT) return r > 0 && z >= 0 ? 1 : (r < 0 && z <= 0 ? -1 : 0);
  return 0;
};

const hasCyto = Boolean(D.cytobands && D.cytobands.length > 0);
const contigPrefixRe = D.contigs.map(c => {
  const prefix = String(c).replace(/^chr/i, "");
  return [prefix, new RegExp(`^(?:chr)?${escRe(prefix)}(?=[pq])`, "i")];
});

const cytoByContig = new Map();
if (hasCyto) {
  for (let i = 0; i < D.cytobands.length; i++) {
    const [ci, s, e, name, stain] = D.cytobands[i];
    const [prefix, bandRe] = contigPrefixRe[ci];
    const stripped = String(name).replace(bandRe, ""), shortLow = stripped.toLowerCase();
    let arr = cytoByContig.get(ci);
    if (!arr) { arr = []; cytoByContig.set(ci, arr); }
    arr.push({ ci, s, e, name, stain, stripped, shortLow, fullLow: prefix.toLowerCase() + shortLow });
  }
  for (const arr of cytoByContig.values()) arr.sort((a, b) => a.s - b.s);
}

const resolveCytoSpan = (ci, s, e) => {
  const bands = cytoByContig.get(ci);
  if (!bands || bands.length === 0) return "\u2014";
  let first = null, last = null;
  for (let i = 0; i < bands.length; i++) {
    const b = bands[i];
    if (b.e > s && b.s < e && b.name) { if (first === null) first = b; last = b; }
  }
  if (!first) return "\u2014";
  const pFirst = `${contigPrefixRe[ci][0]}${first.stripped}`;
  return first.shortLow === last.shortLow ? pFirst : `${pFirst}-${last.stripped}`;
};

const { hasGenes, resolveSegmentGenes, findGeneRange, buildGeneTraces, syncGeneLabelsForRange } =
  initGeneTrack({ D, b64, offsets, escHtml, stripChr, contigMap, onError: err => reportInitError(err) });
const geneAxisName = hasCyto ? "y3" : "y2";
let geneLabelTraceIdx = -1;

const parseSegZ = rawZ => (
  rawZ === "+Inf" || rawZ === "Inf" ? Infinity : (rawZ === "-Inf" ? -Infinity : (typeof rawZ === "number" ? rawZ : null))
);
const SEGMENTS = D.segments.map((seg, idx) => {
  const [ci, s, e, r, rawZ, bc] = seg;
  const z = parseSegZ(rawZ);
  const rawOrig = D.segment_calls[idx], origCall = rawOrig === "gain" || rawOrig === "loss" ? rawOrig : null;
  const rawCn = D.segment_cns[idx] !== undefined ? D.segment_cns[idx] : null;
  const rawQv = D.segment_qvals[idx], qval = rawQv !== null && rawQv !== undefined ? Number(rawQv) : null;
  return {
    idx, ci, s, e, size: e - s, x0: offsets[ci] + s, x1: offsets[ci] + e, r, z, bc,
    cyto: hasCyto ? resolveCytoSpan(ci, s, e) : "", genes: hasGenes ? resolveSegmentGenes(ci, s, e) : [],
    origCall, rawCn, qval,
    rawDisc: isPrenatal && Boolean(seg[6]), impliedFF: isPrenatal ? seg[7] : null,
    expR: isPrenatal ? seg[8] : null, discReason: isPrenatal ? seg[9] : null,
    fragShortRatio: isPrenatal ? seg[10] : null, fragLLR: isPrenatal ? seg[11] : null,
    originCall: isPrenatal ? seg[12] : null,
    mosaicFrac: isPrenatal && D.segment_mosaic_fracs ? D.segment_mosaic_fracs[idx] : null
  };
});

const isDefaultThresholds = (zT, rT) => Math.abs(zT - D.z_thresh) < 1e-9 && Math.abs(rT - D.r_thresh) < 1e-9;

const evaluateSegmentState = (seg, zT, rT, useInitialCalls) => {
  let activeCall = null;
  if (useInitialCalls) activeCall = seg.origCall;
  else {
    const cls = classify(seg.r, seg.z, zT, rT);
    const cand = cls === 1 ? "gain" : (cls === -1 ? "loss" : null);
    if (cand !== null) {
      if (seg.origCall !== null) activeCall = cand;
      else if (!(zT >= D.z_thresh && rT >= D.r_thresh) && seg.qval !== null && seg.qval <= 0.05) activeCall = cand;
    }
  }
  let isDisc = false;
  if (seg.rawDisc) {
    if (useInitialCalls || activeCall !== null) isDisc = true;
    else if (seg.origCall === null) {
      isDisc = (zT <= D.z_thresh && rT <= D.r_thresh)
        || (seg.z !== null && !Number.isNaN(seg.z) && Math.abs(seg.z) >= zT && Math.abs(seg.r) >= rT);
    }
  }
  return { activeCall, isDisc };
};

const stainColor = {
  gneg: "#ffffff", gpos25: "#d9d9d9", gpos33: "#bfbfbf", gpos50: "#969696", gpos66: "#737373",
  gpos75: "#525252", gpos100: "#1e293b", acen: "#dc2626", gvar: "#cbd5e1", stalk: "#94a3b8"
};

const baseShapes = [], tickVals = [], tickText = [];
for (let i = 0; i < D.contigs.length; i++) {
  const x0 = offsets[i], x1 = x0 + D.lengths[i];
  tickVals.push(0.5 * (x0 + x1));
  tickText.push(escHtml(D.contigs[i]));
  if (i % 2 === 1) {
    baseShapes.push({ type: "rect", xref: "x", yref: "y", x0, x1, y0: -2.5, y1: 2.5, fillcolor: "#f8fafc", line: { width: 0 }, layer: "below" });
    if (hasGenes) baseShapes.push({ type: "rect", xref: "x", yref: geneAxisName, x0, x1, y0: 0, y1: 1, fillcolor: "#f8fafc", line: { width: 0 }, layer: "below" });
  }
  if (i > 0) baseShapes.push({ type: "line", xref: "x", yref: "paper", x0, x1: x0, y0: 0, y1: 1, line: { color: "#e2e8f0", width: 1 }, layer: "below" });
}
if (hasGenes) baseShapes.push({ type: "line", xref: "x", yref: geneAxisName, x0: 0, x1: totalLen, y0: 1, y1: 1, line: { color: "#e2e8f0", width: 1 }, layer: "below" });

const effFF = D.prenatal ? (D.prenatal.effective_ff ?? D.prenatal.active_ff) : 0;
if (typeof effFF === "number" && effFF > 0 && D.contigs.length > 0) {
  const posRef = Math.log2(1 + 0.5 * effFF), negRef = Math.log2(Math.max(1e-4, 1 - 0.5 * effFF)), dipSpans = [];
  for (let i = 0; i < D.contigs.length; i++) {
    if (String(D.contigs[i]).replace(/^chr/i, "").toUpperCase() === "Y") continue;
    const sx0 = offsets[i], sx1 = sx0 + D.lengths[i];
    if (dipSpans.length > 0 && dipSpans[dipSpans.length - 1][1] === sx0) dipSpans[dipSpans.length - 1][1] = sx1;
    else dipSpans.push([sx0, sx1]);
  }
  for (const [sx0, sx1] of dipSpans) {
    for (const yVal of [posRef, negRef]) {
      baseShapes.push({ type: "line", xref: "x", yref: "y", x0: sx0, x1: sx1, y0: yVal, y1: yVal, line: { color: "#9333ea", width: 1.5, dash: "dash" }, layer: "below" });
    }
  }
}

const cytoX = [], cytoY = [], cytoText = [];
if (hasCyto) {
  for (const [ci, s, e, name, stain] of D.cytobands) {
    const x0 = offsets[ci] + s, x1 = offsets[ci] + e;
    baseShapes.push({
      type: "rect", xref: "x", yref: "y2", x0, x1, y0: 0.15, y1: 0.85,
      fillcolor: stainColor[stain] || "#e2e8f0", line: { color: "#64748b", width: 0.5 }, layer: "above"
    });
    cytoX.push(0.5 * (x0 + x1)); cytoY.push(0.5);
    cytoText.push(`${escHtml(D.contigs[ci])}${escHtml(name)} (${s.toLocaleString()}-${e.toLocaleString()}, ${escHtml(stain)})`);
  }
}

const mkScatter = (name, x, y, color, size, op) => ({
  type: "scattergl", mode: "markers", name, x, y, hoverinfo: "none",
  marker: { color, size, opacity: op }, showlegend: false
});
const mkLines = (name, x, y, text, color, width) => ({
  type: "scattergl", mode: "lines", name, x, y, text, hoverinfo: "text",
  line: { color, width }, showlegend: false
});

const clsBuf = new Int8Array(N);
let binTraceIdx = [new Uint32Array(0), new Uint32Array(0), new Uint32Array(0)];

const buildTraces = (zT, rT, xRange = [0, totalLen]) => {
  let n0 = 0, n1 = 0, nNeg = 0;
  for (let i = 0; i < N; i++) {
    const c = classify(binR[i], binZ[i], zT, rT);
    clsBuf[i] = c;
    if (c === 1) n1++; else if (c === -1) nNeg++; else n0++;
  }

  const x0Arr = new Float64Array(n0), y0Arr = new Float32Array(n0), i0Arr = new Uint32Array(n0);
  const x1Arr = new Float64Array(n1), y1Arr = new Float32Array(n1), i1Arr = new Uint32Array(n1);
  const xNegArr = new Float64Array(nNeg), yNegArr = new Float32Array(nNeg), iNegArr = new Uint32Array(nNeg);

  let p0 = 0, p1 = 0, pNeg = 0;
  for (let i = 0; i < N; i++) {
    const c = clsBuf[i];
    if (c === 1) { x1Arr[p1] = binX[i]; y1Arr[p1] = binY[i]; i1Arr[p1] = i; p1++; }
    else if (c === -1) { xNegArr[pNeg] = binX[i]; yNegArr[pNeg] = binY[i]; iNegArr[pNeg] = i; pNeg++; }
    else { x0Arr[p0] = binX[i]; y0Arr[p0] = binY[i]; i0Arr[p0] = i; p0++; }
  }
  binTraceIdx = [i0Arr, i1Arr, iNegArr];

  const segBuckets = {
    neutral: { x: [], y: [], t: [] }, gain: { x: [], y: [], t: [] },
    loss: { x: [], y: [], t: [] }, disc: { x: [], y: [], t: [] }
  };
  const pushSeg = (b, x0, x1, y, h) => { b.x.push(x0, x1, null); b.y.push(y, y, null); b.t.push(h, h, ""); };
  const activeSegByContig = new Map();

  const useInitialCalls = isDefaultThresholds(zT, rT);
  for (let idx = 0; idx < SEGMENTS.length; idx++) {
    const seg = SEGMENTS[idx];
    const { ci, s, e, r, z, bc, x0, x1, genes, impliedFF, expR, discReason, fragShortRatio, fragLLR, originCall } = seg;
    const { activeCall, isDisc } = evaluateSegmentState(seg, zT, rT, useInitialCalls);
    if (hasGenes && (activeCall !== null || isDisc)) {
      let cSegs = activeSegByContig.get(ci);
      if (!cSegs) { cSegs = []; activeSegByContig.set(ci, cSegs); }
      cSegs.push({ s, e, activeCall, isDisc });
    }
    const yClip = clampY(r);
    const zDisp = z === null || Number.isNaN(z) ? "N/A" : (Number.isFinite(z) ? z.toFixed(2) : (z > 0 ? "+Inf" : "-Inf"));
    let h = `${escHtml(D.contigs[ci])}:${s.toLocaleString()}-${e.toLocaleString()} (${bc} bins)<br>Segment Log2R: ${r.toFixed(3)} | Z: ${zDisp}`;
    if (hasGenes && genes.length > 0) {
      const gPrev = genes.slice(0, 6).map(escHtml).join(", ");
      h += `<br>Genes (${genes.length}): ${gPrev}${genes.length > 6 ? ` (+${genes.length - 6})` : ""}`;
    }
    const fragParts = [];
    if (fragShortRatio !== null && fragShortRatio !== undefined) fragParts.push(`Short Frag: ${(Number(fragShortRatio) * 100).toFixed(1)}%`);
    if (fragLLR !== null && fragLLR !== undefined) fragParts.push(`LLR_size: ${Number(fragLLR).toFixed(2)}`);
    if (fragParts.length > 0 || originCall) {
      h += `<br>${fragParts.join(" | ")}${originCall ? (fragParts.length > 0 ? ` (${escHtml(originCall)})` : `Origin: ${escHtml(originCall)}`) : ""}`;
    }
    if (isDisc) {
      h += `<br>Discordant: ${escHtml(discReason || "YES")}`;
      if (expR !== null && expR !== undefined) h += ` | Expected: ${Number(expR).toFixed(3)}`;
      if (impliedFF !== null && impliedFF !== undefined) h += ` | Implied FF: ${(Number(impliedFF) * 100).toFixed(1)}%`;
      pushSeg(segBuckets.disc, x0, x1, yClip, h);
    } else if (activeCall === "gain") pushSeg(segBuckets.gain, x0, x1, yClip, h);
    else if (activeCall === "loss") pushSeg(segBuckets.loss, x0, x1, yClip, h);
    else pushSeg(segBuckets.neutral, x0, x1, yClip, h);
  }

  const traces = [
    mkScatter("Bins (Neutral)", x0Arr, y0Arr, "#94a3b8", 3.5, 0.7),
    mkScatter("Bins (Gain)", x1Arr, y1Arr, "#e11d48", 4.5, 0.85),
    mkScatter("Bins (Loss)", xNegArr, yNegArr, "#16a34a", 4.5, 0.85),
    mkLines("Segments (Neutral)", segBuckets.neutral.x, segBuckets.neutral.y, segBuckets.neutral.t, "#1e293b", 2.2),
    mkLines("Segments (Gain)", segBuckets.gain.x, segBuckets.gain.y, segBuckets.gain.t, "#c43c39", 3),
    mkLines("Segments (Loss)", segBuckets.loss.x, segBuckets.loss.y, segBuckets.loss.t, "#3c8c5a", 3),
    {
      type: "scattergl", mode: "lines+markers", name: "Segments (Discordant)",
      x: segBuckets.disc.x, y: segBuckets.disc.y, text: segBuckets.disc.t, hoverinfo: "text",
      line: { color: "#9333ea", width: 6.0 }, marker: { symbol: "diamond", size: 7, color: "#9333ea" },
      showlegend: false
    }
  ];
  if (hasCyto) {
    traces.push({
      type: "scatter", mode: "markers", yaxis: "y2", x: cytoX, y: cytoY,
      text: cytoText, hoverinfo: "text", marker: { size: 8, opacity: 0 }, showlegend: false
    });
  }
  if (hasGenes) {
    const gTraces = buildGeneTraces(activeSegByContig, xRange, geneAxisName, plotEl);
    for (let k = 0; k < gTraces.length; k++) traces.push(gTraces[k]);
    geneLabelTraceIdx = traces.length - 1;
  }
  return traces;
};

const yDomain = hasCyto && hasGenes ? [0.25, 0.91] : (hasCyto ? [0, 0.90] : (hasGenes ? [0.25, 1] : [0, 1]));
const layout = {
  margin: { l: 55, r: 20, t: 12, b: 55 },
  dragmode: "pan",
  hovermode: "closest",
  shapes: baseShapes,
  xaxis: {
    range: [0, totalLen], tickvals: tickVals, ticktext: tickText, tickangle: 45,
    anchor: hasGenes ? geneAxisName : "y",
    zeroline: false, showgrid: false, title: { text: "Chromosome / Genomic Position", standoff: 10 }
  },
  yaxis: {
    domain: yDomain, range: [-Y_LIM, Y_LIM], fixedrange: true,
    title: "Log2 Ratio", zeroline: true, zerolinecolor: "#64748b", gridcolor: "#f1f5f9"
  }
};
if (hasCyto) {
  layout.yaxis2 = {
    domain: hasGenes ? [0.93, 1] : [0.92, 1], range: [0, 1], fixedrange: true, showticklabels: false,
    showgrid: false, zeroline: false, title: { text: "Band", font: { size: 10 } }
  };
}
if (hasGenes) {
  layout[hasCyto ? "yaxis3" : "yaxis2"] = {
    domain: [0, 0.22], range: [0, 1], fixedrange: true, showticklabels: false,
    showgrid: false, zeroline: false, title: { text: "Genes", font: { size: 10 } }
  };
}

const plotEl = document.getElementById("plot");
const tooltipEl = document.getElementById("bin-tooltip");
const errEl = document.getElementById("search-err");
const config = { responsive: true, scrollZoom: true, displaylogo: false };

let plotMounted = false;
const currentXRange = () => plotEl?._fullLayout?.xaxis?.range || plotEl?.layout?.xaxis?.range || layout.xaxis.range || [0, totalLen];
const syncGenes = r => {
  if (hasGenes && plotMounted && geneLabelTraceIdx >= 0) syncGeneLabelsForRange(plotEl, r, geneLabelTraceIdx);
};
const resizePlot = () => {
  if (typeof Plotly !== "undefined" && Plotly.Plots && typeof Plotly.Plots.resize === "function") {
    Promise.resolve(Plotly.Plots.resize(plotEl)).then(() => syncGenes(currentXRange())).catch(reportInitError);
  }
};
const zoomToSegment = (x0, x1) => {
  if (typeof Plotly !== "undefined") {
    if (errEl) errEl.textContent = "";
    layout.xaxis.range = [x0, x1];
    Plotly.relayout(plotEl, { "xaxis.range": [x0, x1] });
    syncGenes([x0, x1]);
  }
};

const { updateAberrationsTable } = initAberrationsTable({
  D, SEGMENTS, offsets, hasCyto, hasGenes, isPrenatal, escHtml, isDefaultThresholds,
  evaluateSegmentState, isPlotMounted: () => plotMounted, resizePlot, zoomToSegment
});

updateAberrationsTable(D.z_thresh, D.r_thresh, true);

const attachHoverHandlers = () => {
  if (!plotEl || typeof plotEl.on !== "function") return;
  plotEl.on("plotly_hover", ev => {
    const pt = ev && ev.points && ev.points[0];
    if (!pt || pt.curveNumber > 2) {
      tooltipEl.style.display = "none";
      return;
    }
    const idxArr = binTraceIdx[pt.curveNumber];
    const pointIdx = pt.pointNumber !== undefined ? pt.pointNumber : pt.pointIndex;
    if (!idxArr || pointIdx === undefined || pointIdx < 0 || pointIdx >= idxArr.length) {
      tooltipEl.style.display = "none";
      return;
    }
    tooltipEl.innerHTML = formatBinHover(idxArr[pointIdx]);
    if (ev.event) {
      tooltipEl.style.left = `${ev.event.clientX + 12}px`;
      tooltipEl.style.top = `${ev.event.clientY + 12}px`;
    }
    tooltipEl.style.display = "block";
  });
  plotEl.on("plotly_unhover", () => {
    tooltipEl.style.display = "none";
  });
  plotEl.on("plotly_relayout", ev => {
    if (!hasGenes || !ev) return;
    let nx0 = null, nx1 = null;
    if (Array.isArray(ev["xaxis.range"])) [nx0, nx1] = ev["xaxis.range"];
    else if (ev["xaxis.range[0]"] !== undefined && ev["xaxis.range[1]"] !== undefined) {
      nx0 = Number(ev["xaxis.range[0]"]); nx1 = Number(ev["xaxis.range[1]"]);
    } else if (ev["xaxis.autorange"]) { nx0 = 0; nx1 = totalLen; }
    else if (ev.autosize || ev.width !== undefined || ev.height !== undefined) [nx0, nx1] = currentXRange();
    if (nx0 !== null && nx1 !== null) { layout.xaxis.range = [nx0, nx1]; syncGenes([nx0, nx1]); }
  });
};

const renderPlotError = detail => {
  plotMounted = false;
  for (const id of ["coord-input", "go-btn", "reset-btn"]) {
    const ctrl = document.getElementById(id);
    if (ctrl) ctrl.disabled = true;
  }
  if (!plotEl) return;
  plotEl.innerHTML = `<div class="err" style="padding:18px 20px">Failed to initialize interactive Plotly viewer (aberrations table and TSV export remain active): ${escHtml(detail)}</div>`;
};
const reportInitError = err => {
  renderPlotError(err && err.message ? err.message : String(err));
};

const updateThresholds = () => {
  const [zT, rT] = readThresholdInputs();
  tooltipEl.style.display = "none";
  updateAberrationsTable(zT, rT, false);
  if (plotMounted) {
    const curRange = plotEl?._fullLayout?.xaxis?.range || plotEl?.layout?.xaxis?.range || [0, totalLen];
    layout.xaxis.range = curRange;
    Promise.resolve(Plotly.react(plotEl, buildTraces(zT, rT, curRange), layout, config)).catch(reportInitError);
  }
};

let thresholdTimer = null;
const scheduleThresholdUpdate = () => {
  if (thresholdTimer !== null) clearTimeout(thresholdTimer);
  thresholdTimer = setTimeout(() => {
    thresholdTimer = null;
    updateThresholds();
  }, 100);
};
if (zInput) zInput.addEventListener("input", scheduleThresholdUpdate);
if (rInput) rInput.addEventListener("input", scheduleThresholdUpdate);

const findCytoSpanRange = qRaw => {
  const normColon = qRaw.replace(/^([^:\s]+):\s*(?=[pq])/i, "$1");
  const qLow = stripChr(normColon);
  for (let ci = 0; ci < D.contigs.length; ci++) {
    const bands = cytoByContig.get(ci);
    if (!bands) continue;
    let minS = Infinity, maxE = -1;
    for (let i = 0; i < bands.length; i++) {
      const b = bands[i];
      if (b.fullLow.startsWith(qLow) || b.shortLow === qLow) {
        if (b.s < minS) minS = b.s;
        if (b.e > maxE) maxE = b.e;
      }
    }
    if (maxE >= 0) return [offsets[ci] + minS, offsets[ci] + maxE];
  }
  const hyphIdx = normColon.lastIndexOf("-");
  if (hyphIdx > 0) {
    const qA = stripChr(normColon.slice(0, hyphIdx).trim());
    const qB = stripChr(normColon.slice(hyphIdx + 1).trim());
    if (!qA || !qB) return null;
    for (let ci = 0; ci < D.contigs.length; ci++) {
      const bands = cytoByContig.get(ci);
      if (!bands) continue;
      let minA = Infinity, maxA = -1, minB = Infinity, maxB = -1;
      for (let i = 0; i < bands.length; i++) {
        const b = bands[i];
        if (b.fullLow.startsWith(qA) || b.shortLow === qA) {
          if (b.s < minA) minA = b.s;
          if (b.e > maxA) maxA = b.e;
        }
        if (b.fullLow.startsWith(qB) || (/^[pq]/i.test(qB) && b.shortLow.startsWith(qB))) {
          if (b.s < minB) minB = b.s;
          if (b.e > maxB) maxB = b.e;
        }
      }
      if (maxA >= 0 && maxB >= 0) {
        return [offsets[ci] + Math.min(minA, minB), offsets[ci] + Math.max(maxA, maxB)];
      }
    }
  }
  return null;
};

const mountPlot = () => {
  const [initZ, initR] = readThresholdInputs();
  if (!isDefaultThresholds(initZ, initR)) {
    updateAberrationsTable(initZ, initR, true);
  }

  const parseBp = s => {
    const m = s.replace(/,/g, "").trim().toLowerCase().match(/^(\d+(?:\.\d+)?)(k|kb|m|mb)?$/);
    if (!m) return NaN;
    const v = parseFloat(m[1]), u = m[2] || "";
    return u.startsWith("k") ? v * 1e3 : (u.startsWith("m") ? v * 1e6 : v);
  };

  const zoomRange = (x0, x1) => {
    errEl.textContent = "";
    layout.xaxis.range = [x0, x1];
    Plotly.relayout(plotEl, { "xaxis.range": [x0, x1] });
    syncGenes([x0, x1]);
  };

  document.getElementById("search-form").addEventListener("submit", () => {
    const q = document.getElementById("coord-input").value.trim();
    if (!q) {
      zoomRange(0, totalLen);
      return;
    }
    const regionMatch = q.match(/^([^:\s]+)(?:[:\s]+([^-\s]+)(?:[-\s]+(\S+))?)?$/);
    if (regionMatch) {
      const cKey = regionMatch[1].toLowerCase();
      const ci = contigMap.has(cKey) ? contigMap.get(cKey) : contigMap.get(stripChr(cKey));
      if (ci !== undefined) {
        const cStart = offsets[ci], cLen = D.lengths[ci];
        if (!regionMatch[2]) {
          zoomRange(cStart, cStart + cLen);
          return;
        }
        const s = parseBp(regionMatch[2]);
        const e = regionMatch[3] ? parseBp(regionMatch[3]) : s + 100000;
        if (!Number.isNaN(s) && !Number.isNaN(e) && e > s) {
          zoomRange(cStart + Math.max(0, s), cStart + Math.min(cLen, e));
          return;
        }
      }
    }
    if (hasCyto) {
      const spanRange = findCytoSpanRange(q);
      if (spanRange) { zoomRange(spanRange[0], spanRange[1]); return; }
    }
    if (hasGenes) {
      const geneRange = findGeneRange(q);
      if (geneRange) { zoomRange(geneRange[0], geneRange[1]); return; }
    }
    errEl.textContent = "Region not found";
  });

  document.getElementById("reset-btn").addEventListener("click", () => {
    document.getElementById("coord-input").value = "";
    layout.xaxis.range = [0, totalLen];
    Plotly.relayout(plotEl, { "xaxis.range": [0, totalLen] });
    syncGenes([0, totalLen]);
    errEl.textContent = "";
  });

  return Plotly.newPlot(plotEl, buildTraces(initZ, initR, [0, totalLen]), layout, config).then(res => {
    plotMounted = true;
    attachHoverHandlers();
    return res;
  });
};

if (typeof Plotly !== "undefined") {
  try {
    Promise.resolve(mountPlot()).catch(reportInitError);
  } catch (err) {
    reportInitError(err);
  }
} else if (typeof DecompressionStream === "undefined") {
  renderPlotError("browser does not support DecompressionStream('gzip'); open in Chrome 80+, Edge 80+, Safari 16.4+, or Firefox 113+.");
} else {
  (async () => {
    const gzEl = document.getElementById("plotly-bundle-gz");
    const gzB64 = gzEl ? gzEl.textContent.trim() : "";
    if (gzEl) gzEl.remove();
    if (!gzB64) throw new Error("missing embedded Plotly bundle");
    const gzBytes = b64(gzB64, Uint8Array);
    const jsText = await new Response(
      new Blob([gzBytes]).stream().pipeThrough(new DecompressionStream("gzip"))
    ).text();
    const scriptEl = document.createElement("script");
    scriptEl.textContent = jsText;
    document.head.appendChild(scriptEl);
    scriptEl.remove();
    if (typeof Plotly === "undefined") {
      throw new Error("Plotly global was not registered after script evaluation");
    }
    await mountPlot();
  })().catch(reportInitError);
}
