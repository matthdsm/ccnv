const GENE_LABEL_MAX_SPAN = 250000000;

const initGeneTrack = ({ D, b64, offsets, escHtml, stripChr, contigMap, onError }) => {
  const noopTrack = {
    hasGenes: false,
    resolveSegmentGenes: () => [],
    findGeneRange: () => null,
    buildGeneTraces: () => [],
    syncGeneLabelsForRange: () => {}
  };
  const raw = D.genes || null;
  const nRaw = raw && raw.n ? Number(raw.n) : 0;
  if (!raw || !(nRaw > 0)) return noopTrack;

  const gC = b64(raw.c, Uint16Array);
  const gS = b64(raw.s, Uint32Array);
  const gE = b64(raw.e, Uint32Array);
  const gSt = String(raw.st || "");
  const gNames = String(raw.names || "").split("\n");
  const count = Math.min(nRaw, gC.length, gS.length, gE.length, gNames.length);
  if (count <= 0) return noopTrack;

  const LANE_Y = [0.72, 0.50, 0.28, 0.06];
  const STATE_COLOR = {
    neutral: "#334155",
    gain: "#c43c39",
    loss: "#3c8c5a",
    disc: "#9333ea"
  };
  const LABEL_COLOR = {
    neutral: "#1e293b",
    gain: "#be123c",
    loss: "#15803d",
    disc: "#7e22ce"
  };

  const genesByContig = new Map();
  for (let i = 0; i < count; i++) {
    const ci = gC[i];
    if (ci >= D.contigs.length) continue;
    const s = gS[i], e = gE[i];
    if (e <= s) continue;
    const rawName = gNames[i] || "";
    if (!rawName) continue;
    const st = gSt[i] === "+" || gSt[i] === "-" ? gSt[i] : ".";
    let arr = genesByContig.get(ci);
    if (!arr) { arr = []; genesByContig.set(ci, arr); }
    arr.push({ ci, s, e, name: rawName, st });
  }

  const allGenes = [];
  const prefixMaxEndByContig = new Map();
  const geneByLower = new Map();
  const geneByContigLower = new Map();

  for (let ci = 0; ci < D.contigs.length; ci++) {
    const arr = genesByContig.get(ci);
    if (!arr || arr.length === 0) continue;
    arr.sort((a, b) => (a.s - b.s) || (a.e - b.e) || a.name.localeCompare(b.name));
    const laneEnds = [-Infinity, -Infinity, -Infinity, -Infinity];
    const prefMax = new Float64Array(arr.length);
    let curMaxE = -1;
    for (let i = 0; i < arr.length; i++) {
      const item = arr[i];
      if (item.e > curMaxE) curMaxE = item.e;
      prefMax[i] = curMaxE;
      let lane = -1;
      for (let l = 0; l < 4; l++) {
        if (item.s >= laneEnds[l]) { lane = l; break; }
      }
      if (lane < 0) {
        lane = 0;
        for (let l = 1; l < 4; l++) {
          if (laneEnds[l] < laneEnds[lane]) lane = l;
        }
      }
      const padBp = Math.max(50000, Math.round((item.e - item.s) * 0.2));
      laneEnds[lane] = item.e + padBp;
      const x0 = offsets[ci] + item.s;
      const x1 = offsets[ci] + item.e;
      const xMid = 0.5 * (x0 + x1);
      const safeLabel = escHtml(item.name);
      const dispLabel = item.st === "+"
        ? `${safeLabel} \u25b8`
        : (item.st === "-" ? `\u25c2 ${safeLabel}` : safeLabel);
      const stInfo = item.st === "+" || item.st === "-" ? `strand ${item.st}` : "unstranded";
      const hoverHtml = `<b>${safeLabel}</b> (${stInfo})<br>${escHtml(D.contigs[ci])}:${item.s.toLocaleString()}-${item.e.toLocaleString()}`;
      const rec = {
        idx: allGenes.length,
        ci,
        s: item.s,
        e: item.e,
        x0,
        x1,
        xMid,
        lane,
        y: LANE_Y[lane],
        name: item.name,
        st: item.st,
        dispLabel,
        rawLabelLen: item.name.length + (item.st === "." ? 0 : 2),
        hoverHtml,
        state: "neutral"
      };
      arr[i] = rec;
      allGenes.push(rec);
      const low = item.name.toLowerCase();
      if (!geneByLower.has(low)) geneByLower.set(low, rec);
      const cKey = `${ci}:${low}`;
      if (!geneByContigLower.has(cKey)) geneByContigLower.set(cKey, rec);
    }
    prefixMaxEndByContig.set(ci, prefMax);
  }

  if (allGenes.length === 0) return noopTrack;

  const resolveSegmentGenes = (ci, s, e) => {
    const arr = genesByContig.get(ci);
    const prefMax = prefixMaxEndByContig.get(ci);
    if (!arr || !prefMax || arr.length === 0) return [];
    let lo = 0, hi = prefMax.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (prefMax[mid] <= s) lo = mid + 1;
      else hi = mid;
    }
    const out = [];
    for (let i = lo; i < arr.length; i++) {
      const g = arr[i];
      if (g.s >= e) break;
      if (g.e > s) out.push(g.name);
    }
    return out;
  };

  const findGeneRange = qRaw => {
    const cleaned = String(qRaw || "").replace(/^[\u25c2\s]+|[\u25b8\s]+$/g, "").trim();
    if (!cleaned) return null;
    let hit = null;
    const colonIdx = cleaned.indexOf(":");
    if (colonIdx > 0) {
      const cPart = cleaned.slice(0, colonIdx).trim().toLowerCase();
      const symLow = cleaned.slice(colonIdx + 1).trim().toLowerCase();
      const ci = contigMap.has(cPart) ? contigMap.get(cPart) : contigMap.get(stripChr(cPart));
      if (ci !== undefined && symLow) hit = geneByContigLower.get(`${ci}:${symLow}`) || null;
    } else {
      hit = geneByLower.get(cleaned.toLowerCase()) || null;
    }
    if (!hit) return null;
    const pad = Math.max(Math.round((hit.e - hit.s) * 0.5), 100000);
    return [
      offsets[hit.ci] + Math.max(0, hit.s - pad),
      offsets[hit.ci] + Math.min(D.lengths[hit.ci], hit.e + pad)
    ];
  };

  const computeGeneLabels = (xRange, plotWidthPx) => {
    const xLo = Number(xRange[0]), xHi = Number(xRange[1]);
    const span = xHi - xLo;
    if (!(span > 0 && span <= GENE_LABEL_MAX_SPAN)) {
      return { x: [], y: [], text: [], colors: [], active: false };
    }
    const pxPerBp = Math.max(Number(plotWidthPx) || 1000, 600) / span;
    const visible = [];
    for (let i = 0; i < allGenes.length; i++) {
      const g = allGenes[i];
      if (g.x1 >= xLo && g.x0 <= xHi) visible.push(g);
    }
    if (visible.length === 0) {
      return { x: [], y: [], text: [], colors: [], active: true };
    }
    const reserved = [[], [], [], []];
    const accepted = [];
    const tryPlace = g => {
      const halfW = (((g.rawLabelLen * 6.5) + 10) * 0.5) / pxPerBp;
      const cMin = Math.max(xLo, offsets[g.ci]);
      const cMax = Math.min(xHi, offsets[g.ci] + D.lengths[g.ci]);
      const cx = (cMax - cMin) <= 2 * halfW
        ? 0.5 * (cMin + cMax)
        : Math.max(cMin + halfW, Math.min(cMax - halfW, g.xMid));
      const a0 = cx - halfW, a1 = cx + halfW;
      const slots = reserved[g.lane];
      for (let k = 0; k < slots.length; k++) {
        if (a0 < slots[k][1] && a1 > slots[k][0]) return;
      }
      slots.push([a0, a1]);
      accepted.push({ g, cx });
    };
    for (let i = 0; i < visible.length; i++) {
      if (visible[i].state !== "neutral") tryPlace(visible[i]);
    }
    for (let i = 0; i < visible.length; i++) {
      if (visible[i].state === "neutral") tryPlace(visible[i]);
    }
    accepted.sort((a, b) => a.cx - b.cx);
    const x = [], y = [], text = [], colors = [];
    for (let i = 0; i < accepted.length; i++) {
      const { g, cx } = accepted[i];
      x.push(cx);
      y.push(g.y + 0.015);
      text.push(g.dispLabel);
      colors.push(LABEL_COLOR[g.state] || LABEL_COLOR.neutral);
    }
    return { x, y, text, colors, active: true };
  };

  let lastLabelsActive = false;
  let lastRangeX0 = NaN;
  let lastRangeX1 = NaN;

  const buildGeneTraces = (activeSegByContig, xRange, axisName, plotWidthPx) => {
    for (const segs of activeSegByContig.values()) {
      if (segs.length > 1) segs.sort((a, b) => a.s - b.s);
    }
    const buckets = {
      neutral: { x: [], y: [], t: [] },
      gain: { x: [], y: [], t: [] },
      loss: { x: [], y: [], t: [] },
      disc: { x: [], y: [], t: [] }
    };
    for (let i = 0; i < allGenes.length; i++) {
      const g = allGenes[i];
      let state = "neutral";
      const segs = activeSegByContig.get(g.ci);
      if (segs) {
        let bestOv = 0;
        for (let k = 0; k < segs.length; k++) {
          const seg = segs[k];
          if (seg.s >= g.e) break;
          if (seg.e <= g.s) continue;
          if (seg.isDisc) {
            state = "disc";
            break;
          }
          const ov = Math.min(g.e, seg.e) - Math.max(g.s, seg.s);
          if (ov > bestOv) {
            bestOv = ov;
            state = seg.activeCall;
          }
        }
      }
      g.state = state;
      const b = buckets[state];
      b.x.push(g.x0, g.xMid, g.x1, null);
      b.y.push(g.y, g.y, g.y, null);
      b.t.push(g.hoverHtml, g.hoverHtml, g.hoverHtml, "");
    }

    const mkGeneLayer = (label, key) => ({
      type: "scattergl",
      mode: "lines+markers",
      name: label,
      yaxis: axisName,
      x: buckets[key].x,
      y: buckets[key].y,
      text: buckets[key].t,
      hoverinfo: "text",
      line: { color: STATE_COLOR[key], width: 3.5 },
      marker: { color: STATE_COLOR[key], size: 3.5, opacity: 0.85 },
      showlegend: false
    });

    const lbl = computeGeneLabels(xRange, plotWidthPx);
    lastLabelsActive = lbl.active;
    lastRangeX0 = Number(xRange[0]);
    lastRangeX1 = Number(xRange[1]);

    return [
      mkGeneLayer("Genes (Neutral)", "neutral"),
      mkGeneLayer("Genes (Gain)", "gain"),
      mkGeneLayer("Genes (Loss)", "loss"),
      mkGeneLayer("Genes (Discordant)", "disc"),
      {
        type: "scatter",
        mode: "text",
        name: "Gene Labels",
        yaxis: axisName,
        x: lbl.x,
        y: lbl.y,
        text: lbl.text,
        textposition: "top center",
        textfont: { size: 10, color: lbl.colors },
        cliponaxis: true,
        hoverinfo: "skip",
        showlegend: false
      }
    ];
  };

  const syncGeneLabelsForRange = (plotEl, xRange, labelTraceIdx) => {
    if (typeof Plotly === "undefined" || typeof Plotly.restyle !== "function") return;
    const nx0 = Number(xRange[0]), nx1 = Number(xRange[1]);
    if (!Number.isFinite(nx0) || !Number.isFinite(nx1)) return;
    if (nx0 === lastRangeX0 && nx1 === lastRangeX1) return;
    const nowActive = (nx1 - nx0) > 0 && (nx1 - nx0) <= GENE_LABEL_MAX_SPAN;
    lastRangeX0 = nx0;
    lastRangeX1 = nx1;
    if (!lastLabelsActive && !nowActive) return;
    const lbl = computeGeneLabels([nx0, nx1], plotEl ? plotEl.clientWidth : 1000);
    lastLabelsActive = lbl.active;
    Promise.resolve(
      Plotly.restyle(
        plotEl,
        { x: [lbl.x], y: [lbl.y], text: [lbl.text], "textfont.color": [lbl.colors] },
        [labelTraceIdx]
      )
    ).catch(err => { if (typeof onError === "function") onError(err); });
  };

  return {
    hasGenes: true,
    resolveSegmentGenes,
    findGeneRange,
    buildGeneTraces,
    syncGeneLabelsForRange
  };
};
