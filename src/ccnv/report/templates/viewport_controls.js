const fmtInt = n => Number(n).toLocaleString("en-US");

const fmtSpanMb = (s, e) => {
  const dec = (e - s) < 50000 ? 3 : 2;
  return `${(s / 1e6).toFixed(dec)}-${(e / 1e6).toFixed(dec)} Mb`;
};

const normalizeChrom = contig => {
  const raw = String(contig || "");
  const stripped = raw.length >= 3 && raw.slice(0, 3).toLowerCase() === "chr" ? raw.slice(3) : raw;
  const up = stripped.toUpperCase();
  if (up === "X" || up === "Y" || up === "M" || up === "MT") return up;
  return stripped;
};

const stripBandPrefix = (bandName, chrom) => {
  const cleaned = String(bandName || "").trim();
  if (!cleaned || !chrom) return cleaned;
  const low = cleaned.toLowerCase(), chromLow = chrom.toLowerCase();
  for (const prefix of [`chr${chromLow}`, chromLow]) {
    if (low.startsWith(prefix) && cleaned.length > prefix.length) {
      const rest = cleaned.slice(prefix.length);
      if (/[a-z]/i.test(rest[0])) return rest;
    }
  }
  return cleaned;
};

const resolveCytoInfo = (cytoByContig, contigChroms, ci, s, e) => {
  const bands = cytoByContig.get(ci);
  if (!bands || bands.length === 0 || !(e > s)) return { span: "\u2014", first: "", last: "" };
  let first = null, last = null;
  for (let i = 0; i < bands.length; i++) {
    const b = bands[i];
    if (b.s >= e || b.e <= s || !b.stripped) continue;
    if (first === null || b.s < first.s || (b.s === first.s && b.e < first.e)) first = b;
    if (last === null || b.e > last.e || (b.e === last.e && b.s > last.s)) last = b;
  }
  if (!first) return { span: "\u2014", first: "", last: "" };
  const pFirst = `${contigChroms[ci]}${first.stripped}`;
  return { span: first.shortLow === last.shortLow ? pFirst : `${pFirst}-${last.stripped}`, first: first.stripped, last: last.stripped };
};

const formatIscnNotation = (chrom, bFirst, bLast, s, e, call, cnVal, mosaicFrac, genomeBuild, baselinePloidy = 2) => {
  if ((call !== "gain" && call !== "loss") || !(e > s) || !bFirst || !bLast) return null;
  const bandSpan = bFirst.toLowerCase() === bLast.toLowerCase() ? `${chrom}${bFirst}` : `${chrom}${bFirst}${bLast}`;
  const prefix = genomeBuild ? `seq[${genomeBuild}] ` : "seq ";
  const coords = `(${s + 1}_${e})`;
  const ploidy = Math.max(1, Math.round(Number(baselinePloidy) || 2));
  const rawM = mosaicFrac !== null && mosaicFrac !== undefined ? Number(mosaicFrac) : NaN;
  const roundedM = Number.isFinite(rawM) ? Math.round(rawM * 1e4) / 1e4 : NaN;
  const hasCn = cnVal !== null && cnVal !== undefined && Number.isFinite(cnVal);
  let suffix;
  if (Number.isFinite(roundedM) && roundedM >= 0.005 && roundedM < 0.995) {
    const baseCn = hasCn
      ? Math.max(0, Math.round(cnVal))
      : (call === "gain" ? ploidy + 1 : Math.max(0, ploidy - 1));
    const mosaicPct = Math.floor((Math.round(roundedM * 1e4) + 50) / 100);
    suffix = `x${baseCn}[${(mosaicPct / 100).toFixed(2)}]`;
  } else if (hasCn) {
    suffix = `x${Math.max(0, Math.round(cnVal))}`;
  } else {
    suffix = call === "gain" ? `x${ploidy}~${ploidy + 1}` : `x${Math.max(0, ploidy - 1)}~${ploidy}`;
  }
  return `${prefix}${bandSpan}${coords}${suffix}`;
};

const initViewportControls = ({
  D,
  offsets,
  totalLen,
  contigMap,
  stripChr,
  escHtml,
  tickVals,
  tickText,
  hasCyto,
  cytoByContig,
  hasGenes,
  findGeneRange
}) => {
  const clampXRange = xRange => {
    const raw0 = xRange ? Number(xRange[0]) : NaN;
    const raw1 = xRange ? Number(xRange[1]) : NaN;
    const x0 = Math.max(0, Math.min(totalLen, Number.isFinite(raw0) ? raw0 : 0));
    const x1 = Math.max(0, Math.min(totalLen, Number.isFinite(raw1) ? raw1 : totalLen));
    return [x0, x1];
  };

  const posAt = (xRaw, isEnd) => {
    if (D.contigs.length === 0) return { ci: 0, bp: 0 };
    const x = Math.max(0, Math.min(totalLen, Number.isFinite(Number(xRaw)) ? Number(xRaw) : 0));
    let lo = 0, hi = D.contigs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >>> 1;
      if (isEnd ? offsets[mid] < x : offsets[mid] <= x) lo = mid;
      else hi = mid - 1;
    }
    const bp = Math.max(0, Math.min(D.lengths[lo], Math.round(x - offsets[lo])));
    return { ci: lo, bp };
  };

  const computeXAxisSpec = xRange => {
    const [x0, x1] = clampXRange(xRange);
    if (D.contigs.length === 0 || !(x1 > x0)) {
      return { sig: "multi", tickvals: tickVals, ticktext: tickText, tickangle: 45, title: "Chromosome / Genomic Position" };
    }
    const p0 = posAt(x0, false), p1 = posAt(x1, true);
    if (p0.ci !== p1.ci) {
      let needsCrop = false;
      for (let ci = p0.ci; ci <= p1.ci; ci++) {
        if (tickVals[ci] < x0 || tickVals[ci] > x1) { needsCrop = true; break; }
      }
      if (!needsCrop) {
        return { sig: "multi", tickvals: tickVals, ticktext: tickText, tickangle: 45, title: "Chromosome / Genomic Position" };
      }
      const mVals = [], mText = [];
      for (let ci = p0.ci; ci <= p1.ci; ci++) {
        const v0 = Math.max(x0, offsets[ci]);
        const v1 = Math.min(x1, offsets[ci] + D.lengths[ci]);
        if (v1 > v0) {
          mVals.push(0.5 * (v0 + v1));
          mText.push(tickText[ci]);
        }
      }
      return {
        sig: `multi:${p0.ci}:${p1.ci}:${Math.round(mVals[0] || 0)}:${Math.round(mVals[mVals.length - 1] || 0)}`,
        tickvals: mVals.length > 0 ? mVals : tickVals,
        ticktext: mText.length > 0 ? mText : tickText,
        tickangle: 45,
        title: "Chromosome / Genomic Position"
      };
    }
    const ci = p0.ci;
    const loMb = (x0 - offsets[ci]) / 1e6, hiMb = (x1 - offsets[ci]) / 1e6, spanMb = hiMb - loMb;
    const rawStep = Math.max(spanMb / 8, 1e-6);
    const exp = Math.floor(Math.log10(rawStep));
    const pow10 = Math.pow(10, exp);
    const norm = rawStep / pow10;
    const [mult, extraDec] = norm <= 1.2
      ? [1, 0]
      : (norm <= 2.2 ? [2, 0] : (norm <= 3.5 ? [2.5, 1] : (norm <= 7 ? [5, 0] : [10, 0])));
    const stepMb = mult * pow10;
    const decimals = Math.max(0, Math.min(6, (mult === 10 ? -(exp + 1) : -exp) + extraDec));
    const vals = [], labels = [];
    const firstIdx = Math.ceil((loMb - 1e-9 * stepMb) / stepMb);
    const lastIdx = Math.floor((hiMb + 1e-9 * stepMb) / stepMb);
    for (let k = firstIdx; k <= lastIdx && vals.length < 24; k++) {
      const mb = k * stepMb;
      const disp = Math.abs(mb) < 1e-12 ? 0 : mb;
      vals.push(offsets[ci] + mb * 1e6);
      labels.push(`${disp.toFixed(decimals)} Mb`);
    }
    if (vals.length === 0) {
      const midMb = 0.5 * (loMb + hiMb);
      vals.push(offsets[ci] + midMb * 1e6);
      labels.push(`${midMb.toFixed(Math.min(6, Math.max(2, decimals)))} Mb`);
    }
    return {
      sig: `single:${ci}:${vals[0]}:${vals[vals.length - 1]}:${vals.length}:${decimals}`,
      tickvals: vals,
      ticktext: labels,
      tickangle: 0,
      title: `${escHtml(D.contigs[ci])} Position (Mb)`
    };
  };

  const formatViewportCoord = xRange => {
    if (D.contigs.length === 0) return "";
    const [x0, x1] = clampXRange(xRange);
    if (!(x1 > x0) || (x0 <= 1 && x1 >= totalLen - 1)) return "";
    const p0 = posAt(x0, false), p1 = posAt(x1, true);
    if (p0.ci === p1.ci) {
      let bp0 = p0.bp, bp1 = p1.bp;
      if (bp1 <= bp0) {
        if (bp0 < D.lengths[p0.ci]) bp1 = bp0 + 1;
        else if (bp0 > 0) bp0 = bp1 - 1;
      }
      return `${D.contigs[p0.ci]}:${fmtInt(bp0)}-${fmtInt(bp1)}`;
    }
    let bp0 = p0.bp, bp1 = p1.bp;
    if (offsets[p1.ci] + bp1 <= offsets[p0.ci] + bp0) {
      bp0 = Math.max(0, Math.min(D.lengths[p0.ci], Math.floor(x0 - offsets[p0.ci])));
      bp1 = Math.max(0, Math.min(D.lengths[p1.ci], Math.ceil(x1 - offsets[p1.ci])));
    }
    return `${D.contigs[p0.ci]}:${fmtInt(bp0)}-${D.contigs[p1.ci]}:${fmtInt(bp1)}`;
  };

  const findBandAtX = gx => {
    if (!hasCyto || !Number.isFinite(gx) || gx < 0 || gx > totalLen) return null;
    const { ci, bp } = posAt(gx, false);
    const bands = cytoByContig.get(ci);
    if (!bands || bands.length === 0) return null;
    let hit = null;
    for (let i = 0; i < bands.length; i++) {
      const b = bands[i];
      if (b.s > bp) break;
      if (bp < b.e || (i === bands.length - 1 && bp === b.e)) hit = b;
    }
    return hit;
  };

  const bandFromClientXY = (plotEl, clientX, clientY) => {
    if (!hasCyto || !plotEl || !plotEl._fullLayout || typeof plotEl.getBoundingClientRect !== "function") return null;
    const xAx = plotEl._fullLayout.xaxis, y2Ax = plotEl._fullLayout.yaxis2;
    if (!xAx || !y2Ax || typeof xAx.p2d !== "function") return null;
    const rect = plotEl.getBoundingClientRect();
    const relX = clientX - rect.left, relY = clientY - rect.top;
    if (relY < y2Ax._offset || relY > y2Ax._offset + y2Ax._length) return null;
    if (relX < xAx._offset || relX > xAx._offset + xAx._length) return null;
    return findBandAtX(xAx.p2d(relX - xAx._offset));
  };

  const formatCytoHover = b => (
    `<b>${escHtml(D.contigs[b.ci])}${escHtml(b.stripped || b.name)}</b> (${escHtml(b.stain)})<br>` +
    `${fmtInt(b.s)}-${fmtInt(b.e)} (${fmtSpanMb(b.s, b.e)})<br>` +
    `<span style="color:#94a3b8">Click to zoom</span>`
  );

  const findCytoSpanRange = qRaw => {
    const normColon = qRaw.replace(/^([^:\s]+):\s*(?=[pq])/i, "$1");
    const qLow = stripChr(normColon);
    if (!qLow) return null;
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

  const parseBp = s => {
    const raw = String(s || "").trim().toLowerCase();
    const m = raw.match(/^([\d,]+(?:\.\d+)?)(k|kb|m|mb|bp)?$/);
    if (!m) return NaN;
    const numStr = m[1], u = m[2] || "";
    if (numStr.includes(",") && !/^\d{1,3}(?:,\d{3})+(?:\.\d+)?$/.test(numStr)) return NaN;
    if ((!u || u === "bp") && numStr.includes(".")) return NaN;
    const v = parseFloat(numStr.replace(/,/g, ""));
    return u.startsWith("k") ? v * 1e3 : (u.startsWith("m") ? v * 1e6 : v);
  };

  const resolveContig = raw => {
    const k = String(raw).toLowerCase();
    return contigMap.has(k) ? contigMap.get(k) : contigMap.get(stripChr(k));
  };

  const parseSearchQuery = qRaw => {
    const q = String(qRaw || "").trim();
    if (!q) return [0, totalLen];
    const crossMatch = q.match(/^([^:\s]+)[ \t]*:[ \t]*([^-\s]+)[ \t]*-[ \t]*([^:\s]+)[ \t]*:[ \t]*(\S+)$/);
    if (crossMatch) {
      const ciA = resolveContig(crossMatch[1]), ciB = resolveContig(crossMatch[3]);
      const pA = parseBp(crossMatch[2]), pB = parseBp(crossMatch[4]);
      if (ciA !== undefined && ciB !== undefined && !Number.isNaN(pA) && !Number.isNaN(pB)) {
        const gA = offsets[ciA] + Math.max(0, Math.min(D.lengths[ciA], pA));
        const gB = offsets[ciB] + Math.max(0, Math.min(D.lengths[ciB], pB));
        if (gB > gA) return [gA, gB];
      }
    }
    const regionMatch = q.match(/^([^:\s]+)(?:(?:[ \t]*:[ \t]*|[ \t]+)([^-\s]+)(?:(?:[ \t]*-[ \t]*|[ \t]+)(\S+))?)?$/);
    if (regionMatch) {
      const ci = resolveContig(regionMatch[1]);
      if (ci !== undefined) {
        const cStart = offsets[ci], cLen = D.lengths[ci];
        if (!regionMatch[2]) return [cStart, cStart + cLen];
        const s = parseBp(regionMatch[2]);
        const e = regionMatch[3] ? parseBp(regionMatch[3]) : s + 100000;
        if (!Number.isNaN(s) && !Number.isNaN(e) && e > s) {
          const cs = Math.max(0, Math.min(cLen, s)), ce = Math.max(0, Math.min(cLen, e));
          if (ce > cs) return [cStart + cs, cStart + ce];
        }
      }
    }
    if (hasCyto) {
      const spanRange = findCytoSpanRange(q);
      if (spanRange) return spanRange;
    }
    if (hasGenes) {
      const geneRange = findGeneRange(q);
      if (geneRange) return geneRange;
    }
    return null;
  };

  const attachCytobandInteractions = ({
    plotEl,
    tooltip,
    isPlotMounted,
    currentXRange,
    applyViewport
  }) => {
    if (!hasCyto || !plotEl || typeof plotEl.addEventListener !== "function") return;
    const inModebar = ev => Boolean(
      ev && ev.target && typeof ev.target.closest === "function" && ev.target.closest(".modebar-container, .modebar")
    );
    const zoomToCytoband = band => {
      if (!band) return;
      const pad = Math.round(0.1 * (band.e - band.s));
      const x0 = offsets[band.ci] + Math.max(0, band.s - pad);
      const x1 = offsets[band.ci] + Math.min(D.lengths[band.ci], band.e + pad);
      if (!(x1 > x0)) return;
      const cur = currentXRange();
      if (Math.abs(Number(cur[0]) - x0) < 0.5 && Math.abs(Number(cur[1]) - x1) < 0.5) return;
      tooltip.hide("cyto");
      applyViewport(x0, x1, true);
    };
    let downX = NaN, downY = NaN;
    plotEl.addEventListener("mousedown", ev => {
      if (inModebar(ev)) { downX = NaN; downY = NaN; return; }
      downX = ev.clientX;
      downY = ev.clientY;
    });
    plotEl.addEventListener("click", ev => {
      if (!isPlotMounted() || inModebar(ev)) return;
      const moved = Number.isFinite(downX) && Math.hypot(ev.clientX - downX, ev.clientY - downY) > 4;
      downX = NaN;
      downY = NaN;
      if (moved) return;
      const band = bandFromClientXY(plotEl, ev.clientX, ev.clientY);
      if (band) zoomToCytoband(band);
    });
    plotEl.addEventListener("mousemove", ev => {
      if (!isPlotMounted()) return;
      if (inModebar(ev)) {
        plotEl.classList.remove("cyto-hover");
        tooltip.hide("cyto");
        return;
      }
      const band = bandFromClientXY(plotEl, ev.clientX, ev.clientY);
      plotEl.classList.toggle("cyto-hover", Boolean(band));
      if (band) tooltip.show("cyto", formatCytoHover(band), ev.clientX, ev.clientY);
      else tooltip.hide("cyto");
    });
    plotEl.addEventListener("mouseleave", () => {
      plotEl.classList.remove("cyto-hover");
      tooltip.hide("cyto");
    });
  };

  const extractRelayoutXRange = (ev, currentXRange) => {
    if (!ev) return null;
    if (Array.isArray(ev["xaxis.range"])) return [Number(ev["xaxis.range"][0]), Number(ev["xaxis.range"][1])];
    if (ev["xaxis.range[0]"] !== undefined || ev["xaxis.range[1]"] !== undefined) {
      const cur = currentXRange();
      const r0 = ev["xaxis.range[0]"] !== undefined ? Number(ev["xaxis.range[0]"]) : Number(cur[0]);
      const r1 = ev["xaxis.range[1]"] !== undefined ? Number(ev["xaxis.range[1]"]) : Number(cur[1]);
      return [r0, r1];
    }
    if (ev["xaxis.autorange"] || ev.autosize || ev.width !== undefined || ev.height !== undefined) {
      const cur = currentXRange();
      return [Number(cur[0]), Number(cur[1])];
    }
    return null;
  };

  return {
    computeXAxisSpec,
    formatViewportCoord,
    parseSearchQuery,
    attachCytobandInteractions,
    extractRelayoutXRange
  };
};
