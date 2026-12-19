const initAberrationsTable = ({
  D,
  SEGMENTS,
  offsets,
  hasCyto,
  hasGenes,
  isPrenatal,
  escHtml,
  fmtInt,
  formatIscnNotation,
  isDefaultThresholds,
  evaluateSegmentState,
  isPlotMounted,
  resizePlot,
  zoomToSegment
}) => {
  const fmtSize = bp => (
    bp >= 1e6
      ? `${(bp / 1e6).toFixed(2)} Mb`
      : (bp >= 1e3 ? `${(bp / 1e3).toFixed(1)} kb` : `${bp} bp`)
  );
  const fmtQval = q => {
    if (q === null || q === undefined || !Number.isFinite(q)) return "\u2014";
    if (q <= 0) return "<1e-300";
    return q < 1e-3 ? q.toExponential(2) : q.toFixed(4);
  };
  const fmtZCell = z => (
    z === null || Number.isNaN(z)
      ? "\u2014"
      : (Number.isFinite(z) ? z.toFixed(2) : (z > 0 ? "+Inf" : "-Inf"))
  );
  const cleanTsv = v => {
    const s = String(v === null || v === undefined ? "" : v).replace(/[\t\r\n]+/g, " ");
    return /^[\s"'\u00a0\u200b\ufeff]*[=+\-@]/.test(s) ? `'${s}` : s;
  };
  const eventElement = ev => {
    const t = ev ? ev.target : null;
    if (!t) return null;
    return t.nodeType === 3 ? t.parentElement : t;
  };

  const abPanel = document.getElementById("aberrations-panel");
  const abResizeHandle = document.getElementById("ab-resize-handle");
  const abToggleBtn = document.getElementById("ab-toggle-btn");
  const abCustomBadge = document.getElementById("ab-custom-badge");
  const abFilterAll = document.getElementById("ab-filter-all");
  const abFilterGain = document.getElementById("ab-filter-gain");
  const abFilterLoss = document.getElementById("ab-filter-loss");
  const abFilterDisc = document.getElementById("ab-filter-disc");
  const abExportBtn = document.getElementById("ab-export-btn");
  const abThead = document.getElementById("ab-thead");
  const abTbody = document.getElementById("ab-tbody");
  if (abFilterDisc) abFilterDisc.style.display = isPrenatal ? "inline-block" : "none";

  const abColumns = [
    ["region", "Region"],
    ...(hasCyto ? [["cyto", "Cytoband"], ["iscn", "ISCN"]] : []),
    ...(hasGenes ? [["genes", "Genes"]] : []),
    ["size", "Size"],
    ["type", "Type"],
    ["cn", "CN"],
    ["ratio", "Log2R"],
    ["zscore", "Z-score"],
    ["qval", "q-value"],
    ["bins", "Bins"],
    ...(isPrenatal
      ? [
          ["origin", "Origin"],
          ["implied_ff", "Implied FF"],
          ["discordance", "Discordance"]
        ]
      : [])
  ];

  let abExpanded = false;
  let abUserToggled = false;
  let abCustomHeight = null;
  let abFilter = "all";
  let abSortKey = "region";
  let abSortAsc = true;
  let abSelectedIdx = -1;
  let abAllCalls = [];
  let abVisibleRows = [];

  const clampAbHeight = h => {
    const viewH = typeof window !== "undefined" && Number(window.innerHeight) > 0 ? Number(window.innerHeight) : 800;
    const barEl = typeof document.querySelector === "function" ? document.querySelector(".bar") : null;
    const rawBarH = barEl && typeof barEl.getBoundingClientRect === "function" ? Number(barEl.getBoundingClientRect().height) : 48;
    const barH = Number.isFinite(rawBarH) && rawBarH > 0 ? Math.ceil(rawBarH) : 48;
    const maxH = Math.max(120, Math.min(Math.round(viewH * 0.85), Math.round(viewH - 200 - barH)));
    return Math.max(110, Math.min(maxH, Math.round(h)));
  };

  const setPanelExpanded = exp => {
    const nextExp = Boolean(exp);
    const changed = nextExp !== abExpanded;
    abExpanded = nextExp;
    if (abPanel) {
      abPanel.className = nextExp ? "ab-panel" : "ab-panel collapsed";
      if (nextExp && abCustomHeight !== null) {
        abCustomHeight = clampAbHeight(abCustomHeight);
        abPanel.style.height = `${abCustomHeight}px`;
      } else {
        abPanel.style.height = "";
      }
    }
    if (abToggleBtn) {
      abToggleBtn.setAttribute("aria-expanded", String(nextExp));
      abToggleBtn.textContent = `${nextExp ? "\u25be" : "\u25b8"} Aberrations (${abAllCalls.length})`;
    }
    if (changed && isPlotMounted()) {
      resizePlot();
    }
  };

  if (abResizeHandle && abPanel && typeof window !== "undefined" && typeof window.addEventListener === "function") {
    let dragging = false, startY = 0, startH = 0, rafId = 0;
    const scheduleResize = () => {
      if (!isPlotMounted()) return;
      if (typeof requestAnimationFrame === "function") {
        if (rafId) return;
        rafId = requestAnimationFrame(() => { rafId = 0; resizePlot(); });
      } else {
        resizePlot();
      }
    };
    const onMove = ev => {
      if (!dragging || !Number.isFinite(ev.clientY)) return;
      const nextH = clampAbHeight(startH + (startY - ev.clientY));
      abCustomHeight = nextH;
      abPanel.style.height = `${nextH}px`;
      scheduleResize();
    };
    const onUp = () => {
      if (!dragging) return;
      dragging = false;
      if (document.body && document.body.classList) document.body.classList.remove("ab-resizing");
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      window.removeEventListener("blur", onUp);
      if (rafId && typeof cancelAnimationFrame === "function") { cancelAnimationFrame(rafId); rafId = 0; }
      if (isPlotMounted()) resizePlot();
    };
    abResizeHandle.addEventListener("mousedown", ev => {
      if (!abExpanded || (ev.button !== undefined && ev.button !== 0)) return;
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      dragging = true;
      startY = Number.isFinite(ev.clientY) ? ev.clientY : 0;
      startH = typeof abPanel.getBoundingClientRect === "function"
        ? abPanel.getBoundingClientRect().height
        : (Number(abPanel.clientHeight) || 240);
      if (document.body && document.body.classList) document.body.classList.add("ab-resizing");
      window.addEventListener("mousemove", onMove);
      window.addEventListener("mouseup", onUp);
      window.addEventListener("blur", onUp);
    });
    abResizeHandle.addEventListener("keydown", ev => {
      if (!abExpanded || (ev.key !== "ArrowUp" && ev.key !== "ArrowDown")) return;
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      const curH = abCustomHeight !== null
        ? abCustomHeight
        : (typeof abPanel.getBoundingClientRect === "function" ? abPanel.getBoundingClientRect().height : (Number(abPanel.clientHeight) || 240));
      abCustomHeight = clampAbHeight(curH + (ev.key === "ArrowUp" ? 30 : -30));
      abPanel.style.height = `${abCustomHeight}px`;
      if (isPlotMounted()) resizePlot();
    });
    window.addEventListener("resize", () => {
      if (abExpanded && abCustomHeight !== null) {
        abCustomHeight = clampAbHeight(abCustomHeight);
        abPanel.style.height = `${abCustomHeight}px`;
      }
    });
  }

  const renderAberrationsHeader = restoreFocusKey => {
    if (!abThead) return;
    let html = "<tr>";
    for (let i = 0; i < abColumns.length; i++) {
      const [key, label] = abColumns[i];
      const isSorted = abSortKey === key;
      const arrow = isSorted ? (abSortAsc ? " \u2191" : " \u2193") : "";
      const ariaSort = isSorted ? (abSortAsc ? "ascending" : "descending") : "none";
      html += `<th data-sort="${key}" aria-sort="${ariaSort}"><button type="button" class="ab-sort-btn" data-sort-btn="${key}">${label}${arrow}</button></th>`;
    }
    html += "</tr>";
    abThead.innerHTML = html;
    if (restoreFocusKey && typeof abThead.querySelector === "function") {
      const btn = abThead.querySelector(`button[data-sort-btn="${restoreFocusKey}"]`);
      if (btn && typeof btn.focus === "function") btn.focus();
    }
  };

  const cmpAbRows = (a, b) => {
    const missOrder = (aMiss, bMiss) => {
      if (aMiss && bMiss) return a.idx - b.idx;
      return aMiss ? 1 : -1;
    };
    let d = 0;
    if (abSortKey === "region") {
      d = (a.ci - b.ci) || (a.s - b.s) || (a.e - b.e);
    } else if (abSortKey === "cyto") {
      const aMiss = !a.cyto || a.cyto === "\u2014";
      const bMiss = !b.cyto || b.cyto === "\u2014";
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = (a.ci - b.ci) || a.cyto.localeCompare(b.cyto, undefined, { numeric: true });
    } else if (abSortKey === "iscn") {
      const aMiss = !a.iscnDisp || a.iscnDisp === "\u2014";
      const bMiss = !b.iscnDisp || b.iscnDisp === "\u2014";
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = (a.ci - b.ci) || a.iscnDisp.localeCompare(b.iscnDisp, undefined, { numeric: true });
    } else if (abSortKey === "genes") {
      const aMiss = a.geneCount === 0;
      const bMiss = b.geneCount === 0;
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = (a.geneCount - b.geneCount) || a.genesDisp.localeCompare(b.genesDisp, undefined, { numeric: true });
    } else if (abSortKey === "size") {
      d = a.size - b.size;
    } else if (abSortKey === "type") {
      d = a.type.localeCompare(b.type) || (Number(b.isDisc) - Number(a.isDisc));
    } else if (abSortKey === "cn") {
      const aMiss = a.cnVal === null;
      const bMiss = b.cnVal === null;
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = a.cnVal - b.cnVal;
    } else if (abSortKey === "ratio") {
      d = a.r - b.r;
    } else if (abSortKey === "zscore") {
      const aMiss = a.z === null || Number.isNaN(a.z);
      const bMiss = b.z === null || Number.isNaN(b.z);
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = a.z === b.z ? 0 : (a.z < b.z ? -1 : 1);
    } else if (abSortKey === "qval") {
      const aMiss = a.qval === null || !Number.isFinite(a.qval);
      const bMiss = b.qval === null || !Number.isFinite(b.qval);
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = a.qval - b.qval;
    } else if (abSortKey === "bins") {
      d = a.bc - b.bc;
    } else if (abSortKey === "origin") {
      const aMiss = a.originDisp === "\u2014";
      const bMiss = b.originDisp === "\u2014";
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = a.originDisp.localeCompare(b.originDisp, undefined, { numeric: true });
    } else if (abSortKey === "implied_ff") {
      const aMiss = a.impliedFF === null || a.impliedFF === undefined;
      const bMiss = b.impliedFF === null || b.impliedFF === undefined;
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = a.impliedFF - b.impliedFF;
    } else if (abSortKey === "discordance") {
      const aMiss = a.discDisp === "\u2014";
      const bMiss = b.discDisp === "\u2014";
      if (aMiss || bMiss) return missOrder(aMiss, bMiss);
      d = a.discDisp.localeCompare(b.discDisp);
    }
    if (d === 0) return a.idx - b.idx;
    return abSortAsc ? d : -d;
  };

  const renderAberrationsRows = () => {
    const filtered = abAllCalls.filter(rec => {
      if (abFilter === "gain") return rec.type === "gain";
      if (abFilter === "loss") return rec.type === "loss";
      if (abFilter === "disc") return rec.isDisc;
      return true;
    });
    filtered.sort(cmpAbRows);
    abVisibleRows = filtered;

    if (abExportBtn) abExportBtn.disabled = filtered.length === 0;
    const pillPairs = [
      [abFilterAll, "all"],
      [abFilterGain, "gain"],
      [abFilterLoss, "loss"],
      [abFilterDisc, "disc"]
    ];
    for (let i = 0; i < pillPairs.length; i++) {
      const [btn, key] = pillPairs[i];
      if (btn) btn.className = abFilter === key ? "ab-pill active" : "ab-pill";
    }
    if (!abTbody) return;
    if (filtered.length === 0) {
      abTbody.innerHTML = `<tr><td class="ab-empty" colspan="${abColumns.length}">No aberrations match active criteria</td></tr>`;
      return;
    }
    let rowsHtml = "";
    for (let i = 0; i < filtered.length; i++) {
      const rec = filtered[i];
      const activeCls = rec.idx === abSelectedIdx ? ' class="ab-row-active"' : "";
      let typeCellHtml;
      if (rec.type === "discordant") {
        typeCellHtml = '<span class="ab-type ab-disc" style="margin-left:0">DISCORDANT</span>';
      } else {
        const typeCls = rec.type === "gain" ? "ab-type ab-gain" : "ab-type ab-loss";
        const discBadge = rec.isDisc ? '<span class="ab-type ab-disc">DISCORDANT</span>' : "";
        typeCellHtml = `<span class="${typeCls}">${rec.type.toUpperCase()}</span>${discBadge}`;
      }
      const zCell = fmtZCell(rec.z);
      const regionLabel = `${escHtml(D.contigs[rec.ci])}:${fmtInt(rec.s)}-${fmtInt(rec.e)}`;
      rowsHtml += `<tr data-seg-idx="${rec.idx}"${activeCls}>`;
      rowsHtml += `<td><button type="button" class="ab-region-btn" data-seg-idx="${rec.idx}">${regionLabel}</button></td>`;
      if (hasCyto) {
        rowsHtml += `<td>${escHtml(rec.cyto)}</td>`;
        rowsHtml += `<td class="ab-iscn">${escHtml(rec.iscnDisp)}</td>`;
      }
      if (hasGenes) {
        const gTitle = rec.genesTitle ? ` title="${escHtml(rec.genesTitle)}"` : "";
        rowsHtml += `<td class="ab-genes"${gTitle}>${escHtml(rec.genesDisp)}</td>`;
      }
      rowsHtml += `<td>${fmtSize(rec.size)}</td>`;
      rowsHtml += `<td>${typeCellHtml}</td>`;
      rowsHtml += `<td class="ab-cn">${escHtml(rec.cnDisp)}</td>`;
      rowsHtml += `<td>${rec.r.toFixed(3)}</td>`;
      rowsHtml += `<td>${escHtml(zCell)}</td>`;
      rowsHtml += `<td>${escHtml(fmtQval(rec.qval))}</td>`;
      rowsHtml += `<td>${fmtInt(rec.bc)}</td>`;
      if (isPrenatal) {
        const expAttr = rec.expR !== null && rec.expR !== undefined ? ` title="Expected Log2R: ${Number(rec.expR).toFixed(3)}"` : "";
        rowsHtml += `<td>${escHtml(rec.originDisp)}</td>`;
        rowsHtml += `<td${expAttr}>${escHtml(rec.ffDisp)}</td>`;
        rowsHtml += `<td>${escHtml(rec.discDisp)}</td>`;
      }
      rowsHtml += "</tr>";
    }
    abTbody.innerHTML = rowsHtml;
  };

  const updateAberrationsTable = (zT, rT, isInitial) => {
    const useInitialCalls = isDefaultThresholds(zT, rT);
    if (abCustomBadge) abCustomBadge.style.display = useInitialCalls ? "none" : "inline-flex";
    const calls = [];
    let nGain = 0;
    let nLoss = 0;
    let nDisc = 0;
    for (let i = 0; i < SEGMENTS.length; i++) {
      const seg = SEGMENTS[i];
      const state = evaluateSegmentState(seg, zT, rT, useInitialCalls);
      const { activeCall, isDisc } = state;
      if (!activeCall && !isDisc) continue;
      if (activeCall === "gain") nGain++;
      else if (activeCall === "loss") nLoss++;
      if (isDisc) nDisc++;
      const rowType = activeCall || "discordant";
      const callMatched = activeCall !== null && (useInitialCalls || seg.origCall === activeCall);
      const cnValid = seg.rawCn !== null && callMatched;
      const rawMosaic = seg.mosaicFrac !== null && seg.mosaicFrac !== undefined && Number.isFinite(Number(seg.mosaicFrac))
        ? Number(seg.mosaicFrac)
        : null;
      const matchedMosaic = callMatched ? rawMosaic : null;
      const mosaicValid = !cnValid && seg.rawCn === null && matchedMosaic !== null;
      const intCnVal = cnValid ? Number(seg.rawCn) : null;
      const cnDisp = cnValid
        ? (seg.rawCn >= 4 ? "4+" : String(seg.rawCn))
        : (mosaicValid ? `mos (${(matchedMosaic * 100).toFixed(1)}%)` : "\u2014");
      const cnVal = cnValid
        ? intCnVal
        : (mosaicValid ? (seg.baselinePloidy ?? 2) + (activeCall === "gain" ? 1 : -1) * matchedMosaic : null);
      let iscnVal = null;
      if (hasCyto && activeCall !== null) {
        if (useInitialCalls && seg.origIscn) iscnVal = seg.origIscn;
        else {
          iscnVal = formatIscnNotation(
            seg.chrom, seg.cytoFirst, seg.cytoLast, seg.s, seg.e,
            activeCall, intCnVal, matchedMosaic, D.genome_build || null, seg.baselinePloidy
          );
        }
      }
      const iscnDisp = iscnVal || "\u2014";
      const iscnTsv = iscnVal || "";
      const originDisp = seg.originCall
        ? (matchedMosaic !== null
            ? `${seg.originCall} (${(matchedMosaic * 100).toFixed(1)}%)`
            : String(seg.originCall))
        : "\u2014";
      const ffDisp = seg.impliedFF !== null && seg.impliedFF !== undefined
        ? `${(Number(seg.impliedFF) * 100).toFixed(1)}%`
        : "\u2014";
      const discDisp = isDisc ? String(seg.discReason || "DISCORDANT") : "\u2014";
      const gList = seg.genes || [];
      const geneCount = gList.length;
      const genesDisp = geneCount === 0
        ? "\u2014"
        : (geneCount <= 4 ? gList.join(", ") : `${gList.slice(0, 4).join(", ")} (+${geneCount - 4})`);
      const genesTitle = geneCount <= 4
        ? ""
        : (geneCount <= 80
            ? `${geneCount} genes: ${gList.join(", ")}`
            : `${geneCount} genes: ${gList.slice(0, 80).join(", ")} (+${geneCount - 80} more)`);
      const genesTsv = geneCount > 0 ? gList.join(",") : "";
      calls.push({
        idx: seg.idx,
        ci: seg.ci,
        s: seg.s,
        e: seg.e,
        size: seg.size,
        cyto: seg.cyto,
        iscnDisp,
        iscnTsv,
        geneCount,
        genesDisp,
        genesTitle,
        genesTsv,
        type: rowType,
        isDisc,
        cnDisp,
        cnVal,
        r: seg.r,
        z: seg.z,
        qval: seg.qval,
        bc: seg.bc,
        originCall: seg.originCall,
        mosaicFrac: matchedMosaic,
        originDisp,
        impliedFF: seg.impliedFF,
        expR: seg.expR,
        ffDisp,
        discReason: seg.discReason,
        discDisp,
        fragShortRatio: seg.fragShortRatio,
        fragLLR: seg.fragLLR
      });
    }
    abAllCalls = calls;
    if (abFilterAll) abFilterAll.textContent = `All (${calls.length})`;
    if (abFilterGain) abFilterGain.textContent = `Gain (${nGain})`;
    if (abFilterLoss) abFilterLoss.textContent = `Loss (${nLoss})`;
    if (abFilterDisc) abFilterDisc.textContent = `Discordant (${nDisc})`;
    if (!abUserToggled) {
      setPanelExpanded(calls.length > 0);
    } else {
      setPanelExpanded(abExpanded);
    }
    renderAberrationsHeader(null);
    renderAberrationsRows();
  };

  if (abToggleBtn) {
    abToggleBtn.addEventListener("click", () => {
      abUserToggled = true;
      setPanelExpanded(!abExpanded);
    });
  }

  const bindFilterPill = (btn, key) => {
    if (!btn) return;
    btn.addEventListener("click", () => {
      abFilter = key;
      renderAberrationsRows();
    });
  };
  bindFilterPill(abFilterAll, "all");
  bindFilterPill(abFilterGain, "gain");
  bindFilterPill(abFilterLoss, "loss");
  bindFilterPill(abFilterDisc, "disc");

  if (abThead) {
    abThead.addEventListener("click", ev => {
      const el = eventElement(ev);
      const th = el ? (el.closest ? el.closest("[data-sort]") : el) : null;
      const key = th && th.dataset ? th.dataset.sort : null;
      if (!key) return;
      if (abSortKey === key) abSortAsc = !abSortAsc;
      else {
        abSortKey = key;
        abSortAsc = true;
      }
      const activeBefore = document.activeElement;
      const shouldRestoreFocus = Boolean(
        activeBefore && activeBefore.getAttribute && activeBefore.getAttribute("data-sort-btn")
      );
      renderAberrationsHeader(shouldRestoreFocus ? key : null);
      renderAberrationsRows();
    });
  }

  if (abTbody) {
    abTbody.addEventListener("click", ev => {
      const el = eventElement(ev);
      const tr = el ? (el.closest ? el.closest("tr[data-seg-idx]") : el) : null;
      const rawIdx = tr && tr.dataset ? tr.dataset.segIdx : undefined;
      if (rawIdx === undefined) return;
      const segIdx = parseInt(rawIdx, 10);
      const seg = SEGMENTS[segIdx];
      if (!seg) return;
      abSelectedIdx = segIdx;
      const rows = abTbody.querySelectorAll("tr[data-seg-idx]");
      for (let i = 0; i < rows.length; i++) {
        const rowEl = rows[i];
        rowEl.classList.toggle("ab-row-active", Number(rowEl.dataset.segIdx) === segIdx);
      }
      const pad = Math.max(Math.round(seg.size * 0.5), 250000);
      const x0 = offsets[seg.ci] + Math.max(0, seg.s - pad);
      const x1 = offsets[seg.ci] + Math.min(D.lengths[seg.ci], seg.e + pad);
      zoomToSegment(x0, x1);
    });
  }

  if (abExportBtn) {
    abExportBtn.addEventListener("click", () => {
      if (abVisibleRows.length === 0) return;
      const hdr = [
        "contig", "start", "end", "size_bp",
        ...(hasCyto ? ["cytoband", "iscn"] : []),
        ...(hasGenes ? ["gene_count", "genes"] : []),
        "type", "copy_number",
        ...(!isPrenatal ? ["mosaic_fraction"] : []),
        "log2_ratio", "zscore", "q_value", "bins",
        ...(isPrenatal
          ? [
              "origin", "mosaic_fraction", "implied_ff", "expected_log2r",
              "discordant", "discordance_reason", "frag_short_ratio", "frag_llr_size"
            ]
          : [])
      ];
      const lines = [hdr.join("\t")];
      for (let i = 0; i < abVisibleRows.length; i++) {
        const rec = abVisibleRows[i];
        const mosaicTsv = rec.mosaicFrac !== null && rec.mosaicFrac !== undefined && Number.isFinite(Number(rec.mosaicFrac))
          ? Number(rec.mosaicFrac).toFixed(4)
          : "";
        const cols = [
          cleanTsv(D.contigs[rec.ci]),
          rec.s,
          rec.e,
          rec.size,
          ...(hasCyto ? [cleanTsv(rec.cyto), cleanTsv(rec.iscnTsv)] : []),
          ...(hasGenes ? [rec.geneCount, cleanTsv(rec.genesTsv)] : []),
          rec.type,
          rec.cnDisp === "\u2014" ? "" : rec.cnDisp,
          ...(!isPrenatal ? [mosaicTsv] : []),
          rec.r.toFixed(6),
          rec.z === null || Number.isNaN(rec.z)
            ? ""
            : (Number.isFinite(rec.z) ? rec.z.toFixed(6) : (rec.z > 0 ? "Inf" : "-Inf")),
          rec.qval !== null && Number.isFinite(rec.qval) ? rec.qval : "",
          rec.bc,
          ...(isPrenatal
            ? [
                cleanTsv(rec.originCall || ""),
                mosaicTsv,
                rec.impliedFF !== null && rec.impliedFF !== undefined ? Number(rec.impliedFF).toFixed(4) : "",
                rec.expR !== null && rec.expR !== undefined ? Number(rec.expR).toFixed(5) : "",
                rec.isDisc,
                cleanTsv(rec.isDisc ? (rec.discReason || "") : ""),
                rec.fragShortRatio !== null && rec.fragShortRatio !== undefined ? Number(rec.fragShortRatio).toFixed(4) : "",
                rec.fragLLR !== null && rec.fragLLR !== undefined ? Number(rec.fragLLR).toFixed(3) : ""
              ]
            : [])
        ];
        lines.push(cols.join("\t"));
      }
      const blob = new Blob([lines.join("\n") + "\n"], { type: "text/tab-separated-values;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${String(D.sample || "sample").replace(/[^A-Za-z0-9._-]+/g, "_")}_aberrations.tsv`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  return { updateAberrationsTable };
};
