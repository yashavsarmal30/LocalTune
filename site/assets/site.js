/* SPDX-License-Identifier: Apache-2.0 */
/* Pure vanilla JS: reading progress, scroll-spy, copy, tabs, interactive SVG benchmarks, pagination, offline search. */
(function () {
  "use strict";
  var prefix = document.body.getAttribute("data-root-prefix") || "";

  // Reading progress hairline
  var prog = document.getElementById("progress");
  if (prog) {
    window.addEventListener("scroll", function () {
      var h = document.documentElement;
      var max = Math.max(1, h.scrollHeight - h.clientHeight);
      prog.style.width = ((h.scrollTop / max) * 100).toFixed(2) + "%";
    }, { passive: true });
  }

  // Scroll-spy for sticky left TOC
  var tocLinks = Array.prototype.slice.call(document.querySelectorAll(".toc ol a[href^='#']"));
  var sections = tocLinks.map(function (a) { return document.querySelector(a.getAttribute("href")); }).filter(Boolean);
  if (sections.length && "IntersectionObserver" in window) {
    var spy = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) {
          var id = "#" + en.target.id;
          tocLinks.forEach(function (a) { a.classList.toggle("active", a.getAttribute("href") === id); });
        }
      });
    }, { rootMargin: "-18% 0px -72% 0px" });
    sections.forEach(function (s) { spy.observe(s); });
  }

  // Copy buttons
  document.querySelectorAll(".copy-btn").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var wrap = btn.closest(".code-wrap");
      var code = wrap ? wrap.querySelector("pre code") : null;
      if (!code || !navigator.clipboard) return;
      navigator.clipboard.writeText(code.textContent || "").then(function () {
        var orig = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(function () { btn.textContent = orig; }, 1400);
      }).catch(function () {});
    });
  });

  // Segmented tabs
  document.querySelectorAll("[data-tabs]").forEach(function (group) {
    var name = group.getAttribute("data-tabs");
    var tabs = group.querySelectorAll(".seg-btn");
    var panels = document.querySelectorAll('[data-tab-group="' + name + '"]');
    tabs.forEach(function (tab) {
      tab.addEventListener("click", function () {
        var target = tab.getAttribute("data-tab-target");
        tabs.forEach(function (t) { t.classList.toggle("active", t === tab); });
        panels.forEach(function (p) {
          p.classList.toggle("active", target === "all" || p.getAttribute("data-tab-panel") === target);
        });
      });
    });
  });

  // Interactive SVG Benchmark Explorer
  var svgEl = document.getElementById("benchSvg");
  var capEl = document.getElementById("benchCap");
  if (svgEl && capEl) {
    var BENCH_DATA = {
      localtune: {
        caption: "<strong>Figure B1 — LocalTune Verified Windows Host Suites (executed here, synthetic).</strong> MinGW GCC 16 Debug &amp; Release CTest report 56/56 (54 executed + 2 explicit skips: <code>QwenHFParity</code>, <code>TokenizerHFGolden</code>), out-of-tree consumers 2/2, Rust <code>localtune-edge</code> 5/5 (zero external crates), Python tooling 19/19, and <code>bench_compare.py</code> 12/12.",
        metrics: {
          primary: {
            label: "Pass Rate (%)",
            unit: "%",
            maxY: 100,
            items: [
              { name: "CTest (54/56)", note: "2 explicit skips", val: 96.4, col: "#1d4ed8" },
              { name: "Consumers", note: "C11 + C++17", val: 100.0, col: "#111827" },
              { name: "Rust Edge", note: "std-only", val: 100.0, col: "#15803d" },
              { name: "Python Tools", note: "tests/tooling", val: 100.0, col: "#4b5563" },
              { name: "bench_compare", note: "--self-test", val: 100.0, col: "#64748b" }
            ]
          },
          secondary: {
            label: "Executed Tests",
            unit: "",
            maxY: 60,
            items: [
              { name: "CTest", note: "10.31s Rel", val: 54, col: "#1d4ed8" },
              { name: "Consumers", note: "0.18s total", val: 2, col: "#111827" },
              { name: "Rust Edge", note: "4.61s build", val: 5, col: "#15803d" },
              { name: "Python Tools", note: "1.44s", val: 19, col: "#4b5563" },
              { name: "bench_compare", note: "0.09s", val: 12, col: "#64748b" }
            ]
          }
        }
      },
      q8: {
        caption: "<strong>Figure B2 — Prior Reference Benchmark: GPT-2 small (124M) Q8_0 (NOT re-run in this workspace).</strong> Ryzen 9 8945HX, single-threaded, WikiText-2, LoRA r=4, seq=128. <code>wte</code> stays FP32, so the whole checkpoint shrinks 2.21&times; while 48 linear layer weights shrink 3.76&times;.",
        metrics: {
          primary: {
            label: "Size (MiB)",
            unit: " MiB",
            maxY: 600,
            items: [
              { name: "Whole · FP32", note: "safetensors", val: 522.7, col: "#94a3b8" },
              { name: "Whole · Q8_0", note: "2.21x smaller", val: 236.8, col: "#1d4ed8" },
              { name: "48 Lin · FP32", note: "84.9M params", val: 324.0, col: "#64748b" },
              { name: "48 Lin · Q8_0", note: "3.76x smaller", val: 86.06, col: "#111827" }
            ]
          },
          secondary: {
            label: "PPL (lower better)",
            unit: "",
            maxY: 60,
            items: [
              { name: "Base · FP32", note: "16,384 tok", val: 48.73, col: "#94a3b8" },
              { name: "Base · Q8_0", note: "-0.14%", val: 48.66, col: "#1d4ed8" },
              { name: "200-step FP32", note: "25,600 tok", val: 44.24, col: "#64748b" },
              { name: "200-step Q8_0", note: "+0.16%", val: 44.31, col: "#111827" }
            ]
          }
        }
      },
      soak: {
        caption: "<strong>Figure B3 — Prior Reference Benchmark: Apple M2 (16 GiB) 300-Step Combined Soak (NOT re-run in this workspace).</strong> Streamed attention + activation checkpointing + FP32 offload, <code>seq=32</code>, <code>rank=4</code>, 4 threads.",
        metrics: {
          primary: {
            label: "Peak RSS (MiB)",
            unit: " MiB",
            maxY: 6400,
            items: [
              { name: "Qwen2.5-0.5B", note: "300+30 upd", val: 2250.1, col: "#64748b" },
              { name: "Qwen3-0.6B", note: "300+30 upd", val: 2715.1, col: "#475569" },
              { name: "Qwen3.5-0.8B", note: "300+30 upd", val: 2787.3, col: "#1d4ed8" },
              { name: "Gemma3 270M", note: "indexed rdr", val: 3229.2, col: "#3b82f6" },
              { name: "Gemma3 1B-PT", note: "indexed rdr", val: 5780.6, col: "#111827" }
            ]
          },
          secondary: {
            label: "Median Step (s)",
            unit: "s",
            maxY: 8.5,
            items: [
              { name: "Qwen2.5-0.5B", note: "1.007 ratio", val: 1.391, col: "#64748b" },
              { name: "Qwen3-0.6B", note: "0.995 ratio", val: 2.165, col: "#475569" },
              { name: "Qwen3.5-0.8B", note: "1.147 ratio", val: 3.808, col: "#1d4ed8" },
              { name: "Gemma3 270M", note: "1.005 ratio", val: 4.396, col: "#3b82f6" },
              { name: "Gemma3 1B-PT", note: "1.135 ratio", val: 7.559, col: "#111827" }
            ]
          }
        }
      }
    };

    var curDs = "localtune";
    var curM = "primary";

    function svgNode(tag, attrs, txt) {
      var n = document.createElementNS("http://www.w3.org/2000/svg", tag);
      Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, String(attrs[k])); });
      if (txt !== undefined) n.textContent = String(txt);
      return n;
    }

    function updateMetricLabels() {
      var ds = BENCH_DATA[curDs];
      var mBtns = document.querySelectorAll("#metricTabs .seg-btn");
      if (mBtns[0]) mBtns[0].textContent = ds.metrics.primary.label;
      if (mBtns[1]) mBtns[1].textContent = ds.metrics.secondary.label;
    }

    function renderChart() {
      updateMetricLabels();
      var ds = BENCH_DATA[curDs];
      var m = ds.metrics[curM];
      while (svgEl.firstChild) svgEl.removeChild(svgEl.firstChild);

      var padL = 62, padR = 24, padT = 26, padB = 56;
      var w = 760 - padL - padR, h = 250 - padT - padB;
      var maxY = m.maxY;

      for (var i = 0; i <= 4; i++) {
        var val = (maxY * i) / 4;
        var y = padT + h - (val / maxY) * h;
        svgEl.appendChild(svgNode("line", { x1: padL, x2: padL + w, y1: y, y2: y, stroke: i === 0 ? "#9ca3af" : "#e5e7eb", "stroke-width": i === 0 ? 1.1 : 1 }));
        var tickTxt = maxY >= 100 ? Math.round(val) + (m.unit === "%" ? "%" : "") : val.toFixed(1) + m.unit;
        svgEl.appendChild(svgNode("text", { x: padL - 8, y: y + 4, fill: "#6b7280", "font-size": 10.5, "text-anchor": "end", "font-family": "ui-monospace, monospace" }, tickTxt));
      }

      var slotW = w / m.items.length;
      var bw = Math.min(78, slotW * 0.52);
      m.items.forEach(function (it, idx) {
        var barH = Math.max(it.val > 0 ? 3 : 2, (it.val / maxY) * h);
        var x = padL + idx * slotW + (slotW - bw) / 2;
        var y = padT + h - barH;
        var rect = svgNode("rect", { x: x, y: y, width: bw, height: barH, rx: 3, fill: it.col });
        var formatted = (it.val % 1 === 0 ? String(it.val) : it.val.toFixed(maxY >= 100 ? 1 : 2)) + m.unit;
        rect.appendChild(svgNode("title", {}, it.name + ": " + formatted));
        svgEl.appendChild(rect);
        svgEl.appendChild(svgNode("text", { x: x + bw / 2, y: y - 7, fill: "#111827", "font-size": 11.2, "font-weight": 700, "text-anchor": "middle", "font-family": "ui-monospace, monospace" }, formatted));
        svgEl.appendChild(svgNode("text", { x: x + bw / 2, y: padT + h + 18, fill: "#111827", "font-size": 11, "font-weight": 600, "text-anchor": "middle" }, it.name));
        svgEl.appendChild(svgNode("text", { x: x + bw / 2, y: padT + h + 34, fill: "#6b7280", "font-size": 9.5, "text-anchor": "middle", "font-family": "ui-monospace, monospace" }, it.note));
      });
      capEl.innerHTML = ds.caption;
    }

    document.querySelectorAll("#dsTabs .seg-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        document.querySelectorAll("#dsTabs .seg-btn").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        curDs = b.getAttribute("data-ds");
        curM = "primary";
        document.querySelectorAll("#metricTabs .seg-btn").forEach(function (x, i) { x.classList.toggle("active", i === 0); });
        renderChart();
      });
    });
    document.querySelectorAll("#metricTabs .seg-btn").forEach(function (b) {
      b.addEventListener("click", function () {
        document.querySelectorAll("#metricTabs .seg-btn").forEach(function (x) { x.classList.remove("active"); });
        b.classList.add("active");
        curM = b.getAttribute("data-m");
        renderChart();
      });
    });
    renderChart();
  }

  // Paginated & filterable tables
  document.querySelectorAll("[data-paginate-table]").forEach(function (table) {
    var id = table.getAttribute("data-paginate-table");
    var pageSize = parseInt(table.getAttribute("data-page-size") || "12", 10);
    var tbody = table.querySelector("tbody");
    var allRows = tbody ? Array.prototype.slice.call(tbody.querySelectorAll("tr")) : [];
    var searchEl = document.querySelector('[data-filter-input="' + id + '"]');
    var statusEl = document.querySelector('[data-filter-select="' + id + '"]');
    var pagerEl = document.querySelector('[data-pager-for="' + id + '"]');
    var currentPage = 1;

    function getFiltered() {
      var q = searchEl ? searchEl.value.trim().toLowerCase() : "";
      var cat = statusEl ? statusEl.value.trim().toLowerCase() : "";
      return allRows.filter(function (tr) {
        var text = (tr.textContent || "").toLowerCase();
        var rowCat = (tr.getAttribute("data-cat") || "").toLowerCase();
        return (!q || text.indexOf(q) !== -1) && (!cat || cat === "all" || rowCat === cat);
      });
    }

    function render() {
      var filtered = getFiltered();
      var total = filtered.length;
      var totalPages = Math.max(1, Math.ceil(total / pageSize));
      if (currentPage > totalPages) currentPage = totalPages;
      var start = (currentPage - 1) * pageSize;
      var end = Math.min(start + pageSize, total);

      allRows.forEach(function (tr) { tr.style.display = "none"; });
      for (var i = start; i < end; i++) filtered[i].style.display = "";
      if (!pagerEl) return;
      pagerEl.innerHTML = "";
      var info = document.createElement("span");
      info.textContent = total === 0 ? "No matching rows" : "Showing " + (start + 1) + "-" + end + " of " + total + " (page " + currentPage + " / " + totalPages + ")";
      pagerEl.appendChild(info);

      var btns = document.createElement("div");
      btns.className = "pager-btns";
      function addBtn(label, page, disabled, active) {
        var b = document.createElement("button");
        b.type = "button";
        b.className = "pager-btn" + (active ? " active" : "");
        b.textContent = label;
        b.disabled = !!disabled;
        b.addEventListener("click", function () { currentPage = page; render(); });
        btns.appendChild(b);
      }
      addBtn("Prev", Math.max(1, currentPage - 1), currentPage <= 1, false);
      var ws = Math.max(1, currentPage - 2);
      var we = Math.min(totalPages, currentPage + 2);
      if (ws > 1) {
        addBtn("1", 1, false, currentPage === 1);
        if (ws > 2) { var g1 = document.createElement("span"); g1.textContent = "..."; btns.appendChild(g1); }
      }
      for (var p = ws; p <= we; p++) addBtn(String(p), p, false, p === currentPage);
      if (we < totalPages) {
        if (we < totalPages - 1) { var g2 = document.createElement("span"); g2.textContent = "..."; btns.appendChild(g2); }
        addBtn(String(totalPages), totalPages, false, currentPage === totalPages);
      }
      addBtn("Next", Math.min(totalPages, currentPage + 1), currentPage >= totalPages, false);
      pagerEl.appendChild(btns);
    }

    if (searchEl) searchEl.addEventListener("input", function () { currentPage = 1; render(); });
    if (statusEl) statusEl.addEventListener("change", function () { currentPage = 1; render(); });
    render();
  });

  // Offline search index
  var searchBox = document.getElementById("global-search");
  var resultsBox = document.getElementById("search-results");
  var indexData = null;
  function loadIndex(cb) {
    if (indexData) { cb(indexData); return; }
    if (window.LOCALTUNE_SEARCH_INDEX) { indexData = window.LOCALTUNE_SEARCH_INDEX; cb(indexData); return; }
    fetch(prefix + "search-index.json").then(function (r) { return r.json(); }).then(function (d) { indexData = d; cb(d); }).catch(function () {});
  }
  function renderResults(query) {
    if (!resultsBox) return;
    var q = query.trim().toLowerCase();
    if (!q) { resultsBox.classList.remove("open"); resultsBox.innerHTML = ""; return; }
    loadIndex(function (items) {
      var hits = items.filter(function (it) {
        return it.title.toLowerCase().indexOf(q) !== -1 || it.excerpt.toLowerCase().indexOf(q) !== -1 || it.category.toLowerCase().indexOf(q) !== -1;
      }).slice(0, 10);
      resultsBox.innerHTML = hits.length === 0
        ? '<div class="search-hit"><div class="search-hit-excerpt">No matches for "' + q.replace(/[<>&"]/g, "") + '"</div></div>'
        : hits.map(function (h) {
            return '<a class="search-hit" href="' + prefix + h.url + '"><div class="search-hit-title">' + h.title + '</div><div class="search-hit-meta">' + h.category + '</div><div class="search-hit-excerpt">' + h.excerpt + '</div></a>';
          }).join("");
      resultsBox.classList.add("open");
    });
  }
  if (searchBox && resultsBox) {
    searchBox.addEventListener("input", function () { renderResults(searchBox.value); });
    searchBox.addEventListener("focus", function () { if (searchBox.value.trim()) renderResults(searchBox.value); });
    document.addEventListener("keydown", function (ev) {
      if (ev.key === "/" && document.activeElement !== searchBox && !/INPUT|TEXTAREA|SELECT/.test((document.activeElement || {}).tagName || "")) {
        ev.preventDefault();
        searchBox.focus();
      } else if (ev.key === "Escape") {
        resultsBox.classList.remove("open");
        searchBox.blur();
      }
    });
    document.addEventListener("click", function (ev) {
      if (!resultsBox.contains(ev.target) && ev.target !== searchBox) resultsBox.classList.remove("open");
    });
  }
})();
