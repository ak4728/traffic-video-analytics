/* shell.js: the glue between index.html (the page with the tabs) and the tool pages it shows.
   Every tool page includes it with one line in its <head>, before its other scripts:

       <script src="shell.js"></script>

   What it does in a tool page

   1. Inside index.html (the page is in a frame, or has embed=1 in its address) it adds the class
      "embedded" to <html> and hides every element that carries the attribute data-standalone.
      Put data-standalone on the page's own title and on its own street picker. The page still
      reads its street from ?site=<street> in its address.

   2. Opened on its own (not in a frame, no embed=1 and no standalone=1 in the address) it sends the
      browser to index.html?site=<same street>#<its tab>, so old links keep working. Add standalone=1
      to the address to see a tool page by itself.

   3. It carries one time slice that all tabs share, as clock seconds of the day: seconds after
      midnight of the day the video starts, so 16:00 is 57600.

        Shell.getSlice()          -> {from, to}, or null when there is no slice (the whole count)
        Shell.setSlice(from, to)  -> tells index.html, which tells the other tabs. Shell.setSlice(null) clears it
        Shell.onSlice(fn)         -> fn(slice) is called when another tab changed it; slice is {from, to} or null

      Read getSlice() once while the page loads, call setSlice() when the reader moves the page's own
      slider, redraw inside onSlice(). setSlice() never calls back the page that called it.
      The slice belongs to one street: index.html drops it when the street changes.

   4. A page that holds work the reader has not saved says so with Shell.setUnsaved(true), and
      Shell.setUnsaved(false) once it is saved. Changing the street in index.html loads the pages
      afresh, so index.html asks first while a page has unsaved work.

   Also there: Shell.embedded (true inside index.html), Shell.site (the street in ?site=, or ""),
   Shell.tab (this page's tab name, or ""), Shell.pages (the tabs in their order).
   A link to another tool page that is clicked inside index.html opens that tab; it does not load the page into the frame.

   Works from a web server and straight from disk (file://): the pages only ever talk by postMessage. */
(function () {
  "use strict";
  var PAGES = [
    { tab: "movements", page: "tmc.html", label: "Movements" },
    { tab: "counters", page: "counters.html", label: "Counters" },
    { tab: "satflow", page: "satflow.html", label: "Saturation flow" },
    { tab: "timespace", page: "timespace.html", label: "Time-space" },
    { tab: "map", page: "animate.html", label: "Map" },
    { tab: "georef", page: "georef.html", label: "Georeference" }
  ];
  var fileOf = function (path) { return (path.split("/").pop() || "").toLowerCase(); };
  var pageOf = function (path) { var f = fileOf(path); return PAGES.filter(function (p) { return p.page === f; })[0] || null; };
  var qs = new URLSearchParams(location.search), me = pageOf(location.pathname);
  var framed; try { framed = window.self !== window.top; } catch (_) { framed = true; }
  var embedded = !!me && (framed || qs.get("embed") === "1");

  // ---------- the shared time slice ----------
  var clean = function (from, to) { from = +from; to = +to; return from >= 0 && to > from && isFinite(to) ? { from: from, to: to } : null; };
  var same = function (a, b) { return a === b || (!!a && !!b && a.from === b.from && a.to === b.to); };
  var listeners = [], slice = null, unsaved = false;
  { var m = /^(\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)$/.exec(qs.get("slice") || ""); if (m) slice = clean(m[1], m[2]); }   // index.html hands a new frame the slice in its address
  var post = function (msg) { if (me && framed) try { window.parent.postMessage(msg, "*"); } catch (_) {} };

  window.Shell = {
    pages: PAGES, embedded: embedded, site: qs.get("site") || "", tab: me ? me.tab : "",
    getSlice: function () { return slice ? { from: slice.from, to: slice.to } : null; },
    setSlice: function (from, to) { var s = from == null ? null : clean(from, to); if (same(s, slice)) return;
      slice = s; post({ type: "shell:slice", from: s ? s.from : null, to: s ? s.to : null }); },
    onSlice: function (fn) { if (typeof fn === "function") listeners.push(fn); },
    setUnsaved: function (on) { on = !!on; if (on === unsaved) return; unsaved = on; post({ type: "shell:unsaved", on: on }); }
  };

  if (embedded) {
    document.documentElement.classList.add("embedded");
    var st = document.createElement("style"); st.textContent = "html.embedded [data-standalone]{display:none !important}";
    (document.head || document.documentElement).appendChild(st);
  } else if (me && qs.get("standalone") !== "1") {
    // an old link to the tool page itself: the same street, and the slice if the link had one, in the page with the tabs
    // every setting of the link is kept (a page's own ones too, such as approach= or interval=15); index.html hands those to the tab
    var keep = []; qs.forEach(function (v, k) { if (v && k !== "embed" && k !== "standalone") keep.push(k + "=" + encodeURIComponent(v).replace(/%3A/gi, ":")); });
    keep = keep.join("&");
    location.replace("index.html" + (keep ? "?" + keep : "") + "#" + me.tab);
  }

  if (me && framed) {
    addEventListener("message", function (e) {
      var d = e.data; if (e.source !== window.parent || !d || typeof d !== "object") return;
      if (d.type === "shell:slice") { var s = d.from == null ? null : clean(d.from, d.to); if (same(s, slice)) return;
        slice = s; listeners.forEach(function (fn) { try { fn(window.Shell.getSlice()); } catch (err) { console.error(err); } }); }
      else if (d.type === "shell:show") dispatchEvent(new Event("resize"));      // the tab was hidden and is shown again: charts and maps measure themselves afresh
    });
    post({ type: "shell:hello", tab: me.tab });                                  // index.html answers with the slice as it is now
    addEventListener("click", function (e) {
      if (e.defaultPrevented || e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
      var a = e.target && e.target.closest ? e.target.closest("a[href]") : null; if (!a || (a.target && a.target !== "_self")) return;
      var u; try { u = new URL(a.getAttribute("href"), location.href); } catch (_) { return; }
      var to = pageOf(u.pathname), dir = function (p) { return p.slice(0, p.lastIndexOf("/")); };
      if (!to || u.protocol !== location.protocol || u.host !== location.host || dir(u.pathname) !== dir(location.pathname)) return;
      e.preventDefault(); post({ type: "shell:goto", tab: to.tab, site: u.searchParams.get("site") || "" });
    });
  }
})();
