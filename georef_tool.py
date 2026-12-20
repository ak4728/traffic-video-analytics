"""Open the pages (index.html, on its Georeference tab) in your browser, able to save.

    .venv\\Scripts\\python.exe georef_tool.py
    .venv\\Scripts\\python.exe georef_tool.py "Aldrich Rd"

Serves this folder on http://127.0.0.1:8791 only (not reachable from other machines)
and lets the Georeference tab save your control points straight to "<street> georef.json":
the one georeference every script and page of that street uses. Every other tab works here too.
Ctrl+C to stop.
"""
import http.server
import json
import sys
import webbrowser
from urllib.parse import parse_qs, quote, urlsplit
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PORT = 8791  # the next few ports are tried if this one is taken


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # always pick up fresh analysis output
        super().end_headers()

    def do_POST(self):
        url = urlsplit(self.path)
        site = parse_qs(url.query).get("site", [""])[0]
        # only streets that already have an output folder; this also keeps the name from escaping the project
        if url.path != "/save" or not site or site != Path(site).name or not (ROOT / "out" / site).is_dir():
            return self.send_error(404)
        try:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert isinstance(data.get("pairs"), list)
        except Exception:
            return self.send_error(400, "expected georef JSON")
        (ROOT / f"{site} georef.json").write_text(json.dumps(data, indent=2))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok":true}')
        print(f"saved {site} georef.json ({len(data['pairs'])} control points)")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    for port in range(PORT, PORT + 10):
        try:
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    else:
        raise SystemExit(f"no free port in {PORT}-{PORT + 9}")
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    url = f"http://127.0.0.1:{port}/index.html" + (f"?site={quote(names[0])}" if names else "") + "#georef"
    print(f"georef tool: {url}   (Ctrl+C to stop)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
