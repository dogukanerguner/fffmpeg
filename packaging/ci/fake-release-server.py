#!/usr/bin/env python3
"""A stand-in for github.com/<owner>/<repo>/releases, used to test install.sh and
install.ps1 against packages that have not been published.

    fake-release-server.py DIR TAG [PORT]

Serves the files in DIR at /download/TAG/<file> and redirects /latest to /tag/TAG,
the way GitHub does. Point the installers at it with FFFMPEG_BASE_URL=http://127.0.0.1:PORT.
"""
import http.server
import os
import sys


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    root = os.path.abspath(sys.argv[1])
    tag = sys.argv[2]
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 8123
    prefix = "/download/%s/" % tag

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond(body=True)

        def do_HEAD(self):
            self.respond(body=False)

        def respond(self, body):
            path = self.path.split("?", 1)[0]
            if path == "/latest":
                self.send_response(302)
                self.send_header("Location", "/tag/%s" % tag)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path == "/tag/%s" % tag:
                data = b"release page\n"
            elif path.startswith(prefix) and "/" not in path[len(prefix):] and not path[len(prefix):].startswith("."):
                try:
                    with open(os.path.join(root, path[len(prefix):]), "rb") as f:
                        data = f.read()
                except OSError:
                    self.send_error(404)
                    return
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if body:
                self.wfile.write(data)

    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
