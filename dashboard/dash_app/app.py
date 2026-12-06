"""Serve the same three dashboard views as GitHub Pages."""
import os
from pathlib import Path

from flask import Flask

SITE = Path(__file__).resolve().parents[1] / "static_site"
app = Flask(__name__, static_folder=str(SITE), static_url_path="")
server = app


@app.get("/")
def home():
    return app.send_static_file("index.html")


if __name__ == "__main__":
    app.run(port=int(os.environ.get("PORT", 8050)), debug=False)
