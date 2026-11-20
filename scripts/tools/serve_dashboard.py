import html
import io
import json
import socket
import threading
import time
import traceback
import zipfile
from datetime import UTC, datetime
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import yaml
from pydantic import Field
from pydantic_settings import CliApp

from enveda_casmi.cli import CLISettings, describe
from enveda_casmi.kaggle import COMPETITION

LEDGER = Path("docs/validation/submissions.yaml")
REFRESH_SECONDS = 300
RETRY_SECONDS = 60
MATCH_SECONDS = 30
PLOTLY = "https://cdnjs.cloudflare.com/ajax/libs/plotly.js/3.0.1/plotly.min.js"
TEMPLATE = Path(__file__).with_name("dashboard.html")


class DashboardCLI(CLISettings):
    model_config = describe(
        "Serve the project dashboard: a Submissions tab with the public score evolution against the leaderboard, "
        "each submission's gain over the one it builds on and what it adds (docs/validation/submissions.yaml joined "
        "to the live Kaggle submissions), and the public leaderboard distribution with our rank; rebuilt from "
        "Kaggle at most every 5 minutes on request and written to --output"
    )

    hosts: list[str] = Field(
        default=["127.0.0.1"],
        description="Addresses to bind, e.g. 127.0.0.1 and the Tailscale IPv4",
    )
    port: int = Field(default=8766, gt=0, lt=65536, description="Port")
    output: Path = Field(
        default=Path("outputs/dashboard/index.html"),
        description="Where the latest page is written",
    )

    def cli_cmd(self) -> None:
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        page = Page(api, self.output)
        page.get()
        servers = [serve(host, self.port, page) for host in self.hosts]
        for server in servers[1:]:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        for host in self.hosts:
            print(f"http://{f'[{host}]' if ':' in host else host}:{self.port}/", flush=True)
        servers[0].serve_forever()


def stamp(value) -> str:
    return value.strftime("%Y-%m-%d %H:%M:%S") if isinstance(value, datetime) else str(value)[:19]


def clock_gap(ledger: str, kaggle: str) -> float | None:
    seconds = (datetime.fromisoformat(ledger) - datetime.fromisoformat(kaggle)).total_seconds()
    hours = round(seconds / 3600)
    gap = abs(seconds - hours * 3600)
    return gap if abs(hours) <= 2 and gap <= MATCH_SECONDS else None


def kaggle_state(api) -> tuple[list[dict], dict]:
    submissions = [
        {
            "submitted": stamp(item.date),
            "status": str(item.status).rsplit(".", 1)[-1].lower(),
            "score": float(item.public_score) if item.public_score else None,
            "description": item.description,
            "error": item.error_description or "",
        }
        for item in api.competition_submissions(COMPETITION, page_size=100)
    ]
    with TemporaryDirectory() as folder:
        api.competition_leaderboard_download(COMPETITION, folder, quiet=True)
        archive = zipfile.ZipFile(next(Path(folder).glob("*.zip")))
        board = pl.read_csv(io.BytesIO(archive.read(archive.namelist()[0])), encoding="utf8-lossy")
    board = board.rename({name: name.lstrip("\ufeff") for name in board.columns})
    board = board.filter(pl.col("Rank") > 0).sort("Rank")
    user = api.get_config_value(api.CONFIG_NAME_USER)
    ours = board.filter(pl.col("TeamMemberUserNames").str.split(",").list.contains(user))
    return submissions, {
        "scores": board["Score"].to_list(),
        "teams": board.height,
        "leader": board["Score"].max(),
        "leaderName": board["TeamName"][0],
        "median": board["Score"].median(),
        "rank": ours["Rank"][0] if ours.height else None,
        "ours": ours["Score"][0] if ours.height else None,
    }


def payload(api) -> dict:
    ledger = yaml.safe_load(LEDGER.read_text(encoding="utf-8"))
    submissions, board = kaggle_state(api)
    for entry in ledger:
        entry["submitted"] = stamp(entry["submitted"])
    pairs = sorted(
        (gap, i, j)
        for i, entry in enumerate(ledger)
        for j, item in enumerate(submissions)
        if (gap := clock_gap(entry["submitted"], item["submitted"])) is not None
    )
    matched = {}
    for _, i, j in pairs:
        if i not in matched and j not in matched.values():
            matched[i] = j
    entries = [
        {**entry, **(submissions[matched[i]] if i in matched else {"status": "missing", "score": None})}
        for i, entry in enumerate(ledger)
    ]
    entries += [
        {"number": None, "kind": "unannotated", "title": "Not in the ledger", "adds": item["description"], **item}
        for j, item in enumerate(submissions)
        if j not in matched.values()
    ]
    entries.sort(key=lambda item: item["submitted"])
    return {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "competition": COMPETITION,
        "entries": entries,
        "board": board,
    }


def render(data: dict) -> bytes:
    page = TEMPLATE.read_text(encoding="utf-8")
    page = page.replace("__PLOTLY__", PLOTLY).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
    return page.encode("utf-8")


def banner(error: str, since: str | None) -> bytes:
    shown = f"Showing the page built {since}." if since else "No page has been built yet."
    return (
        '<div style="background:#3a1f1f;color:#ffd7d7;border-left:6px solid #f07a7a;border-radius:8px;'
        'padding:10px 12px;margin:0 0 12px;font:13px/1.45 system-ui,sans-serif">'
        f"<b>The last rebuild failed; retrying every {RETRY_SECONDS} s.</b> {shown}"
        '<pre style="white-space:pre-wrap;overflow-wrap:anywhere;margin:6px 0 0;font-size:12px">'
        f"{html.escape(error)}</pre></div>"
    ).encode()


class Page:
    def __init__(self, api, output: Path):
        self.api = api
        self.output = output
        self.lock = threading.Lock()
        self.built = -REFRESH_SECONDS
        self.body = b""
        self.since = None
        self.error = None

    def get(self) -> bytes:
        with self.lock:
            if time.monotonic() - self.built > REFRESH_SECONDS:
                self.refresh()
            if self.error is None:
                return self.body
            if not self.body:
                return b'<!doctype html><meta charset="utf-8"><body style="background:#1a1a19;padding:16px">' + banner(
                    self.error, None
                )
            return self.body.replace(b"<body>", b"<body>" + banner(self.error, self.since), 1)

    def refresh(self) -> None:
        try:
            data = payload(self.api)
        except Exception as error:
            traceback.print_exc()
            self.error = "\n".join(f"{type(error).__name__}: {error}".splitlines()[:6])
            self.built = time.monotonic() - REFRESH_SECONDS + RETRY_SECONDS
            return
        self.body = render(data)
        self.since = data["generated"]
        self.error = None
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_bytes(self.body)
        self.built = time.monotonic()


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, page: Page, **kwargs):
        self.page = page
        super().__init__(*args, **kwargs)

    def do_GET(self):
        if self.path.split("?")[0] not in ("/", "/index.html"):
            self.send_error(404)
            return
        body = self.page.get()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


def serve(host: str, port: int, page: Page) -> ThreadingHTTPServer:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    server = type("Server", (ThreadingHTTPServer,), {"address_family": family})
    return server((host, port), partial(Handler, page=page))


if __name__ == "__main__":
    CliApp.run(DashboardCLI)
