#!/usr/bin/env python3
"""
Smoke & A/B benchmark harness for forked `cua-driver` + Gemini Decision 2.

Exercises the Decision 2 MCP tools (`decide_window`, `run_intent_plan`,
`resume_intent_plan`, `get_intent_trace`) directly against the locally compiled
`cua-driver` binary over stdio JSON-RPC (MCP 2025-06-18 / 2026-07-28),
including real-time `notifications/progress` streaming and `notifications/cancelled`.

Usage:
  python3 libs/cua-driver/scripts/decision2_smoke_bench.py --app Calculator --mode check-tools
  python3 libs/cua-driver/scripts/decision2_smoke_bench.py --app Calculator --mode probe
  python3 libs/cua-driver/scripts/decision2_smoke_bench.py --app Calculator --mode ab-criteria
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable


DEFAULT_BIN = (
    Path(__file__).resolve().parents[1] / "rust" / "target" / "debug" / "cua-driver"
)
REPO_ENV = Path(__file__).resolve().parents[3] / ".env"


def load_repo_dotenv() -> None:
    """Silently load repo-root .env for missing variables (never prints secrets)."""
    if os.environ.get("GEMINI_API_KEY") or not REPO_ENV.exists():
        return
    for raw in REPO_ENV.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


class StdioMcpClient:
    """Streaming-aware JSON-RPC client for `cua-driver mcp` over stdio."""

    def __init__(
        self,
        binary: Path,
        extra_env: dict[str, str] | None = None,
        socket_path: Path | None = None,
    ) -> None:
        env = os.environ.copy()
        env["CUA_DRIVER_EMBEDDED"] = "1"
        env.setdefault("CUA_DRIVER_RS_TELEMETRY_ENABLED", "0")
        if extra_env:
            env.update(extra_env)

        self.binary = binary
        self._owns_daemon = socket_path is None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.daemon: subprocess.Popen[bytes] | None = None

        if socket_path is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="cua-d2-sock-")
            self.socket_path = Path(self._tmpdir.name) / "driver.sock"
            self.daemon = subprocess.Popen(
                [str(binary), "serve", "--embedded", "--socket", str(self.socket_path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=env,
            )
            deadline = time.monotonic() + 10.0
            while not self.socket_path.exists():
                if self.daemon.poll() is not None:
                    err = (
                        self.daemon.stderr.read().decode("utf-8", "replace")
                        if self.daemon.stderr
                        else ""
                    )
                    raise RuntimeError(f"cua-driver serve exited early:\n{err}")
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"timed out waiting for socket {self.socket_path}")
                time.sleep(0.05)
        else:
            self.socket_path = socket_path

        self.proc = subprocess.Popen(
            [str(binary), "mcp", "--embedded", "--socket", str(self.socket_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._id = 0

    def send_notification(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self.proc.stdin is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def send_request(
        self, method: str, params: dict[str, Any] | None = None
    ) -> int:
        self._id += 1
        req_id = self._id
        req = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": method,
            "params": params or {},
        }
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        return req_id

    def read_until_response(
        self,
        req_id: int,
        on_notification: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Read JSON-RPC lines, separating interleaved notifications from the target response."""
        assert self.proc.stdout is not None
        notifications: list[dict[str, Any]] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                stderr = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(
                    f"cua-driver MCP exited before response id={req_id}. stderr:\n{stderr}"
                )
            line = line.strip()
            if not line:
                continue
            msg = json.loads(line)
            if "method" in msg and "id" not in msg:
                notifications.append(msg)
                if on_notification is not None:
                    on_notification(msg)
                continue
            if msg.get("id") == req_id:
                return msg, notifications
            # Ignore unexpected responses from other IDs if any.

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        on_notification: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        req_id = self.send_request(method, params)
        resp, notifications = self.read_until_response(req_id, on_notification=on_notification)
        resp["_notifications"] = notifications
        return resp

    def initialize(self, client_name: str = "d2-smoke-bench") -> dict[str, Any]:
        init = self.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": "0.2.0"},
            },
        )
        assert "result" in init, f"Initialize failed: {init}"
        self.send_notification("notifications/initialized", {})
        return init

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        progress_token: str | int | None = None,
        on_notification: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        params: dict[str, Any] = {"name": name, "arguments": arguments}
        if progress_token is not None:
            params["_meta"] = {"progressToken": progress_token}
        resp = self.request("tools/call", params, on_notification=on_notification)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        result = dict(resp.get("result", resp))
        notifications = resp.get("_notifications", [])
        result["_client_wall_ms"] = round(wall_ms, 1)
        result["_progress_notifications"] = [
            n for n in notifications if n.get("method") == "notifications/progress"
        ]
        return result

    def close(self) -> None:
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        if self._owns_daemon and self.daemon is not None:
            if self.daemon.poll() is None:
                self.daemon.terminate()
                try:
                    self.daemon.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.daemon.kill()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()


def cmd_list_decision_tools(client: StdioMcpClient) -> None:
    resp = client.request("tools/list")
    tools = resp["result"]["tools"]
    decision_names = {
        "run_intent_plan",
        "resume_intent_plan",
        "decide_window",
        "get_intent_trace",
    }
    found = [t["name"] for t in tools if t["name"] in decision_names]
    print(f"Total MCP tools advertised: {len(tools)}")
    print(f"Decision 2 tools present ({len(found)}/4): {sorted(found)}")
    assert len(found) == 4, f"Missing Decision 2 tools! Found: {found}"


def cmd_probe(client: StdioMcpClient, app: str) -> None:
    print(f"\n[probe] Running `decide_window` probe against app={app!r}...")
    res = client.call_tool(
        "decide_window",
        {
            "session": "d2-bench",
            "app": app,
            "screenshot_resolution": "none",
            "questions": {
                "is_ready": {
                    "type": "noul",
                    "instructions": f"Is the {app} window visible and ready for input?",
                },
                "has_error": {
                    "type": "noul",
                    "instructions": "Is there any error dialog or alert visible?",
                },
            },
        },
    )
    print(json.dumps(res.get("structuredContent", res), indent=2, ensure_ascii=False))
    print(f"Client wall time: {res['_client_wall_ms']} ms")


def build_ab_choice_steps(app: str) -> tuple[list[dict[str, Any]], str]:
    """Build real `Choice`-grounded click steps (exercising compiler.rs Choice criteria)."""
    if app.lower() == "calculator":
        seq = [
            ("s_ac", "Clear calculator (All Clear / AC button)"),
            ("s_1", "Click digit 1"),
            ("s_2", "Click digit 2"),
            ("s_plus", "Click addition (+) operator button"),
            ("s_3", "Click digit 3"),
            ("s_4", "Click digit 4"),
            ("s_eq", "Click equals (=) button"),
        ]
        steps = [
            {
                "id": sid,
                "intent": intent,
                "op": "click",
                "same_view_group": "calc_choice_ab",
                "post_action_wait": "none",
            }
            for sid, intent in seq
        ]
        return steps, "Calculator 7-step Choice grounding (AC 1 2 + 3 4 =)"
    raise SystemExit(
        f"--mode ab-criteria requires a known safe Choice target (default: Calculator), got {app!r}"
    )


def cmd_ab_criteria(client: StdioMcpClient, app: str, rounds: int = 2) -> None:
    """Compare Decision 2 Choice criteria_mode (`empty` vs `short_label`) on identical candidates."""
    steps, desc = build_ab_choice_steps(app)
    print(f"\n=== Real Choice A/B Benchmark: {desc} ({rounds} rounds each) ===")
    summary: dict[str, list[dict[str, Any]]] = {"empty": [], "short_label": []}

    # Warm-up TLS/connection with a single lightweight probe so round 1 isn't skewed by cold DNS/TLS.
    for r in range(rounds):
        for mode in ("empty", "short_label"):
            token = f"ab-{mode}-r{r + 1}"
            run_id = f"ab-choice-{mode}-r{r + 1}-{int(time.time() * 1000)}"
            res = client.call_tool(
                "run_intent_plan",
                {
                    "session": "ab-choice-bench",
                    "client_run_id": run_id,
                    "app": app,
                    "policy": {
                        "pacing": "turbo",
                        "criteria_mode": mode,
                        "auto_act_confidence": 0.70,
                        "confirm_threshold": 0.40,
                    },
                    "steps": steps,
                },
                progress_token=token,
            )
            sc = res.get("structuredContent", res)
            tel = sc.get("telemetry", {})
            ledger = sc.get("step_ledger", [])
            confs = [
                float(s["confidence"])
                for s in ledger
                if s.get("confidence") is not None
            ]
            row = {
                "round": r + 1,
                "status": sc.get("status"),
                "steps_succeeded": sum(1 for s in ledger if s.get("status") == "succeeded"),
                "steps_total": len(steps),
                "decision_calls": tel.get("decision_calls"),
                "vision_used": (sc.get("decision_signals") or {}).get("vision_used"),
                "decision_input_tokens": tel.get("decision_input_tokens"),
                "observe_ms": tel.get("observe_ms"),
                "decision_api_ms": tel.get("decision_api_ms"),
                "driver_act_ms": tel.get("driver_act_ms"),
                "total_wall_ms": tel.get("total_wall_ms"),
                "client_wall_ms": res["_client_wall_ms"],
                "min_confidence": round(min(confs), 4) if confs else None,
                "avg_confidence": round(sum(confs) / len(confs), 4) if confs else None,
                "progress_frames": len(res["_progress_notifications"]),
                "estimated_cost_usd": round(float(tel.get("estimated_cost_usd") or 0.0), 7),
            }
            summary[mode].append(row)
            print(f"[{mode:11s} r{r + 1}] {json.dumps(row, ensure_ascii=False)}")

    print("\n=== A/B Summary (averages across rounds) ===")
    for mode, rows in summary.items():
        n = len(rows)
        avg_in = sum((r["decision_input_tokens"] or 0) for r in rows) / n
        avg_dec_ms = sum((r["decision_api_ms"] or 0) for r in rows) / n
        avg_wall_ms = sum((r["client_wall_ms"] or 0) for r in rows) / n
        avg_cost = sum((r["estimated_cost_usd"] or 0.0) for r in rows) / n
        valid_min = [r["min_confidence"] for r in rows if r["min_confidence"] is not None]
        valid_avg = [r["avg_confidence"] for r in rows if r["avg_confidence"] is not None]
        min_c = min(valid_min) if valid_min else 0.0
        avg_c = (sum(valid_avg) / len(valid_avg)) if valid_avg else 0.0
        ok = sum(
            1
            for r in rows
            if r["status"] == "completed" and r["steps_succeeded"] == r["steps_total"]
        )
        print(
            f"  {mode:11s}: pass={ok}/{n}, avg_input_tokens={avg_in:.1f}, "
            f"avg_decision_ms={avg_dec_ms:.1f}, avg_wall_ms={avg_wall_ms:.1f}, "
            f"min_conf={min_c:.4f}, avg_conf={avg_c:.4f}, avg_cost=USD {avg_cost:.6f}"
        )


def main() -> None:
    load_repo_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    parser.add_argument("--app", default="Calculator")
    parser.add_argument(
        "--mode",
        choices=["check-tools", "probe", "ab-criteria"],
        default="check-tools",
    )
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    if not args.bin.exists():
        print(
            f"Binary not found: {args.bin}\nRun `cargo build -p cua-driver` first.",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.mode != "check-tools" and not os.environ.get("GEMINI_API_KEY"):
        print(
            "Set GEMINI_API_KEY (or add it to repo .env) before running live modes.",
            file=sys.stderr,
        )
        sys.exit(2)

    client = StdioMcpClient(args.bin)
    try:
        client.initialize()
        cmd_list_decision_tools(client)
        if args.mode == "probe":
            cmd_probe(client, args.app)
        elif args.mode == "ab-criteria":
            cmd_ab_criteria(client, args.app, rounds=args.rounds)
    finally:
        client.close()


if __name__ == "__main__":
    main()
