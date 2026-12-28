"""Record one supervised low-stiffness gravity-balance trial from the current HOLD."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose", required=True, help="Label for this manually positioned pose")
    parser.add_argument("--hand-guide", action="store_true", help="Use saved MIT gains for supervised hand guiding")
    parser.add_argument("--duration", type=float,
                        help="Seconds, stationary 0.5–3 (default 2), hand guide 0.5–60 (default 20)")
    parser.add_argument("--confirm-supervised", action="store_true",
                        help="Confirm an operator is present with a clear test area and accessible stop")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.confirm_supervised:
        parser.error("Confirm the supervised hardware trial before starting")
    duration = args.duration if args.duration is not None else (20 if args.hand_guide else 2)
    if not .5 <= duration <= (60 if args.hand_guide else 3):
        parser.error("Duration is outside the selected mode's range")
    output = args.output or (Path(__file__).resolve().parents[1] / "runtime" / "diagnostics" /
                             f"gravity-balance-{datetime.now():%Y%m%d-%H%M%S-%f}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        base = "http://127.0.0.1:8765/api/diagnostics/gravity-balance"
        request = Request(base,
                          data=json.dumps({"pose_label": args.pose, "duration_s": duration,
                                           "mode": "hand_guide" if args.hand_guide else "stationary",
                                           "confirm_supervised": True}).encode(),
                          headers={"Content-Type": "application/json"})
        trial_id = None
        try:
            with urlopen(request, timeout=5) as response:
                trial_id = json.load(response)["data"]["trial_id"]
            deadline = time.monotonic() + duration + 30
            while True:
                with urlopen(f"{base}?{urlencode({'trial_id': trial_id})}", timeout=5) as response:
                    job = json.load(response)["data"]
                if job["status"] == "finished":
                    result = job["result"]
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("观察任务仍在运行，HOLD 尚未确认")
                time.sleep(.15)
        except HTTPError as exc:
            message = exc.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(message).get("error") or message
            except (ValueError, AttributeError):
                detail = message
            result = {"ok": False, "reason": detail or str(exc.reason), "http_status": exc.code}
        except (URLError, TimeoutError) as exc:
            result = {"ok": False, "reason": f"控制服务通信失败：{exc}"}
        if trial_id is not None:
            result["trial_id"] = trial_id
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    if result["ok"]:
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    else:
        status = f"（HTTP {result['http_status']}）" if "http_status" in result else ""
        print(f"重力平衡实验未完成{status}：{result['reason']}", file=sys.stderr)
        if "hold_confirmed" in result:
            hold = {True: "是", False: "否", None: "无确认结果"}[result["hold_confirmed"]]
            print(f"HOLD 已确认：{hold}", file=sys.stderr)
    print(output)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
