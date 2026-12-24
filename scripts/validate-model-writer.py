#!/usr/bin/env python3
"""Validate real GUI/API model-writer contention, rejection, recovery and adapters.

Single-catalogue build: the product model (visionpsy2-490m) is the only
provisionable entry, so both writer directions use it. The GUI direction
deletes the weight and lets the app re-download it at startup while an API
pull must be rejected (409). The API direction holds the writer with a real
transfer while the GUI's startup EnsureModel must fail closed (BUSY) instead
of reaching a false-ready state.
"""

import argparse
import concurrent.futures
import hashlib
import json
import threading
from pathlib import Path

from console_test import Console, fixture, settings

MODEL_FILE = "VisionPsy2-490M-q4_k_m-imat.gguf"
MODEL_SHA = "4a4e4740e1867d54acaa0d1a2eb189c08e30e1a63a29ee93cd4e0da9116595be"
BUSY = "another model write is in progress"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model-backup", type=Path, required=True)
    args = parser.parse_args()
    assert hashlib.sha256(args.model_backup.read_bytes()).hexdigest() == MODEL_SHA
    console = Console(args.out)
    chat_dir = "models\\visionpsy2-490m"
    cid = "ap-writer-probe"
    proof = {}
    try:
        console.preserve(".complete", chat_dir)
        console.preserve("adapter.gguf", chat_dir)
        console.setup(
            [
                {"op": "load_chat", "id": cid},
                {
                    "op": "send",
                    "text": "Say hello in one short sentence.",
                    "timeout_s": 180,
                },
                {"op": "mark", "label": "gui-finished", "timeout_s": 120},
                {"op": "quit"},
            ],
            settings(),
        )
        fixture(console, cid, [])
        # The original weight is independently pinned and backed up. Force a
        # real remote GUI transfer so overlap is observable, not a timed guess.
        console.command("delete-file", console.pfn, MODEL_FILE, chat_dir)
        if console.original[("adapter.gguf", chat_dir)] is None:
            console.put("adapter.gguf", b"owned writer probe adapter", chat_dir)
        stage = "writer-probe.part"
        assert console.fetch(stage, chat_dir, optional=True) is None
        console.put(stage, b"owned writer probe staging", chat_dir)
        marker = console.fetch(".complete", chat_dir)
        adapter = console.fetch("adapter.gguf", chat_dir)
        console.command("start-app", console.pfn)
        console.wait(lambda: "[downloader] writer acquired: download" in console.log())
        # Listen can come up slightly after the GUI starts its transfer.
        console.wait(lambda: "api: listening" in console.log())
        code, same_model = console.api(
            "/api/pull", {"model": "visionpsy2-490m", "stream": False}
        )
        assert code == 409 and same_model.get("error") == BUSY, (code, same_model)
        proof["same_model_gui_api_rejected"] = same_model
        code, streamed = console.api_stream("/api/pull", {"model": "visionpsy2-490m"})
        assert code == 200 and streamed[-1].get("error") == BUSY, (code, streamed)
        assert not any(x.get("status") == "success" for x in streamed)
        proof["streamed_busy_error"] = streamed
        code, rejected = console.api(
            "/api/pull", {"model": "visionpsy2-490m", "stream": False}
        )
        assert code == 409 and rejected.get("error") == BUSY, (code, rejected)
        assert console.fetch(".complete", chat_dir) == marker
        assert console.fetch("adapter.gguf", chat_dir) == adapter
        assert console.fetch(stage, chat_dir) == b"owned writer probe staging"
        proof["gui_writer_api_rejected"] = rejected
        console.wait(
            lambda: (
                console.fetch("autopilot-mark.txt", optional=True) == b"gui-finished"
            ),
            600,
        )
        downloaded = console.fetch(MODEL_FILE, chat_dir)
        assert hashlib.sha256(downloaded).hexdigest() == MODEL_SHA
        proof["gui_download_sha256"] = MODEL_SHA
        # Admission must recover once the real GUI completion callback fires.
        code, recovered = console.api(
            "/api/pull", {"model": "visionpsy2-490m", "stream": False}
        )
        assert code == 200 and recovered.get("status") == "success", recovered
        assert console.fetch("adapter.gguf", chat_dir) == adapter
        proof["after_gui_recovery"] = recovered
        (console.out / "gui-writer-device.log").write_text(console.log())
        console.delete("autopilot-mark.txt")
        console.wait(
            lambda: console.fetch("autopilot-done.txt", optional=True) == b"ok"
        )

        # Reverse the ownership: the API performs a real transfer while the GUI
        # starts with the weight missing and its startup EnsureModel asks to
        # provision the same model (the Settings selection path shares it).
        console.command("delete-file", console.pfn, MODEL_FILE, chat_dir)
        progress = threading.Event()

        def on_event(event):
            if event.get("completed", 0) > 0:
                progress.set()

        with concurrent.futures.ThreadPoolExecutor() as pool:
            active = pool.submit(
                console.api_stream, "/api/pull", {"model": "visionpsy2-490m"}, on_event
            )
            assert progress.wait(60), "API download did not produce progress"
            assert not active.done(), "API transfer finished before GUI admission"
            console.command("start-app", console.pfn)
            # The GUI's startup EnsureModel is a GUI error, not a false-ready
            # state: the writer is held by the API transfer, so the GUI must
            # log the BUSY refusal instead of completing a download of its own.
            console.wait(lambda: "EnsureModel: download failed: " + BUSY in console.log())
            code, result = active.result()
            assert code == 200 and result[-1].get("status") == "success", (code, result)
            assert (
                hashlib.sha256(console.fetch(MODEL_FILE, chat_dir)).hexdigest()
                == MODEL_SHA
            )
            proof["api_writer_gui_rejected"] = True
            proof["api_completed_after_gui_rejection"] = result
        (console.out / "api-writer-device.log").write_text(console.log())
        code, retry = console.api("/api/pull", {"model": "visionpsy2-490m", "stream": False})
        assert code == 200 and retry.get("status") == "success", retry
        proof["after_api_recovery"] = retry
        # Simultaneous API pulls may serialize in WinRT. Both must complete
        # successfully or explicitly conflict; no corrupted file or false result.
        with concurrent.futures.ThreadPoolExecutor() as pool:
            jobs = [
                pool.submit(
                    console.api, "/api/pull", {"model": "visionpsy2-490m", "stream": False}
                )
                for _ in range(2)
            ]
            results = [job.result() for job in jobs]
        for code, body in results:
            assert (code == 200 and body.get("status") == "success") or (
                code == 409 and isinstance(body.get("error"), str)
            ), (code, body)
        proof["simultaneous_api_results"] = results
        console.guard()
        (console.out / "writer-proof.json").write_text(
            json.dumps(proof, indent=2) + "\n"
        )
        print(
            "Model writer: PASS (both GUI/API directions, unchanged rejection files, recovery, adapter)"
        )
    finally:
        (console.out / "final-device.log").write_text(console.log())
        console.command("stop-app", console.pfn)
        # Restore the independently pinned weight even if any live trial fails.
        console.command(
            "upload-file", args.model_backup, console.pfn, chat_dir, MODEL_FILE
        )
        console.restore()


if __name__ == "__main__":
    main()