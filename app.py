"""Hugging Face Spaces / standalone entrypoint for LunarSFS Studio."""

from __future__ import annotations

import os
from pathlib import Path

from lunarsfs.webapp import run_webapp


if __name__ == "__main__":
    port = int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", "7860")))
    host = os.environ.get("HOST", "0.0.0.0")
    run_webapp(host=host, port=port, work_dir=Path(__file__).resolve().parent)
