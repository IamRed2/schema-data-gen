"""Run the generation CLI and save model calls for harness diagnostics."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from schema_generator import llama_server_backend
from schema_generator.cli import main


def run(trace_path):
    original = llama_server_backend.load_server_backend
    with trace_path.open("x", encoding="utf-8") as trace:
        @contextmanager
        def traced_backend(*args, **kwargs):
            with original(*args, **kwargs) as generate:
                def traced(request, seed, **options):
                    started = perf_counter()
                    row = {key: request.get(key) for key in ("path", "context", "previous_validation_error")}
                    row["seed"] = seed
                    try:
                        row["response"] = generate(request, seed, **options)
                        return row["response"]
                    except (RuntimeError, ValueError) as exc:
                        row["error"] = str(exc)
                        raise
                    finally:
                        row["seconds"] = round(perf_counter() - started, 4)
                        print(json.dumps(row, ensure_ascii=False), file=trace, flush=True)
                yield traced
        llama_server_backend.load_server_backend = traced_backend
        try:
            main()
        finally:
            llama_server_backend.load_server_backend = original


if __name__ == "__main__":
    run(Path(sys.argv.pop(1)))
