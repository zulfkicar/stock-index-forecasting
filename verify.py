"""Run the study from empty outputs in a fresh Python kernel, with optional save."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def main():
    if sys.platform == "win32" and sys.version_info < (3, 14):
        # Give ZeroMQ add_reader support without a background selector thread.
        import asyncio
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="folder with KSE100 and KMI30 exports")
    parser.add_argument("--inputs-only", action="store_true", help="validate exports without training")
    parser.add_argument("--save", action="store_true", help="refresh the real-data notebook")
    args = parser.parse_args()
    if args.save and not args.dataset:
        parser.error("saving requires historical exports")
    if args.inputs_only:
        if not args.dataset or args.save:
            parser.error("--inputs-only requires --dataset and cannot save")
        from history import history
        levels = history(args.dataset)
        print(f"PASS | {len(levels)} paired dates and both close series match the saved study")
        return
    import nbformat
    from nbclient import NotebookClient
    here = Path(__file__).resolve().parent
    path = here / "study.ipynb"
    book = nbformat.read(path, as_version=4)
    cells = [cell for cell in book.cells if cell.cell_type == "code"]
    for cell in cells:
        cell.outputs = []
        cell.execution_count = None
        cell.metadata = {}
    os.environ.pop("INDEX_FORECAST_DATA", None)
    if args.dataset:
        os.environ["INDEX_FORECAST_DATA"] = str(args.dataset.resolve(strict=True))
    with TemporaryDirectory(dir=here) as tmp:
        for key in ("IPYTHONDIR", "MPLCONFIGDIR", "JUPYTER_CONFIG_DIR", "JUPYTER_DATA_DIR",
                    "JUPYTER_RUNTIME_DIR", "TEMP", "TMP", "XDG_CACHE_HOME"):
            os.environ[key] = tmp
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
            os.environ[key] = "1"
        os.environ["MPLBACKEND"] = "Agg"
        os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
        client = NotebookClient(book, kernel_name="python3", timeout=1200, record_timing=False)
        client.execute(cwd=str(here))
    nbformat.validate(book)
    assert [c.execution_count for c in cells] == list(range(1, len(cells) + 1))
    outputs = [o for c in cells for o in c.outputs]
    assert not any(o.output_type == "error" or o.get("name") == "stderr" for o in outputs)
    images = [o.data["image/png"] for o in outputs if "image/png" in o.get("data", {})]
    assert len(images) == 16 and len(set(images)) == 16 and all(len(img) > 10000 for img in images)
    mode = "MARKET" if args.dataset else "SYNTHETIC"
    streams = "".join(o.get("text", "") for o in outputs)
    assert "Forecast calendar verified:" in streams and "Adaptive blend" in streams
    expected = 246 if args.dataset else 262
    assert f"PASS | {mode} | {expected} paired targets per series" in streams
    assert "Test         2024-01-01 to 2024-12-31" in streams
    assert "Passed timing, scale and inverse-transform checks." in streams
    assert "Maximum hidden-state discrepancy" in streams
    assert streams.count("Rolling 20") == streams.count("Train mean") == 2
    assert "Last close used" in streams and "Target close" in streams
    if args.dataset:
        import re
        for key, model, expected_mae in [("KSE100","Zero",82.9192),("KSE100","LSTM",80.9902),
                                         ("KMI30","Zero",97.6048),("KMI30","LSTM",96.5707),
                                         ("KSE100","Rolling 20",82.03),("KMI30","Rolling 20",98.20)]:
            table = streams.split("Test results",1)[1]
            match = re.search(rf"^ *{key}\s+{model}\s+([\d.]+)", table, re.M)
            assert match and abs(float(match[1])-expected_mae) < .02
    serialized = nbformat.writes(book)
    for private in (str(Path.home()), str(here), str(sys.prefix), os.environ.get("INDEX_FORECAST_DATA")):
        if private:
            assert private.replace("\\", "/").lower() not in serialized.replace("\\\\", "/").lower()
    if args.save:
        nbformat.write(book, path)
    print(streams)
    print(f"Verified {len(cells)} cells and {len(images)} figures in a fresh kernel.")


if __name__ == "__main__":
    main()
