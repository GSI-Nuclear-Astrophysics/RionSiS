"""Reproduce the 72Ge analysis: RionSiS notebook (single injections to RionDS input), then RionDS, then comparison
with expected_values.json.

Usage:
    python run_72ge.py --data-long LONG.npy --data-short SHORT.npy [--out results]

Requires the packages rionsis and rionds, jupyter_client and ipykernel. The raw IQ files are not part of the
repository. Both settings run in parallel; the run is deterministic and takes about 20 minutes.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jupyter_client.manager import start_new_kernel

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "72Ge_analysis.ipynb"
EXPECTED = json.loads((HERE / "expected_values.json").read_text())


def run_notebook(setting, data_file, out):
    work = out / "work"
    inputs = out / "rionds_in"
    work.mkdir(parents=True, exist_ok=True)
    inputs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RIONSIS_DATASET=setting, RIONSIS_OUT=str(inputs), RIONSIS_DATA=str(data_file))
    nb = json.loads(NOTEBOOK.read_text())
    km, kc = start_new_kernel(kernel_name="python3", cwd=str(work), env=env)
    kc.execute_interactive("%matplotlib agg", timeout=60)
    errors = []
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        outputs = []

        def hook(msg):
            kind, content = msg["msg_type"], msg["content"]
            if kind == "stream":
                outputs.append({"output_type": "stream", "name": content["name"], "text": content["text"]})
            elif kind == "error":
                outputs.append({"output_type": "error", "ename": content["ename"], "evalue": content["evalue"],
                                "traceback": content["traceback"]})

        reply = kc.execute_interactive("".join(cell["source"]), output_hook=hook, timeout=None, allow_stdin=False)
        cell["outputs"] = outputs
        if reply["content"]["status"] == "error":
            errors.append(i)
        print(f"[{setting}] cell {i} done", flush=True)
    km.shutdown_kernel()
    (out / f"72Ge_analysis_{setting}_executed.ipynb").write_text(json.dumps(nb, indent=1))
    return nb, errors


def run_rionds(setting, out):
    tag = setting[3:]
    toml_file = out / "rionds_in" / f"simparams_72ge_{tag}.toml"
    text = toml_file.read_text()
    text = re.sub(r'exp_data_file\s*=\s*"[^"]*"', f'exp_data_file = "{out}/rionds_in/exp_72ge_{tag}.npz"', text)
    text = re.sub(r'output_path\s*=\s*"[^"]*"', f'output_path = "{out}/rionds_out"', text)
    text = re.sub(r'(output_tag\s*=\s*"[^"]*")', r'\1\nfigure_formats = ["png", "svg"]', text)
    toml_file.write_text(text)
    with open(out / "rionds_log.txt", "w") as log:
        subprocess.run([sys.executable, "-m", "rionds", str(toml_file)], stdout=log, stderr=subprocess.STDOUT, check=True)
    return (out / "rionds_out" / f"72ge_{tag}_summary.txt").read_text()


def parse(nb, summary):
    text = "".join(o.get("text", "") for c in nb["cells"] if c["cell_type"] == "code" for o in c["outputs"]
                   if o["output_type"] == "stream")
    lines = text.split("\n")
    inputs = [x for x in lines if x.startswith("INPUTS")][-1]
    tau = [x for x in lines if "τ = " in x and "fit from" in x][-1]
    real = [x for x in lines if "σ_fit real" in x][-1]

    def get(pattern, string):
        return re.search(pattern, string).group(1)

    values = {"A1": get(r"A1 = (\S+ ± \S+)", inputs), "sigma0": get(r"σ0 = (\S+) A1", inputs),
              "k": get(r"k = (\S+) A1", inputs), "I0": get(r"I0 = (\S+)", inputs),
              "mu": get(r"μ = (\S+ ± \S+)", inputs), "tau": get(r"τ = (\S+) ms", tau),
              "sigma_fit_real": get(r"σ_fit real (\S+) ms", real)}
    values["rionds"] = {
        "sigma_true": get(r"σ_true  \(std of τ\)\s+(\S+) ms", summary),
        "sigma_fit": get(r"σ_fit   \(mean fit error\)\s+(\S+ ± \S+) ms", summary),
        "sigma_mle": get(r"σ_MLE   \(unbinned, same decays\)\s*(\S+) ms", summary),
        "rho": get(r"ρ = σ_true / σ_fit\s+(\S+ ± \S+) \(MC\)", summary),
        "sigma_corr": get(r"σ_corr = σ_fit\(real\) × ρ = (\S+) ms", summary),
        "T12": get(r"T½ \(rest\) = (\S+ ± \S+) ms", summary)}
    return values


def one(args):
    setting, data_file, out = args
    nb, errors = run_notebook(setting, data_file, out)
    return setting, errors, parse(nb, run_rionds(setting, out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-long", required=True, type=Path, help="raw IQ file, long setting (.npy)")
    ap.add_argument("--data-short", required=True, type=Path, help="raw IQ file, short setting (.npy)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="output folder")
    a = ap.parse_args()
    out = a.out.resolve()
    jobs = [("ge_long", a.data_long.resolve(), out / "ge_long"), ("ge_short", a.data_short.resolve(), out / "ge_short")]
    t0, ok = time.time(), True
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(one, jobs))
    report = [f"72Ge analysis, {time.strftime('%Y-%m-%d %H:%M')}"]
    for setting, errors, values in results:
        report += ["", f"== {setting}   (notebook cells with errors: {errors or 'none'})"]
        ok &= not errors
        for key, val in values.items():
            pairs = val.items() if key == "rionds" else [(key, val)]
            for name, found in pairs:
                expected = EXPECTED[setting]["rionds"][name] if key == "rionds" else EXPECTED[setting][key]
                same = expected == found
                ok &= same
                report.append(f"  {name:16s} {found:>16s}   expected {expected:>16s}   {'OK' if same else 'DIFFERENT'}")
    report += ["", "ALL QUANTITIES IDENTICAL TO THE EXPECTED VALUES" if ok else "SOME QUANTITIES DIFFER",
               f"({time.time() - t0:.0f} s)"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
