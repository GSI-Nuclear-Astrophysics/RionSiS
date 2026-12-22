# RionSiS

Single-ion analysis of Schottky data from ion storage rings. RionSiS turns raw IQ recordings of single
injections into everything needed to measure an isomer half-life with the Schottky noise-power add-up technique,
and writes the input of the companion code [RionDS](https://github.com/GSI-Nuclear-Astrophysics/RionDS), which
gives the true statistical uncertainty of the fitted lifetime.

## What it does

1. **Spectrogram and band signal** (`rionsis.io`, `rionsis.levels.spectral`, `rionsis.levels.bands`): short-time Fourier
   transform with the window equal to the time bin, integrated power of the isomer band minus a far background band,
   normalisation to the noise of the ground-state bins, exclusion of bad and noisy injections.
2. **Single-ion level A1** (`rionsis.levels.calibration`): mixture expectation-maximisation of the per-bin intensity,
   with the bias removed by a recovery test on simulated data with known A1.
3. **Staircase fit and noise model** (`rionsis.levels.staircase`, `rionsis.levels.noise_calibration`): exact monotonic
   integer staircase of every injection and the plateau noise `sigma(N)^2 = sigma0^2 + (k N)^2` in units of A1.
4. **Add-up curve**: exponential fit `A exp(-t/tau) + C` of the summed band intensity, with error bars from the noise
   model and an injection bootstrap.
5. **RionDS input**: the single-ion parameters, the measured add-up curve and the fit error are written to a
   parameter file (`.toml`) and `.npz` file for RionDS.
6. Optional: decay-time statistics of single decays (`rionsis.halflife`), simulation of staircase data
   (`rionsis.simulation`) and self tests (`rionsis.validation`).

## Installation

```
git clone https://github.com/GSI-Nuclear-Astrophysics/RionSiS.git
cd RionSiS
pip install ".[plotting]"
```

Python 3.10 or newer; numpy and scipy are required, matplotlib for the plots. The example workflow additionally
needs jupyter_client, ipykernel and [RionDS](https://github.com/GSI-Nuclear-Astrophysics/RionDS).
Run the tests with `pip install ".[dev]"` and `pytest`.

## Input data

A NumPy object array (`.npy`). Each entry is a dictionary with the keys `filename`, `data` (complex IQ samples of
one injection) and `fs` (sampling rate in Hz). The raw data of the 72Ge measurement are not part of this repository.

## Example: 72Ge isomer

[examples/72Ge_analysis.ipynb](examples/72Ge_analysis.ipynb) is the complete analysis of the 72Ge isomer for the long
and the short setting. All settings (band, background, window, bad injections) are in its first code cell, the data
set is chosen with the environment variables `RIONSIS_DATASET` (`ge_long` or `ge_short`), `RIONSIS_DATA` (raw file) and
`RIONSIS_OUT` (output folder). To run both settings and RionDS and compare with the published numbers:

```
pip install rionds   # or install RionDS from its repository
python examples/run_72ge.py --data-long LONG.npy --data-short SHORT.npy --out results
```

It takes about 20 minutes, is deterministic and reports `ALL QUANTITIES IDENTICAL TO THE EXPECTED VALUES` when
the numbers of [examples/expected_values.json](examples/expected_values.json) are reproduced. For your own isotope
copy the notebook and change the settings dictionary.

## Package layout

| Module | Content |
|---|---|
| `rionsis.io` | loading of IQ files |
| `rionsis.levels` | spectrogram, band integration, A1 calibration, staircase fit, noise calibration |
| `rionsis.halflife` | decay events and truncated-geometric maximum-likelihood half-life |
| `rionsis.simulation` | simulated decays, noise bootstrap, window response |
| `rionsis.physics` | decay law and noise model |
| `rionsis.plotting` | figures |
| `rionsis.validation` | self tests |

## Citation

See [CITATION.cff](CITATION.cff).

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
