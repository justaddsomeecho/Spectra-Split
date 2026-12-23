# Spectra-Split

Spectra-Split is a desktop application for comparing how accurately different
methods predict temperature from spectra. It splits measurements into training
and test sets so you can see how prediction errors vary across splits.

Compare luminescence intensity ratio (LIR) calibration, multiple linear
regression (MLR), and partial least squares (PLS) regression. Inspect individual
predictions, compare mean absolute errors, or export the training and test
sets as CSV files.

## Get started on Windows

1. [Download 0.9 Beta for Windows x64](https://github.com/justaddsomeecho/Spectra-Split/releases/download/v0.9-beta/Spectra-Split-0.9-beta-win64.zip) and extract the entire ZIP.
2. Open `Spectra-Split.exe` inside the `Spectra-Split` folder.
3. Select your CSV, choose the temperature units and split settings, then click **Run analysis**.

## Input format

Leave the top-left cell blank. Put at least six temperatures across the first
row and wavelengths in increasing order down the first column. Each remaining
column contains the measured intensities for the temperature at its top.
