AI Usage Documentation

1. AI Tools Used:
- Tools: Gemini, Claude.
- Purpose: structure organization and help with script

2. Tasks Delegated to AI:
- Q1 (Neural Spikes): how to structure the regular/irregular/bursting models, troubleshooting `matplotlib` raster plot formatting and the statistics.
- Q2 (Laptop EDA): understanding the data, statistics.

3. Examples of Important AI-Generated Code or Suggestions:
- Q1: the statistical analysis of the firing (part B)
- Q2: to understand the data file and then analyse it (A and B)

4. How Results Were Verified:
- Q1 Verification: we checked that all generated ISIs were strictly positive, verified that the regular neuron had constant intervals, tested reproducibility with a fixed random seed, and visually inspected raster plots.
- Q2 Verification: we checked with a cross-table (raw vs clean) and an independent check using a different column for the os-mapping, re-check of every row with a different method, plus one spot-checked unit conversion for storage, every figure was looked at, and the notebook was re-run from top to bottom.

5. Challenged, Modified, or Independently Verified Output:
- At first it gave negative results so we needed to modify for it so it will give strictly positive results.
- Outlier rule - the global Tukey rule has a negative lower fence, so it can only flag expensive laptops, so we compared four definitions and decided to remove nothing.
