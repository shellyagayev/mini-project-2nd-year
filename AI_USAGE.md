AI Usage Documentation

1. AI Tools Used:
- Tools: Gemini, Claude.
- Purpose: structure organization and help with script

2. Tasks Delegated to AI:
- Q1 (Neural Spikes): how to structure the regular/irregular/bursting models, troubleshooting `matplotlib` raster plot formatting and the statistics.
- Q2 (Laptop EDA): understanding the data, (more to come)

3. Examples of Important AI-Generated Code or Suggestions:
- Example 1 (Q1): the statistical analysis of the firing (part B)
- Example 2 (Q2): *[Briefly describe or paste a short snippet, e.g., extracting `Storage type` from the `Memory` column.]* - needs uptading!

4. How Results Were Verified:
- Q1 Verification: we checked that all generated ISIs were strictly positive, verified that the regular neuron had constant intervals, tested reproducibility with a fixed random seed, and visually inspected raster plots.
- Q2 Verification: *[e.g., Checked unique values before and after OS mapping and `Storage type` extraction to confirm no rows were dropped or misclassified.]*

5. Challenged, Modified, or Independently Verified Output:
- At first it gave negative results so we needed to modify for it so it will give strictly positive results.
