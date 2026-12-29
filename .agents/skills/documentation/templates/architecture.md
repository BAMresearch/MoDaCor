# Architecture

Describes commit COMMIT (YYYY-MM-DD).

One paragraph: what the software does, from where its input comes to where
its output goes.

```mermaid
flowchart LR
  input["Raw data (HDF5)"] --> reader["Reader"]
  config["Configuration (YAML)"] --> pipeline
  reader -- "data with units and uncertainties" --> pipeline["Pipeline"]
  pipeline -- "corrected data" --> writer["Writer"]
  writer --> output["Output (NXcanSAS)"]
```

## Parts

- **Reader** (`src/PACKAGE/io/`): reads the raw files; the only part that
  knows their layout.
- **Pipeline** (`src/PACKAGE/pipeline.py`): runs the steps the
  configuration names.
- **Writer** (`src/PACKAGE/io/`): writes the result and what it was made
  with.

## Boundaries

- What each part may and may not depend on, and what belongs in another
  repository.
