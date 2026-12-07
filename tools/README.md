# Checks

`check_source.py` uses only Python standard-library parsing and file inspection. `check_runtime.py` is an explicit target-machine numerical check; it imports PyTorch and runs the compact model. Only the former was run during source preparation. See [validation status](../VALIDATION.md).
