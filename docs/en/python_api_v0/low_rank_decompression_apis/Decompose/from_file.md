## from_file

### Description
A Decompose method that is used to load factorization information from a saved file if other **from_xxx()** methods have been invoked and the **config_file** specified during class initialization is valid.

### Prototype
```python
from_file()
```

### Example
```python
from msmodelslim.pytorch import low_rank_decompose
decomposer = low_rank_decompose.Decompose(model)  # Call **__init__** to initialize the class.
decomposer = decomposer.from_file()
```
