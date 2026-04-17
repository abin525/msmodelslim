## Common APIs

### Function
During the use of the msModelSlim tool, you can set the log information and log level by calling the `set_logger_level` API. The logs include the logs printed on the screen.

This API is optional. If it is not set, the default log level **info** is used.

### Prototype
```python
set_logger_level(level="info")
```

### Parameters
| Information level| Description|
| ------ | ------ |
| notset | If the log level is not set, log information of all levels is printed by default.|
| debug | Prints log information of the debug, info, warn/warning, error, fatal, and critical levels.|
| info | Displays logs of the following levels: **info**, **warn/warning**, **error**, **fatal**, and **critical**|
| warn | Prints log information of the warn/warning, error, fatal, and critical levels.|
| warning | Prints log information of the warn/warning, error, fatal, and critical levels.|
| error | Prints log information of the error, fatal, and critical levels.|
| fatal | Prints log information of the fatal and critical levels.|
| critical | Displays logs of the **fatal** and **critical** levels.|

Log levels are case insensitive. For instance, **Info**, **info**, and **INFO** are all valid values.

### Example
```python
from msmodelslim import set_logger_level  
set_logger_level("info")  
```
