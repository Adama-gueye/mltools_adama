# mltools


Utilitaires ML légers : normalisation, train/test split, encodage one-hot.


## Installation


```bash
pip install mltools-gueye
```


## Utilisation


```python
import numpy as np
from mltools import normalize, train_test_split


X = np.array([[1, 2], [3, 4], [5, 6]])
X_norm = normalize(X)
```
