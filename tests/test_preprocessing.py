import numpy as np
import pytest
from mltools.preprocessing import normalize, train_test_split, one_hot_encode




class TestNormalize:
    def test_output_range(self):
        X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
        result = normalize(X)
        assert result.min() >= 0.0
        assert result.max() <= 1.0


    def test_constant_column(self):
        """Une colonne constante ne doit pas lever ZeroDivisionError."""
        X = np.array([[1.0, 5.0], [1.0, 10.0], [1.0, 15.0]])
        result = normalize(X)
        assert not np.any(np.isnan(result))


    def test_shape_preserved(self):
        X = np.random.rand(100, 5)
        assert normalize(X).shape == X.shape




class TestTrainTestSplit:
    def setup_method(self):
        self.X = np.arange(100).reshape(50, 2).astype(float)
        self.y = np.arange(50)


    def test_sizes(self):
        X_tr, X_te, y_tr, y_te = train_test_split(self.X, self.y, test_size=0.2)
        assert len(X_tr) == 40
        assert len(X_te) == 10


    def test_no_overlap(self):
        X_tr, X_te, y_tr, y_te = train_test_split(self.X, self.y)
        assert len(set(y_tr) & set(y_te)) == 0


    def test_reproducible(self):
        split1 = train_test_split(self.X, self.y, random_state=0)
        split2 = train_test_split(self.X, self.y, random_state=0)
        np.testing.assert_array_equal(split1[0], split2[0])




class TestOneHotEncode:
    def test_shape(self):
        y = np.array([0, 1, 2, 1, 0])
        result = one_hot_encode(y)
        assert result.shape == (5, 3)


    def test_values(self):
        y = np.array([0, 1, 2])
        result = one_hot_encode(y)
        expected = np.eye(3, dtype=int)
        np.testing.assert_array_equal(result, expected)
