"""mltools  utilitaires ML légers et sans dépendances lourdes."""


from .preprocessing import normalize, train_test_split, one_hot_encode
__all__ = ["normalize", "one_hot_encode", "train_test_split"]

__version__ = "0.1.0"
__author__ = "GUEYE"
