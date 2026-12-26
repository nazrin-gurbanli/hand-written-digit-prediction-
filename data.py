import os 
import numpy as np
from sklearn.datasets import fetch_openml

CACHE_FILE="mnist_cache.npz"

def load_mnist():
    if os.path.exists(CACHE_FILE):
        d=np.load(CACHE_FILE)
        return d["X_train"],d["y_train"],d["X_test"],d["y_test"]

    X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)
    y=y.astype(np.int64)
    X=X.astype(np.float32)

    X_train,y_train=X[:60000],y[:60000]
    X_test,y_test=X[60000:],y[60000:]
    np.savez_compressed(
        CACHE_FILE,
        X_train=X_train, y_train=y_train, X_test=X_test,y_test=y_test
    )
    return X_train,y_train,X_test,y_test