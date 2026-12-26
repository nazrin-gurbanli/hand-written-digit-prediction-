import numpy as np
from sklearn.model_selection import train_test_split
from data import load_mnist

def get_data():
    X_train_full,y_train_full,X_test,y_test=load_mnist()
    X_train_full=X_train_full/255.0
    X_test=X_test/255.0 #this doesnt learn anything from the data so leakage is zero

    X_train,X_val,y_train,y_val=train_test_split(
        X_train_full,y_train_full,
        test_size=10000,stratify=y_train_full,random_state=42,
    )

    return X_train,X_val,X_test,y_train,y_val,y_test

if __name__=="__main__":
    X_train,X_val,X_test,y_train,y_val,y_test=get_data()
    print("train: ",X_train.shape,"| validation: ",X_val.shape,"| test: ",X_test.shape)
    print("\n pixel min/max after scaling: ",X_train.min(),X_train.max())
    print("data type: ",X_train.dtype)

    print("\n class share in train (digits 0-9): ",np.round(np.bincount(y_train)/len(y_train),3))
    print("class share in validation (digits 0-9): ",np.round(np.bincount(y_val)/len(y_val),3))