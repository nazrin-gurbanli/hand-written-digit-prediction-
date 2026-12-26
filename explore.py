import numpy as np
import matplotlib.pyplot as plt
from data import load_mnist

#shapes
X_train,y_train,X_test,y_test=load_mnist()
print("X_train: ",X_train.shape,"| y_train: ",y_train.shape)
print("X_test: ",X_test.shape,"| y_test: ",y_test.shape)

#pixels
print("\n pixel min/maxL ",X_train.min(),X_train.max())
print("share of zero pixels: ",round(float(X_train==0).mean(),3))

#class distribution
print("\n train class counts: ",np.bincount(y_train))
print("\n test class counts: ",np.bincount(y_test))

#showing the first 10 training images with their labels
fig,axes=plt.subplots(2,5,figsize=(10,4.5))
for i,ax in enumerate(axes.ravel()):
    ax.imshow(X_train[i].reshape(28,28),cmap="gray") #28x28 squared image (784 values) 
    ax.set_title(f"Label: {y_train[i]}")
    ax.axis("off")
plt.tight_layout
plt.savefig("sample_digits.png",dpi=150)
plt.show()