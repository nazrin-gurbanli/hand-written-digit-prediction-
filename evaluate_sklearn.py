import numpy as np 
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
)
from prepare import get_data
X_train, X_val, X_test, y_train, y_val, y_test = get_data()

logreg=LogisticRegression(max_iter=200).fit(X_train,y_train)
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, y_train)

#most frequent confusions
print("==test accuracy==")
print("Logistic Regression: ", round(accuracy_score(y_test, logreg.predict(X_test)), 4))
rf_pred=rf.predict(X_test)
print("\n==random forest: per-digit report==")
print(classification_report(y_test, rf_pred, digits=3))
#confusion matrix
cm=confusion_matrix(y_test,rf_pred)
off_diag=cm.copy()
np.fill_diagonal(off_diag,0)
print("top 5 confussion: ")
for flat_index in np.argsort(off_diag,axis=None)[::-1][:5]:
    true_digit,pred_digit=np.unravel_index(flat_index,off_diag.shape)
    print(f"true {true_digit}->predicted {pred_digit}:{off_diag[true_digit,pred_digit]} times")

#seeing and saving footage
fig,ax =plt.subplots(figsize=(7,6))
ConfusionMatrixDisplay(cm).plot(ax=ax,colorbar=False)
ax.set_title("random forest: confusion matrix (test set)")
plt.tight_layout()
plt.savefig("confusion_matrix_rf.png",dpi=150)


#looking 10 misclassified images
wrong=np.where(rf_pred!=y_test)[0][:10]
fig,axes=plt.subplots(2, 5, figsize=(10,4.8))
for ax,i in zip(axes.ravel(),wrong):
    ax.imshow(X_test[i].reshape(28,28),cmap="gray")
    ax.set_title(f"True: {y_test[i]} | pred: {rf_pred[i]} ")
    ax.axis("off")
plt.tight_layout()
plt.savefig("misclassified_rf.png",dpi=150)
plt.show()