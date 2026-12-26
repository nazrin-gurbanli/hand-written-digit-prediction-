import time
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from prepare import get_data

X_train,X_val,X_test,y_train,y_val,y_test=get_data()
models={
    "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression":LogisticRegression(max_iter=200),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,random_state=42,n_jobs=-1
    ),
}

print(f"{'Model':26s}{'Train acc':>10s}{'Val acc':>9s}{'Gap':>7s}{'Time (s)':>9s}")
for name,model in models.items():
    start=time.time()
    model.fit(X_train,y_train)   #learning part
    elapsed=time.time()-start

    train_acc=accuracy_score(y_train,model.predict(X_train))
    val_acc=accuracy_score(y_val,model.predict(X_val))
    gap=train_acc-val_acc
    print(f"{name:26s}{train_acc:10.3f}{val_acc:9.3f}{gap:7.3f}{elapsed:9.1f}")
