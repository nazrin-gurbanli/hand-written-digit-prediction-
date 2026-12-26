import copy 
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from prepare import get_data
torch.manual_seed(42)

EVALUATE_ON_TEST=False
MAX_EPOCHS=40
PATIENCE=5 #stops if val loss doesnt improve until step 5
DROPOUT=0.3

X_train, X_val, X_test, y_train, y_val, y_test = get_data()


train_ds=TensorDataset(torch.from_numpy(X_train),torch.from_numpy(y_train))
val_ds=TensorDataset(torch.from_numpy(X_val),torch.from_numpy(y_val))
train_loader=DataLoader(train_ds,batch_size=128,shuffle=True)
train_eval_loader=DataLoader(train_ds,batch_size=1000)
val_loader=DataLoader(val_ds,batch_size=1000)

model =nn.Sequential(
    nn.Linear(784, 256), nn.ReLU(), nn.Dropout(DROPOUT),
    nn.Linear(256, 128), nn.ReLU(), nn.Dropout(DROPOUT),
    nn.Linear(128, 10),
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_mlp.pt")
torch.save(model.state_dict(), MODEL_PATH)   # saved next to this script
print("Model saved to:", MODEL_PATH)

loss_fn = nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
def evaluate(loader):
    model.eval()
    total_loss,correct,n=0.0, 0, 0
    with torch.no_grad():
        for xb,yb in loader:
            logits=model(xb)
            total_loss+=loss_fn(logits, yb).item() *len(yb)
            correct+=(logits.argmax(dim=1)==yb).sum().item()
            n+=len(yb)
    return total_loss/n,correct/n

history={ 
    "train_loss": [],
    "val_loss": [],
    "train_acc": [],
    "val_acc": []
}
best_val_loss=float("inf")
best_state=None
best_epoch=0
epochs_without_improvment=0

for epoch in range(1,MAX_EPOCHS+1):
    model.train()
    for xb,yb in train_loader:
        optimizer.zero_grad()
        loss=loss_fn(model(xb),yb)
        loss.backward()
        optimizer.step()

    tr_loss,tr_acc=evaluate(train_eval_loader)
    va_loss,va_acc=evaluate(val_loader)
    for key, value in zip(history,(tr_loss,va_loss,tr_acc,va_acc)):
        history[key].append(value)
    print(f"Epoch {epoch:2d} | train loss {tr_loss:.4f} acc{tr_acc:.4f}"
          f"| val loss {va_loss:.4f} acc{va_acc:.4f}")


    if va_loss<best_val_loss:
        best_val_loss=va_loss
        best_epoch=epoch
        best_state=copy.deepcopy(model.state_dict())
        epochs_without_improvment=0
    else:
        epochs_without_improvment+=1
        if epochs_without_improvment>= PATIENCE:
            print(f"\n  early stopping at epoch {epoch}.")
            break



model.load_state_dict(best_state)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_mlp.pt")
torch.save(model.state_dict(), MODEL_PATH)   # saved next to this script
print("Model saved to:", MODEL_PATH)

torch.save(model.state_dict(), "mnist_mlp.pt")   # saves the best-epoch weights to a file
final_val_loss, final_val_acc=evaluate(val_loader)
print(f"best epoch: {best_epoch} | validation loss: {final_val_loss:.4f}" 
      f"| validation accuracy: {final_val_acc:.4f}")

if EVALUATE_ON_TEST:
    test_ds=TensorDataset(torch.from_numpy(X_test),torch.from_numpy(y_test))
    test_loader=DataLoader(test_ds,batch_size=1000)
    test_loss,test_acc=evaluate(test_loader)
    print(f"test loss: {test_loss:.4f} | test accuracy {test_acc:.4f}")


#trainin curves
n_epochs=len(history["train_loss"])
epochs=range(1,n_epochs+1)
fig,axes=plt.subplots(1,2,figsize=(12,4.5))

axes[0].plot(epochs,history["train_loss"],label="train")
axes[0].plot(epochs,history["val_loss"],label="validation")
axes[0].axvline(best_epoch,color="gray",linestyle="--",linewidth=1)
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("loss")
axes[0].set_title("loss (dropout+early stopping)")
axes[0].legend()

axes[1].plot(epochs,history["train_acc"],label="train")
axes[1].plot(epochs,history["val_acc"],label="validation")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("accuracy")
axes[1].set_title("accuracy (dropout+early stopping)")
axes[1].legend()

plt.tight_layout()
plt.savefig("training_curves_v2.png",dpi=150)
plt.show()
