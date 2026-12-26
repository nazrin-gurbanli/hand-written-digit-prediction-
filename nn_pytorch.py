import numpy as np 
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from prepare import get_data

torch.manual_seed(42)
X_train, X_val, X_test, y_train, y_val, y_test = get_data()

train_ds=TensorDataset(torch.from_numpy(X_train),torch.from_numpy(y_train))
val_ds=TensorDataset(torch.from_numpy(X_val),torch.from_numpy(y_val))

train_loader=DataLoader(train_ds,batch_size=128,shuffle=True)
train_eval_loader=DataLoader(train_ds,batch_size=1000)
val_loader=DataLoader(val_ds,batch_size=1000)

#takin 784 pixels and keep going to 10 digit number
model = nn.Sequential(
    nn.Linear(784, 256), nn.ReLU(),
    nn.Linear(256, 128), nn.ReLU(),
    nn.Linear(128, 10),
)
loss_fn=nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def evaluate(loader):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():   # no gradients needed: faster and uses less memory
        for xb, yb in loader:
            logits = model(xb)
            total_loss += loss_fn(logits, yb).item() * len(yb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n 


EPOCHS=20
history={
    "train_loss":[],
    "val_loss":[],
    "train_acc":[],
    "val_acc":[]
}
for epoch in range(1,EPOCHS+1):
    model.train()
    for xb,yb in train_loader:
        optimizer.zero_grad() #clearing descent from previous step
        loss = loss_fn(model(xb), yb)   # forward pass + loss
        loss.backward()   #back propagation 
        optimizer.step()   #update the weight


    tr_loss,tr_acc=evaluate(train_eval_loader)
    va_loss,va_acc=evaluate(val_loader)
    for key,value in zip(history,(tr_loss,va_loss,tr_acc,va_acc)):
        history[key].append(value)
    print(f"Epoch {epoch:2d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
          f" | val loss{va_loss:.4f} acc {va_acc:.4f}")
    

best_epoch=int(np.argmin(history["val_loss"]))+1
print(f"\n lowest validation loss at epoch {best_epoch}")


#training curvers

epochs=range(1,EPOCHS+1)
fig,axes=plt.subplots(1,2,figsize=(12,4.5))

axes[0].plot(epochs,history["train_loss"],label="train")
axes[0].plot(epochs,history["val_loss"],label="validation")
axes[0].axvline(best_epoch, color="gray", linestyle="--", linewidth=1)
axes[0].set_xlabel("epochs")
axes[0].set_ylabel("loss")
axes[0].set_title("loss")
axes[0].legend()


axes[1].plot(epochs,history["train_acc"],label="train")
axes[1].plot(epochs,history["val_acc"],label="validation")
axes[1].set_xlabel("epochs")
axes[1].set_ylabel("accuracy")
axes[1].set_title("accuracy")
axes[1].legend()

plt.tight_layout()
plt.savefig("training_curves.png",dpi=150)
plt.show()
