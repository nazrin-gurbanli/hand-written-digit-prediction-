import sys
import os
import numpy as np
import torch
import torch.nn as nn
from PIL import Image,ImageDraw,ImageOps 

import tkinter as tk

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mnist_mlp.pt")

def build_model():
    model=nn.Sequential(
        nn.Linear(784,256), nn.ReLU(),nn.Dropout(0.3),
        nn.Linear(256,128), nn.ReLU(),nn.Dropout(0.3),
        nn.Linear(128,10),
    )
    model.load_state_dict(torch.load(MODEL_FILE))
    model.eval()
    return model

def preprocess(img):
    #turning white digit on black into a 1,784 tensor 
    #each scaled digit fit into 20x20 box and centered inside a 28x28 image 
    arr=np.array(img,dtype=np.float32)
    ys,xs=np.where(arr>20)
    if len(ys)==0:
        return None
    arr=arr[ys.min():ys.max()+1,xs.min():xs.max()+1]

    h,w =arr.shape
    scale=20.0/max(h,w)
    new_w,new_h=max(1,round(w*scale)),max(1,round(h*scale))
    digit=Image.fromarray(arr.astype(np.uint8)).resize((new_w,new_h),Image.LANCZOS)

    canvas=Image.new("L",(28,28),0)
    canvas.paste(digit,((28-new_w)//2,(28-new_h)//2))
    a=np.array(canvas,dtype=np.float32)
    cy,cx=(np.indices(a.shape)*a).sum(axis=(1,2))/a.sum()
    a=np.roll(a,(round(13.5-cy),round(13.5-cx)),axis=(0,1))
    return torch.from_numpy((a/255.0).reshape(1,784)).float()


def predict(model,x):
    #returning top 3 prediction (digit, probability) pairs
    with torch.no_grad():
        probs=torch.softmax(model(x),dim=1)[0]
    top=torch.topk(probs,3)
    return[(int(i),float(p)) for p,i in zip(top.values,top.indices)]

def format_result(result):
    best_digit, best_prob = result[0]
    others = ", ".join(f"{d} ({p:.1%})" for d, p in result[1:])
    return f"Prediction: {best_digit}  ({best_prob:.1%})\nNext: {others}"

def run_gui(model):
    root = tk.Tk()
    root.title("mnist digit detector")
    canvas = tk.Canvas(root, width=280, height=280, bg="black", cursor="cross")
    canvas.pack(padx=10, pady=10)
    state = {"image": Image.new("L", (280, 280), 0), "last": None}
    state["draw"] = ImageDraw.Draw(state["image"])
    r = 12  # brush radius

    def paint(event):
        x, y = event.x, event.y
        if state["last"] is not None:
            canvas.create_line(*state["last"], x, y, fill="white", width=2 * r, capstyle=tk.ROUND)
            state["draw"].line([state["last"], (x, y)], fill=255, width=2 * r)
        canvas.create_oval(x - r, y - r, x + r, y + r, fill="white", outline="white")
        state["draw"].ellipse([x - r, y - r, x + r, y + r], fill=255)
        state["last"] = (x, y)

    def lift(event):
        state["last"] = None

    def do_predict(event=None):
        x = preprocess(state["image"])
        label.config(text="draw a digit first" if x is None else format_result(predict(model, x)))

    def clear(event=None):
        canvas.delete("all")
        state["image"] = Image.new("L", (280, 280), 0)
        state["draw"] = ImageDraw.Draw(state["image"])
        label.config(text="draw a digit 0-9 then press predict")


    canvas.bind("<B1-Motion>", paint)
    canvas.bind("<ButtonRelease-1>", lift)
    root.bind("<Return>", do_predict)
    root.bind("<Escape>", clear)

    tk.Button(root, text="Predict (Enter)", command=do_predict).pack(side="left", padx=10, pady=10)
    tk.Button(root, text="Clear (Esc)", command=clear).pack(side="left", pady=10)
    label = tk.Label(root, text="Draw a digit (0-9), then press Predict.", font=("Arial", 12), justify="left")
    label.pack(side="left", padx=10)
    root.mainloop()


def run_image(model,path):
    img=Image.open(path).convert("L")

    if np.array(img).mean()>127:
        img=ImageOps.invert(img)
    x=preprocess(img)
    print("noting detected." if x is None else format_result(predict(model,x)))

if __name__=="__main__":
    model=build_model()
    if len(sys.argv)==3 and sys.argv[1]=="--image":
        run_image(model,sys.argv[2])
    else:
        run_gui(model)