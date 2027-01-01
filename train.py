"""Synthetic telemetry classifier / robustness demonstration. No real device or production data."""
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent
CLASSES = ["normal", "drift", "transient_spike", "oscillation"]
LENGTH = 96

def generate(per_class, seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, LENGTH, dtype=np.float32)
    inputs, labels = [], []
    for label in range(4):
        for _ in range(per_class):
            # Random amplitude, offset, phase, and sensor noise across windows.
            x = rng.uniform(-.4,.4) + rng.uniform(.12,.4)*np.sin(2*np.pi*rng.uniform(.6,1.8)*t+rng.uniform(0,6.28))
            x += rng.normal(0,rng.uniform(.07,.22),LENGTH)
            if label == 1:
                x += rng.choice([-1,1])*rng.uniform(.75,1.8)*t
            elif label == 2:
                center=rng.integers(10,LENGTH-10)
                x += rng.choice([-1,1])*rng.uniform(1.1,2.4)*np.exp(-((np.arange(LENGTH)-center)/rng.uniform(1.5,4.5))**2)
            elif label == 3:
                x += rng.uniform(.26,.75)*np.sin(2*np.pi*rng.uniform(5,11)*t+rng.uniform(0,6.28))
            inputs.append(x.astype(np.float32)); labels.append(label)
    x=np.stack(inputs); y=np.array(labels,dtype=np.int64)
    p=rng.permutation(len(y))
    return x[p],y[p]

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(1,16,7,padding=3),nn.ReLU(),nn.MaxPool1d(2),
                               nn.Conv1d(16,24,5,padding=2),nn.ReLU(),nn.MaxPool1d(2),
                               nn.Flatten(),nn.Linear(24*(LENGTH//4),32),nn.ReLU(),nn.Linear(32,4))
    def forward(self,x): return self.net(x)

def evaluate(model,x,y,mu,sigma):
    model.eval()
    with torch.no_grad():
        pred=model(torch.tensor(((x-mu)/sigma)[:,None,:],dtype=torch.float32)).argmax(1).numpy()
    return {"accuracy":float(accuracy_score(y,pred)), "macro_f1":float(f1_score(y,pred,average="macro")), "confusion_matrix":confusion_matrix(y,pred,labels=list(range(4))).tolist()}

def main():
    torch.manual_seed(42); torch.set_num_threads(2)
    # Independently generated windows per split. No held-out parameter tuning.
    train_x,train_y=generate(300,101)
    test_x,test_y=generate(75,202)
    assert not set(map(bytes,train_x)).intersection(map(bytes,test_x))
    mu,sigma=float(train_x.mean()),float(train_x.std())
    xt=torch.tensor(((train_x-mu)/sigma)[:,None,:],dtype=torch.float32)
    yt=torch.tensor(train_y)
    model=CNN()
    loader=DataLoader(TensorDataset(xt,yt),batch_size=64,shuffle=True,generator=torch.Generator().manual_seed(42))
    optimiser=torch.optim.Adam(model.parameters(),lr=.002)
    lossfn=nn.CrossEntropyLoss()
    losses=[]
    for epoch in range(14):
        model.train(); total=0
        for batch,labels in loader:
            optimiser.zero_grad(); loss=lossfn(model(batch),labels); loss.backward(); optimiser.step(); total+=loss.item()*len(labels)
        losses.append(total/len(train_y))
    rng=np.random.default_rng(303)
    perturbed=(test_x+rng.normal(0,.25,test_x.shape)).astype(np.float32)
    # Exactly 14 of 96 samples (14.58%) randomly masked and imputed with training mean per window.
    for row in perturbed:
        row[rng.choice(LENGTH,14,replace=False)]=mu
    clean=evaluate(model,test_x,test_y,mu,sigma); noisy=evaluate(model,perturbed,test_y,mu,sigma)
    result={"dataset":"Synthetic independently generated windows (not semiconductor production telemetry)","classes":CLASSES,"samples_per_window":LENGTH,
            "train_windows":len(train_y),"holdout_windows":len(test_y),"total_windows":len(train_y)+len(test_y),
            "model":"PyTorch 1D CNN, CPU", "epochs":14,"training_seeds":[101,42],"holdout_seed":202,
            "clean_holdout":clean,"perturbed_holdout":noisy,"perturbation":"Gaussian noise, std 0.25 in raw signal units, and 14 of 96 readings masked per window (14.58%) with training-mean imputation",
            "majority_baseline_accuracy":0.25,"accuracy_drop_percentage_points":100*(clean["accuracy"]-noisy["accuracy"]),
            "initial_training_loss":losses[0],"final_training_loss":losses[-1],"torch_version":torch.__version__,
            "limitations":"Controlled synthetic simulation, fixed seeds and one holdout. No real sensor, security attack, edge or cloud performance validation."}
    output=ROOT/"results"; output.mkdir(exist_ok=True)
    (output/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    torch.save({"state_dict":model.state_dict(),"mean":mu,"std":sigma,"classes":CLASSES},output/"model.pt")
    print(json.dumps(result,indent=2))
if __name__=="__main__": main()
