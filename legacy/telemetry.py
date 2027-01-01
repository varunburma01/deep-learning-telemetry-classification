import argparse
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

def dataset(seed=42):
    rng=np.random.default_rng(seed); t=np.linspace(0,1,64); data=[]; labels=[]
    for label in range(4):
        for _ in range(375):
            freq=[2,4,7,10][label]+rng.normal(0,.65)
            phase=rng.uniform(0,2*np.pi)
            wave=np.sin(2*np.pi*freq*t+phase)+rng.normal(0,.25,64)
            data.append(wave); labels.append(label)
    x=np.asarray(data,dtype=np.float32); y=np.asarray(labels)
    a,b,c,d=train_test_split(x,y,test_size=300,stratify=y,random_state=seed)
    mu,sigma=a.mean(),max(a.std(),1e-6)
    return ((a-mu)/sigma)[:,None,:],((b-mu)/sigma)[:,None,:],c,d

def train(log_mlflow=False):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.manual_seed(42); torch.set_num_threads(2)
    x_train,x_test,y_train,y_test=dataset()
    model=nn.Sequential(nn.Conv1d(1,16,5,padding=2),nn.ReLU(),nn.MaxPool1d(2),
                         nn.Conv1d(16,32,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(8),
                         nn.Flatten(),nn.Linear(256,4))
    opt=torch.optim.Adam(model.parameters(),lr=.003); loss=nn.CrossEntropyLoss()
    loader=DataLoader(TensorDataset(torch.from_numpy(x_train),torch.from_numpy(y_train).long()),batch_size=64,shuffle=True)
    for _ in range(18):
        model.train()
        for x,y in loader:
            opt.zero_grad(); l=loss(model(x),y); l.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        p=model(torch.from_numpy(x_test)).argmax(1).numpy()
        noisy=x_test+np.random.default_rng(41).normal(0,.7,x_test.shape).astype(np.float32)
        q=model(torch.from_numpy(noisy)).argmax(1).numpy()
    metrics={"holdout":300,"accuracy":float(accuracy_score(y_test,p)),
             "macro_f1":float(f1_score(y_test,p,average="macro")),
             "noise_accuracy":float(accuracy_score(y_test,q))}
    if log_mlflow:
        import mlflow
        with mlflow.start_run(): mlflow.log_metrics(metrics)
    return metrics

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--mlflow",action="store_true")
    print(json.dumps(train(p.parse_args().mlflow),indent=2))
