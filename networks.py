"""Four model families; paper hyperparameters, explicit choices for unspecified details."""
import torch
from torch import nn
KEYS=('rnn_lstm','cnn_attention','tcn','cnn_rnn')
NAMES=('RNN + LSTM','CNN + Attention','TCN','CNN + RNN')
class RNNLSTM(nn.Module):
    def __init__(self,d):
        super().__init__();self.rnn=nn.RNN(20,8,batch_first=True);self.lstm=nn.LSTM(8,8,batch_first=True);self.drop=nn.Dropout(d);self.out=nn.Linear(8,1)
    def forward(self,x):
        x,_=self.rnn(x);x,_=self.lstm(x);return self.out(self.drop(x[:,-1])).squeeze(-1)
class CNN(nn.Module):
    def __init__(self,d,attention):
        super().__init__();self.attention=attention;self.conv=nn.Sequential(nn.Conv1d(20,64,3,padding=1),nn.ReLU(),nn.MaxPool1d(4),nn.Conv1d(64,128,3,padding=1),nn.ReLU(),nn.MaxPool1d(4));self.drop=nn.Dropout(d)
        if attention:self.score=nn.Linear(128,1);self.out=nn.Linear(128,1)
        else:self.rnn=nn.RNN(128,8,batch_first=True);self.out=nn.Linear(8,1)
    def forward(self,x):
        x=self.conv(x.transpose(1,2)).transpose(1,2)
        if self.attention:x=(x*torch.softmax(self.score(x),dim=1)).sum(1)
        else:x,_=self.rnn(x);x=x[:,-1]
        return self.out(self.drop(x)).squeeze(-1)
class Block(nn.Module):
    def __init__(self,cin,d,drop):
        super().__init__();self.pad=2*d;self.conv=nn.Conv1d(cin,64,3,dilation=d);self.skip=nn.Conv1d(cin,64,1) if cin!=64 else nn.Identity();self.drop=nn.Dropout(drop)
    def forward(self,x):return torch.relu(self.skip(x)+self.drop(torch.relu(self.conv(nn.functional.pad(x,(self.pad,0))))))
class TCN(nn.Module):
    def __init__(self,d):
        super().__init__();self.blocks=nn.Sequential(*[Block(20 if i==0 else 64,2**i,d) for i in range(4)]);self.out=nn.Linear(64,1)
    def forward(self,x):return self.out(self.blocks(x.transpose(1,2)).mean(-1)).squeeze(-1)
def build_model(key,seconds):
    d=.2 if seconds==5 else .3
    return {'rnn_lstm':lambda:RNNLSTM(d),'cnn_attention':lambda:CNN(d,True),'cnn_rnn':lambda:CNN(d,False),'tcn':lambda:TCN(d)}[key]()
