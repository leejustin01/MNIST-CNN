import torch
torch.manual_seed(42)
import torchvision
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR 
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import datetime
import random
import string
import wandb


wandb.login(key="")


use_cuda_if_avail = True
if use_cuda_if_avail and torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

config = {
    "bs":1024,   # batch size
    "lr":0.003, # learning rate
    "l2reg":0.00005, # weight decay
    "lr_decay":0.95, # exponential learning decay
    "aug":True, # enable data augmentation
    "max_epoch":5,
}


def main():

  # Get dataloaders
  train_loader, test_loader = getDataloaders(visualize=True)

  # Build model
  model = SimpleCNN()

  x,y = next(iter(train_loader))
  out = model(x)
  #print("== out.shape: ", out.shape)
  assert(out.shape == (config["bs"], 10))
  
  # Start model training
  train(model, train_loader, test_loader)


###################################
# Data Augmentation
###################################
def getDataloaders(visualize = True):
  
  # Set up dataset and data loaders
  test_transform=transforms.Compose([
      transforms.ToTensor(),
      transforms.Normalize((0.1307,), (0.3081,))
      ])

  if config["aug"]:
    train_transform=transforms.Compose([
        transforms.ToTensor(),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.8, 1.2)),
        transforms.Normalize((0.1307,), (0.3081,))
        ])
  else:
    train_transform = test_transform



  train_set = datasets.MNIST('../data', train=True, download=True, transform=train_transform)
  test_set = datasets.MNIST('../data', train=False, download=True, transform=test_transform)

  train_loader = torch.utils.data.DataLoader(train_set, shuffle=True, batch_size=config["bs"])
  test_loader = torch.utils.data.DataLoader(test_set,  shuffle=False, batch_size=config["bs"])

  if visualize:
    # Plot out some transforms
    to_pil_image = transforms.ToPILImage()
    img = to_pil_image(train_set.data[0])

    fig, axs = plt.subplots(3,10, figsize=(10, 3))
    axs[0][0].imshow(img, cmap="grey")
    axs[0][0].get_xaxis().set_visible(False)
    axs[0][0].get_yaxis().set_visible(False)
    for i in range(1,30):
      axs[i//10][i%10].imshow(train_transform(img).squeeze(), cmap="grey")
      axs[i//10][i%10].get_xaxis().set_visible(False)
      axs[i//10][i%10].get_yaxis().set_visible(False)
    plt.show()

  return train_loader, test_loader



class SimpleCNN(nn.Module):
  def __init__(self):
    super().__init__()
    
    self.act = nn.ReLU()

    self.conv1 = nn.Conv2d(1, 36, 5, stride=1)
    self.conv2 = nn.Conv2d(36, 36, 5, stride=1)
    self.pool1 = nn.MaxPool2d(2)
    self.conv3 = nn.Conv2d(36, 64, 3, stride=1)
    self.conv4 = nn.Conv2d(64, 128, 3, stride=1)
    self.pool2 = nn.MaxPool2d(2)
    self.conv5 = nn.Conv2d(128, 256, 1, stride=1)
    self.conv6 = nn.Conv2d(256, 10, 1, stride=1)
    self.pool3 = nn.AdaptiveAvgPool2d(None)
  
  def forward(self, x):
    z1 = self.conv1(x)
    a1 = self.act(z1)
    z2 = self.conv2(a1)
    a2 = self.act(z2)
    p1 = self.pool1(a2)
    z3 = self.conv3(p1)
    a3 = self.act(z3)
    z4 = self.conv4(a3)
    a4 = self.act(z4)
    p2 = self.pool1(a4)
    z5 = self.conv5(p2)
    a5 = self.act(z5)
    z6 = self.conv6(a5)
    output = self.pool1(z6)
    return output.squeeze()
    



def computeAccuracy(out, y):
  _, indices = torch.max(out, 1)
  accuracy = torch.eq(indices, y).sum().item() / y.size(dim=0)
  #print("== accuracy: ", accuracy)
  return accuracy


def generateRunName():
  random_string = ''.join(random.choices(string.ascii_letters + string.digits, k=6))
  now = datetime.datetime.now()
  run_name = "["+random_string+"] MNIST  "+now.strftime("[%m-%d-%Y--%H:%M]")
  return run_name



wandb.init(
  project="MNIST CS435 A3",
  name=generateRunName(),
  config=config
)





def train(model, train_loader, test_loader):

  

  model.to(device)

  optimizer = Adam(model.parameters(), lr=config["lr"], weight_decay=config["l2reg"])
  scheduler = ExponentialLR(optimizer, gamma=config["lr_decay"])

  criterion = nn.CrossEntropyLoss()

  iteration = 0
  for epoch in range(config["max_epoch"]):
    model.train()
   
    for x,y in train_loader:
      x = x.to(device)
      y = y.to(device)

      out = model(x)
      loss = criterion(out,y)

      loss.backward()
      optimizer.step()
      optimizer.zero_grad()

      acc = computeAccuracy(out, y)
      
      wandb.log({"Loss/train": loss, "Acc/train": acc}, step=iteration)

      iteration+=1

    # Evaluate on held out data
    test_loss, test_acc = evaluate(model, test_loader)
    wandb.log({"Loss/test": loss, "Acc/test": acc}, step=iteration)
    wandb.log({"Viz/test":generatePredictionPlot(model , test_loader)}, step=iteration)

    scheduler.step()
  
  wandb.finish()



def evaluate(model, test_loader):
  model.eval()

  running_loss = 0
  running_acc = 0
  criterion = torch.nn.CrossEntropyLoss(reduction="sum")

  for x,y in test_loader:

    x = x.to(device)
    y = y.to(device)

    out = model(x)
    loss = criterion(out,y)

    acc = computeAccuracy(out, y)*x.shape[0]

    running_loss += loss.item()
    running_acc += acc

  return running_loss/len(test_loader.dataset), running_acc/len(test_loader.dataset)
  



def generatePredictionPlot(model, test_loader):
  model.eval()
  x,y = next(iter(test_loader))
  out = F.softmax(model(x.to(device)).detach(), dim=1)

  num = min(20, x.shape[0])
  f, axs = plt.subplots(2, num, figsize=(4*num,8))
  for i in range(0,num):
    axs[0,i].imshow(x[i,:,:].squeeze().cpu(), cmap='gray')
    axs[0,i].get_xaxis().set_visible(False)
    axs[0,i].get_yaxis().set_visible(False)
    axs[1,i].bar(list(range(10)),out[i,:].squeeze().cpu(), label=list(range(10)))
    axs[1,i].set_xticks(list(range(10)))
    axs[1,i].set_ylim(0,1)

  return f


if __name__ == "__main__":
  main()