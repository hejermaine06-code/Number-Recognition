import torch 
from torch import nn
from torchvision import datasets, transforms

#downloading data
train_data = datasets.MNIST("data", train = True, download = True, transform = transforms.ToTensor())
image, label = train_data[0]

#putting it through a simple NN to guess image (5)
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128,10),)
scores = model(image)
print("guess: ", scores.argmax().item())
print("answer: ", label)


#calculating the loss
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(scores, torch.tensor([label]))

probs = torch.softmax(scores, dim=1)
print("chance given to the answer", probs[0][label].item())
print("loss: ", loss.item())

