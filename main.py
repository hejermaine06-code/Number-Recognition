import torch 
from torch import nn
from torchvision import datasets, transforms

#downloading data
train_data = datasets.MNIST("data", train = True, download = True, transform = transforms.ToTensor())
image, label = train_data[0]

#creating a model with three layers
model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), 
                      nn.ReLU(), nn.Linear(128,64),
                      nn.ReLU(), nn.Linear(64, 10),)

#calculating the loss
loss_fn = nn.CrossEntropyLoss()

#minimize loss through backprop and grad descent
optimize = torch.optim.SGD(model.parameters(), lr = 0.0051) #

#train on all the avaible training data
total = 0
for i in range(6000):
    image, label = train_data[i]
    optimize.zero_grad()
    loss = loss_fn(model(image), torch.tensor([label]))
    loss.backward()
    optimize.step()
    if i % 100 == 0:
        print(i, loss.item())

    total += loss.item()
    if (i+1) % 100 == 0: #checking if avg loss decrease
        print(i + 1, "avg loss: ", total/100)
        total = 0

print("\n \n \n test data:")

#testing data
test_data = datasets.MNIST("data", train = False, download = True, transform = transforms.ToTensor())

correct = 0
with torch.no_grad():
    for image, label in test_data:
        guess = model(image).argmax().item()
        if guess == label:
            correct += 1

print("accuracy: ", correct/len(test_data))


