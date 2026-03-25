import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split # for the data loaders
from torchvision import transforms # for the transforms
from torchvision.datasets import ImageFolder # for the dataset
from tqdm import tqdm # for the progress bar

from model import ClothingCNN # for the model

DIR = os.path.dirname(os.path.abspath(__file__)) # get the directory of the file
DATA_DIR = os.path.join(DIR, "archive", "dataset_clean") # get the path of the dataset
CHECKPOINT_PATH = os.path.join(DIR, "checkpoint.pt") # get the path of the checkpoint file
META_PATH = os.path.join(DIR, "meta.json") # get the path of the meta file
BATCH_SIZE = 32 # batch size
EPOCHS = 20 # number of epochs
LR = 1e-3 # learning rate
VAL_RATIO = 0.2
IMAGE_SIZE = 224 # image size
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# define the transform to be applied to the images
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    # normalize the image to have a mean of 0.485, 0.456, 0.406 and a standard deviation of 0.229, 0.224, 0.225
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def main():
    # create the dataset object from the dataset directory and the transform
    dataset = ImageFolder(DATA_DIR, transform=transform) 
    n = len(dataset) # get the number of images in the dataset 
    n_val = int(n * VAL_RATIO) # get the number of validation images
    n_train = n - n_val # get the number of training images
    # split the dataset into training and validation sets
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42)) 
    # create the data loaders for the training and validation sets
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    # create the data loader for the validation set
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    class_to_idx = dataset.class_to_idx # get the class to index dictionary
    idx_to_class = {v: k for k, v in class_to_idx.items()} # get the index to class dictionary
    num_classes = len(class_to_idx) # get the number of classes

    model = ClothingCNN(num_classes=num_classes).to(DEVICE) # create the model
    optimizer = torch.optim.Adam(model.parameters(), lr=LR) # create the optimizer
    criterion = nn.CrossEntropyLoss() # create the loss function

    for epoch in range(EPOCHS):
        model.train() # set the model to training mode
        total_loss = 0.0 # initialize the total loss
        # create the progress bar for the training set
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}") 
        for images, labels in pbar: # iterate over the training set
            images, labels = images.to(DEVICE), labels.to(DEVICE) # move the images and labels to the device
            optimizer.zero_grad() # zero the gradients
            logits = model(images) # forward pass
            loss = criterion(logits, labels) # calculate the loss
            loss.backward() # backward pass
            optimizer.step() # update the model parameters
            total_loss += loss.item() # add the loss to the total loss
            pbar.set_postfix(loss=f"{loss.item():.4f}") # set the postfix of the progress bar to the loss
        train_loss = total_loss / len(train_loader) # calculate the average loss for the training set

        model.eval() # set the model to evaluation mode
        correct, total = 0, 0 # initialize the correct and total predictions
        with torch.no_grad(): # disable gradient calculation
            for images, labels in val_loader: # iterate over the validation set
                images, labels = images.to(DEVICE), labels.to(DEVICE) # move the images and labels to the device
                logits = model(images) # forward pass
                pred = logits.argmax(dim=1) # get the predicted class
                correct += (pred == labels).sum().item() # add the correct predictions to the total correct predictions
                total += labels.size(0) # add the total number of labels to the total number of labels
        val_acc = correct / total # calculate the accuracy for the validation set
        print(f"Epoch {epoch+1}/{EPOCHS}  train_loss={train_loss:.4f}  val_acc={val_acc:.4f}") # print the loss and accuracy for the epoch

    os.makedirs(DIR, exist_ok=True) # create the directory if it doesn't exist
    torch.save(model.state_dict(), CHECKPOINT_PATH) # save the model
    with open(META_PATH, "w") as f: # open the meta file
        # save the class to index and index to class dictionaries
        json.dump({"class_to_idx": class_to_idx, "idx_to_class": idx_to_class}, f, indent=2) 
    print(f"Saved {CHECKPOINT_PATH}, {META_PATH}") # print the path of the saved model and meta file

if __name__ == "__main__":
    main()
