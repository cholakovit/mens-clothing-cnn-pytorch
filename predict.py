import os
import sys
import json
import torch
from torchvision import transforms # transforms the image to a tensor
# module from Pillow (the PIL fork), which you use to open, manipulate, and save image files
from PIL import Image 

from model import ClothingCNN

DIR = os.path.dirname(os.path.abspath(__file__)) # get the directory of the file
CHECKPOINT_PATH = os.path.join(DIR, "checkpoint.pt") # get the path of the checkpoint file
META_PATH = os.path.join(DIR, "meta.json") # get the path of the meta file
IMAGE_SIZE = 224 # image size
DEVICE = "cuda" if torch.cuda.is_available() else "cpu" # device to use cuda if available, otherwise cpu

# define the transform to be applied to the images
transform = transforms.Compose([ # compose the transforms to be applied to the images
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), # resize the image to the image size
    transforms.ToTensor(), # convert the image to a tensor
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # normalize the image to have a mean of 0.485, 0.456, 0.406 and a standard deviation of 0.229, 0.224, 0.225
])

# load the model and the index to class dictionary from the meta file and the checkpoint file and return the model and the index to class dictionary
def load_model():
    with open(META_PATH) as f: # open the meta file
        meta = json.load(f)
    idx_to_class = {int(k): v for k, v in meta["idx_to_class"].items()} # get the index to class dictionary
    num_classes = len(idx_to_class) # get the number of classes
    model = ClothingCNN(num_classes=num_classes) # create the model
    # load the model weights from the checkpoint file
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)) 
    model = model.to(DEVICE) # move the model to the device
    model.eval() # set the model to evaluation mode
    return model, idx_to_class # return the model and the index to class dictionary

# predict the class of the image
def predict(image_path, model, idx_to_class):
    img = Image.open(image_path).convert("RGB") # open the image and convert it to RGB
    x = transform(img).unsqueeze(0).to(DEVICE) # transform the image and add a batch dimension
    with torch.no_grad(): # disable gradient calculation
        logits = model(x) # forward pass
    idx = logits.argmax(dim=1).item() # get the index of the predicted class
    return idx_to_class[idx] # return the class of the image

def main():
    # check if the checkpoint and meta files exist
    if not os.path.isfile(CHECKPOINT_PATH) or not os.path.isfile(META_PATH):
        print("Run train.py first to create checkpoint.pt and meta.json")
        sys.exit(1)
    model, idx_to_class = load_model()
    if len(sys.argv) < 2: # check if the image path is provided
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    image_path = sys.argv[1] # get the image path from the command line
    if not os.path.isfile(image_path): # check if the image file exists
        print(f"File not found: {image_path}")
        sys.exit(1)
    label = predict(image_path, model, idx_to_class) # predict the class of the image
    print(label) # print the class of the image

if __name__ == "__main__":
    main()