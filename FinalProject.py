# Applications Programming Final Project: Speedway Spotter.

"""
Goal of this program is to see if it's possible to create a image detection program
that can run at real time and connect to a external camera and see if it can classify
between e-scooters and e-bikes and whether someone is actively riding them or walking alongside them.


"""
#CONSOLE COMMANDS NEEDED TO ENTER
# %run TorchVisionLTDemo.py train dataset --epochs 10

import os

os.environ['KMP_DUPLICATE_LIB_OK']='True'

# Import required packages
import argparse

import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.transforms.functional import to_tensor

from ultralytics import YOLO # import to use the pre-trained model
import cv2 # import to run  video I/O and test on mp4 files.

# TO DO for project:
    
    # Need to create the training models, can probably do this by
    # using a pre-existing model and just training it to our data.
    # Also create theinterface with the webcam.
    
    # bring in the training data,
    # not sure how the categories will need to be split up
    # but assuming There will be two different prediction models
    # first one predicts whether it's a normal bike, ebike, normal scooter, escooter, pedestrian
    # second one predicts whether it's being walked/ridden if the first one determines it's not
    # a pedestrian, so: bike walked, bike ridden, scooter walked, scooter ridden
    
    
    # Then, we'll need another prediction model(?) that'll be used to run a video through
    # the model, this one will be used to track objects frame by frame as the video progresses.
    # We will include an ID tag on top of it to just make sure that everything works properly
    
    # First will begin working on bringing in the pre-trained model and
    # setting it up to use our data.

# Use a pre-trained model for our single-stage image detector to get the crops
# and determine whether it's a Pedestrian, BikeRider, or Scooter-Rider.
# Using the YOLOv8m pre-trained model to do so: https://universe.roboflow.com/engs-89/bikes-ped-scooters

# Since were determining if it's an ebike and also if it's being ridden/walked
# going to need two different test folders/ ResNet-18 models.
# First one determines if it's a pedestrian, ebike/scooter, or normal bike/scooter
# Second one determines if it's being walked/ridden if it is an ebike/scooter
CLASSES1 = ["ebike", "escooter","normalbike", "normalscooter", "pedestrian"] # Classes for identification model
CLASSES2 = ["ridden", "walked"] # Classes for binary model
#DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PREPROCESS = models.ResNet18_Weights.DEFAULT.transforms() # Creates a standard preprocessing pipeline
# to help provide consistent images when training the model.



# THE FOLLOWING FUNCTION  IS USED TO TRAIN THE ResNet-18 Model
# def train(folder, epochs):
#     """Fine-tune ResNet-18 and save its best-performing weights."""
    
#     # Image augmentation, to edit each image so that they're consistant
#     # and can be properly used to train the model.
#     augment = transforms.Compose([
#         # By adding these two random transforms, we prevent the model from being "overtuned" to 
#         # very specific cases of vehicle orientation and direction.
#         transforms.RandomResizedCrop(224), 
#         transforms.RandomHorizontalFlip(),
#         # Next convert the image to the single layer PyToch tensor.
#         transforms.ToTensor(),
#         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
#     ])
    
#     # Load the training and evaluation data into the program
#     train_data = datasets.ImageFolder(f"{folder}/train", transform=augment)
#     val_data = datasets.ImageFolder(f"{folder}/val", trans-form=PREPROCESS)
    
#     if train_data.classes != CLASSES or val_data.classes != CLASSES:
#         raise ValueError(f"Both train/ and val/ must contain: {CLASSES}")

#     print(f"Training on {len(train_data)} images; validating on {len(val_data)} images", flush=True)
#     train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
#     val_loader = DataLoader(val_data, batch_size=16)
    
#     # Initalize the neural network
#     model = make_classifier(pretrained=True)
#     optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
#     loss_fn = nn.CrossEntropyLoss() # Loss function is used to measure the "reward/punishment" the nn gets if it incorrectly guesses a test.
    
#     best_accuracy = -1

#     # This is the actual training loop repeated for the number of epochs set.
#     # Works in 4 steps:
#     # Foward Pass, Calculate Loss, Backpropagation, and Optimizer step
#     for epoch in range(epochs):
#         model.train()
#         total_loss = 0
#         for images, labels in train_loader:
#             images, labels = images.to(DEVICE), labels.to(DEVICE)
#             optimizer.zero_grad()
#             loss = loss_fn(model(images), labels)
#             loss.backward()  # Update weights based on the prediction error.
#             optimizer.step()
#             total_loss += loss.item() * len(labels)

#     # Then finally, evalulate the trained model using the validation dataset
#         model.eval()
#         correct = 0
#         with torch.inference_mode():
#             for images, labels in val_loader:
#                 predictions = model(images.to(DEVICE)).argmax(dim=1)
#                 correct += (predictions == labels.to(DEVICE)).sum().item()

#         accuracy = correct / len(val_data)
        
#         # Print results of the training, and then save the trained model.
#         print(f"Epoch {epoch + 1}/{epochs} | "
#               f"loss: {total_loss / len(train_data):.3f} | "
#               f"validation accuracy: {accuracy:.1%}", flush=True)
#         if accuracy > best_accuracy:
#             best_accuracy = accuracy
#             torch.save(model.state_dict(), "vehicle_model.pth")

#     print("Best model saved as vehicle_model.pth")



# To get the bikes_ped_scooter weights would need to work with api keys
# instead going to manually train a YOLO26 model, hopefully
# this will also make the detectorModel even better as YOLO26 is more accurate than yolov8m.

# Get the image detection model.
detectorModel = YOLO("objectWeightsBest.pt")

# Get the image classification model
# NEED TO TRAIN THIS. WAITING ON TRAINING DATA.
vehicleTypeClassificationModel = YOLO("vehicletype-3_best.pt")
activityTypeClassificationModel = YOLO("activityTypeBest-2.pt")


# Open up the mp4 video. Later can convert this to use a webcam/connected camera for live viewing.
#cap = cv2.VideoCapture("IMG_8422.mov") # Video 1, Riding scooter
cap = cv2.VideoCapture("IMG_8423.MOV") # Video 2, Walking scooter
# Have a while loop that will run the image processing functions inside as long as the mp4 is running
while cap.isOpened():

    # get the next frame from the  video source,
    ret, frame = cap.read() # ret is boolean saying if therewas any read frame at all, frame is the returned frame
    
    # Break if nothins returned.
    if ret == False:
        break

    # Run model.track() on the png of the given frame,
    
    # Since frame returns as a numpy.ndarray, we can send it directly into the detectorModel.track()
    # ultralytics YOLO.track() both predicts the object label and tracks the object and assigns each
    # a unique ID for frame by frame tracking.
    # Use ByteTracker as right now the plan is to have a stationary camera so we won't need
    # camera motion compensation. https://github.com/FoundationVision/ByteTrack
    # Might have to switch to a different tracker if testing with ByteTracker doesn't work.
    # persist=True allows for continuous tracking across video frames.
    results = detectorModel.track(frame, persist=True, tracker="bytetrack.yaml")

    # TEMPORARY TESTING/PROTOTYPING
    # Use this code simply to see if the tracking is good, once that's sorted
    # go back to cv2.rectangle so we can add in labels for the other model.
    annotated_frame = frame.copy()
    
    
    # Now set up the framework to take the crops from results and run it through
    # our image-identification models to determine if it's an electronic or not
    # or if it's a normal bike.
    # YOLO has image classification as well, it might be easiest to go straight through
    # YOLO and not touch PyTorch at all to not have to worry about interfacing the two.
    # Just have to look into training YOLO models with custom image datasets without TXT labels.
    
    # That means the training data would have to be cropped accordingly...
    
    # If statement if nothing is detected to skip any further
    # image processing.
    if len(results) == 0:
        continue
    
    result = results[0]
    
    # For a given id, run an if statement to see if it's either a Scooter-Rider or bikerider
    # results.boxes.id -> returns the tracking IDs for each detection box if available. 
    for box in result.boxes:
        # For each bounding box detected in the frame run the following code
        
            

        
        name = result.names[int(box.cls)] # Get the predicted name of the crop
        # We will then use name for the if statement check.
        conf = float(box.conf) # get the confindence
        x1, y1, x2, y2 = box.xyxy[0].tolist() # get the pixel dimensions of the crop
        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)
        
        if box.id is not None:
            track_id = int(box.id.item())
        else:
            track_id = None
        
        # Create a custom label sting that we can add onto for each model that's run on a box.
        # Then, at the end, use cv2 to annotate that label onto each bounding box.
        objectLabel = f"ID:{track_id} | {name} {conf:.2f}"

        
        
        if name == "Scooter-Rider" or name == "bikerider":
            # if it is a Scooter-Rider/bike rider, get the crop of said object and
            # then run it through the ResNet-18 models.
            crop = frame[y1:y2, x1:x2]
            
            # Predict whether the vehicle is electric or not. Get the results from this prediction
            vehicle_result = vehicleTypeClassificationModel.predict(crop)[0]
            
            
            # Get the label that the model gives the highest probability of the
            # crop being, use this to run the next if statement.
            vehicle_name = vehicle_result.names[vehicle_result.probs.top1]
            # Also get the confidence of this prediction so we can include it in the annotated frame.
            vehicle_conf = float(vehicle_result.probs.top1conf)
            
            # Add vehicle name and confidence onto the label as a new line
            objectLabel += f"\n {vehicle_name} , {vehicle_conf:.2f}"
            
                # Another if statement to check the output ResNet-18 models to see if it's
                # an e-bike/e-scooter.
                
                    # If it is electric, then run the second ResNet-18 model to determine
                    # whether the object is being ridden/walked.
            if vehicle_name == "ebike" or vehicle_name == "escooter":
                
                activity_result = activityTypeClassificationModel.predict(crop, verbose=False)[0]
                activity_name = activity_result.names[activity_result.probs.top1]
                activity_conf = float(activity_result.probs.top1conf)
                
                objectLabel += f"\n {activity_name} , {activity_conf:.2f}"
        
        
                
    # Finally with all of these results, return back to each object ID,
    # either see if I can add onto the results from .track() to include the
    # identification labels from the two ResNet-18 predictions.


        # Now draw the bounding box and add the label for each identified object.
        # feed in the frame as a numpy array and then
        # feed in x1 x2 and y1 y2 as the top left/bottom right of the rectangle.
        cv2.rectangle(
            annotated_frame,
            (x1,y1),
            (x2,y2),
            color = (255,0,0), # Currently blue for all boxes, maybe add it later so that color of the box changes based of predicted labels.
            # So if someones riding an ebike it's red
            thickness = 2
            )
        
        # Now add the label onto the annotated frame for each crop.
        cv2.putText(
            annotated_frame,
            objectLabel,
            (x1,y1),
            fontFace = cv2.FONT_HERSHEY_PLAIN,
            fontScale = 1,
            color = (0,0,255), #Red font
            thickness = 2
            )

    # Move the cv2 opening window after all of the models are run.
    cv2.namedWindow('Tracking', cv2.WINDOW_NORMAL)
    
    cv2.imshow("Tracking", annotated_frame)

    # Allow the user to quit using q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()






