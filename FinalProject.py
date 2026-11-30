# Applications Programming Final Project: Speedway Spotter.

"""
Goal of this program is to see if it's possible to create a image detection program
that can run at real time and connect to a external camera and see if it can classify
between e-scooters and e-bikes and whether someone is actively riding them or walking alongside them.


"""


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

# Get the image detection model.
detectorModel = YOLO("bikes_ped_scooters_yolov8m.pt")

# Open up the mp4 video. Later can convert this to use a webcam/connected camera for live viewing.
cap = cv2.VideoCapture("path_to_your_video_file.mp4")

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
    results = detectorModel.track(frame, persist=True, tracker="")
    
    # use the results from the model.predict() to draw the bounding boxes
    # on each  frame. # NEED TO COMEBACK TO MAKE SURE BOUNDING BOXES ARE ACCURATE
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0].int()
        cls_name = results[0].names[int(box.cls)]
        conf = float(box.conf[0])

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{cls_name} {conf:.2f}"
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    
    cv2.imshow("Tracking", frame)
    
        
    
    # Then, send those crops to the trained ResNet-18 to get 
    # whether it's an e-bike/scooter or normal bike/scooter and whether
    # its being walked/ridden.

    
    # Since we're 
    #CLASSES1 = ["hatchback","other","pickup", "sedan", "suv"]


    # Allow the user to quit using q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()