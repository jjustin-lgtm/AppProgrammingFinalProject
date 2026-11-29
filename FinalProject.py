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


# TO DO for project:
    # bring in the training data,
    # not sure how the categories will need to be split up
    # but assuming There will be two different prediction models
    # first one predicts whether it's a normal bike, ebike, normal scooter, escooter, pedestrian
    # second one predicts whether it's being walked/ridden if the first one determines it's not
    # a pedestrian, so: bike walked, bike ridden, scooter walked, scooter ridden
    
    # Then, we'll need another prediction model(?) that'll be used to run a video through
    # the model, this one will be used to track objects frame by frame as the video progresses.
    # We will include an ID tag on top of it to just make sure that everything works properly
    