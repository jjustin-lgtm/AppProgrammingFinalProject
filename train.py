# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 03:17:13 2026

@author: justi
"""

# Import os to avoid the OMP: Error #15 duplication error.
# This train.py is simply made as a standalone to avoid timeout issues which would
# of caused the kernel to die if attempting to run it through Spyder.
# Because of that, this file needs to be run through Anaconda Prompt using "python train.py"
import os

os.environ['KMP_DUPLICATE_LIB_OK']='True'


from ultralytics import YOLO

if __name__ == '__main__':
    # Train our model off the pre-existing yolo26m weights.
    model = YOLO("yolo26m.pt")
    
    # code to train the object detection YOLO model, run from commands into the console.
    # comment out if new model weights aren't needed. # Should automatically output trained weights.
    results = model.train(
        data="Bikes- ped- scooters.v6i.yolo26/data.yaml",
        epochs = 100, # default is 100 epochs, not sure if that's too high since previous epochs was only 10.
        time = 6, # Set that the max training time is six hours
        device="0" # Set to GPU for faster training
        )
        
    print("Training COmplete!")