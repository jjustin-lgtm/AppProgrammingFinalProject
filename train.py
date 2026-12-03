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
    # # Train our model off the pre-existing yolo26m weights.
    # model = YOLO("last.pt")
        
    # # code to train the object detection YOLO model, run from commands into the console.
    # # comment out if new model ts aren't needed. # Should automatically output trained weights.
    # results = model.train(
    #     data="Bikes- ped- scooters.v6i.yolo26/data.yaml",
    #     epochs = 100, # default is 100 epochs, not sure if that's too high since previous epochs was only 10.
    #     patience = 50,
    #     save = True,
    #     resume = True,
        
    #     device="0" # Set to GPU for faster training
    #     )
    
    
    
    
    # # The following code is used to train the two classify models
    #     # Model 1: vehicle type (ebike / escooter / bike / scooter)
    # model1 = YOLO("yolo26n-cls.pt")
    # model1.train(
    #     data="speedway_vehicle_types_v3",
    #     epochs=10,
    #     imgsz=640,
    #     batch=8,
    #     name="vehicletype",
    #     workers=0,
    #     time = 4
    # )
    
    # Model 2: predict whether the user is walking or riding their vehicle.
    # Not sure, but if this accuracy of this model ends up being low we 
    # might have to train two different activity_type models, one for ebikes and one for escooters.
    # I imagine that having people walking both ebikes and escooters may cause a lot of issues
    # with training the model.
    model2 = YOLO("yolo26n-cls.pt")
    model2.train(
        data="speedway_riding_vs_walking_v4",
        epochs=10,
        imgsz=640,
        batch = 16,
        workers = 0,
        name="activitytype",
        time = 4
    )
            
    print("Training COmplete!")