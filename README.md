# Scooter Spotting (Speedway Spotter)

**ME 369P – Application Programming for Engineers, Fall 2026**
Team 10 (Logis): Emiliano Garcia, Justin Nguyen, Katherine Dial

## Presentation

Our final presentation slides are here:
https://docs.google.com/presentation/d/1flhm7bI0kDCMgpXNKNzcW9UKqScK5_GDnpiQVNmvIOg/edit?usp=sharing

## What our project does

Starting Aug. 24, 2026, UT made Speedway part of a "Pedestrian Friendly Zone." People on e-bikes and e-scooters have to get off and walk them, but regular pedal bikes can still be ridden. ([UT announcement](https://parking.utexas.edu/news/pedestrian-friendly-zone-takes-effect-aug-24))

Our goal was a program that watches a camera on Speedway and flags people who are still **riding** an e-bike or e-scooter. That could help UT figure out which signs and barriers actually work.

## How it works

Every frame of the video goes through 3 YOLO models (from the Ultralytics library):

1. **Detector** (`objectWeightsBest.pt`): finds people and labels them `Pedestrian`, `Scooter-Rider`, `bikerider`, or `wheelchair`. It also uses ByteTrack (built into Ultralytics) to give each person an ID number that stays the same from frame to frame.
2. **Vehicle type classifier** (`vehicletype-3_best.pt`): if the detector found a scooter rider or bike rider, we crop out that box and this model guesses `bike`, `ebike`, `escooter`, or `scooter` (kick scooter).
3. **Riding vs walking classifier** (`activityTypeBest-2.pt`): only runs if the vehicle is an `ebike` or `escooter`. It guesses whether the person is `riding` or `walking` it.

OpenCV reads the video, draws a box around each person, and writes all the labels and confidence scores on top.

## Setup

You need Python 3 (we used Anaconda) and these packages:

```
pip install ultralytics opencv-python lap
```

Installing `ultralytics` also installs PyTorch. `lap` is needed for the tracker.

Then download the code:

```
git clone https://github.com/jjustin-lgtm/AppProgrammingFinalProject.git
cd AppProgrammingFinalProject
```

## How to run it

```
python FinalProject.py
```

- A window called "Tracking" opens and plays our test video `IMG_8423.MOV` with the boxes and labels drawn on.
- Press **q** to quit.
- To use our other test video, swap which `cv2.VideoCapture(...)` line is commented out (around line 152). `IMG_8422.mov` is someone riding a scooter and `IMG_8423.MOV` is someone walking one.
- To use a webcam instead of a video file, change that line to `cv2.VideoCapture(0)`.

Right now every box is drawn in blue with the labels on it. Making the box turn red for someone riding an e-vehicle is something we planned but didn't finish.

## Training the models yourself (optional)

`train.py` is the script we used to train the models. Run it from Anaconda Prompt with `python train.py` (it takes a long time, so running it inside Spyder made the kernel die). Right now only the riding vs walking model is uncommented. The detector and vehicle type training code is in there too, just commented out. The detector training uses `device="0"`, which means it needs an NVIDIA GPU.

Training results (loss curves, confusion matrices, etc.) are saved in the `runs/` folder.

## What's in this repo

| File / folder | What it is |
|---|---|
| `FinalProject.py` | The main program |
| `train.py` | Script we used to train the models |
| `objectWeightsBest.pt` | Our trained detector |
| `vehicletype-3_best.pt` | Our trained vehicle type classifier |
| `activityTypeBest-2.pt` | Our trained riding vs walking classifier |
| `yolo26m.pt`, `yolo26n-cls.pt` | Starting weights from Ultralytics that we trained on top of |
| `Bikes- ped- scooters.v6i.yolo26/` | Detector training data (from Roboflow) |
| `speedway_vehicle_types_v3/` | Vehicle type training images (+ the `_split` version Ultralytics made) |
| `speedway_riding_vs_walking_v4/` | Riding vs walking training images (+ the `_split` version) |
| `IMG_8422.mov`, `IMG_8423.MOV` | Test videos we filmed on campus |
| `runs/` | Training logs and graphs |

## Where our data came from

- **Detector:** the "Bikes, ped, scooters" dataset (v6) on Roboflow Universe, MIT license: https://universe.roboflow.com/engs-89/bikes-ped-scooters/dataset/6
- **Vehicle type images:** e-bike and bike photos from the Hugging Face dataset `AtAndDev/clip-bicycle-e-bike` (https://huggingface.co/datasets/AtAndDev/clip-bicycle-e-bike), and scooter/e-scooter photos from Creative Commons images on Openverse (https://openverse.org). Credits are in `speedway_vehicle_types_v3/credits_openverse.csv`.
- **Riding vs walking images:** Google Open Images V6 (https://storage.googleapis.com/openimages/web/index.html), the Partially Occluded E-Scooter Rider Dataset (https://github.com/SGPHD/Occluded-E-Scooter-Rider-Dataset), and Openverse photos. Credits are in `speedway_riding_vs_walking_v4/credits.csv`.
- We scraped about 8,000 images and filtered them down using the CLIP and SigLIP AI models plus duplicate checks. The README.txt in each dataset folder explains exactly how. The images were not checked by hand.

## Results and limitations

We tested on two videos we filmed on campus. Honestly, the model doesn't work well yet. The main reasons:

- **Not enough of the right data.** We found 0 images of people walking an e-scooter, which is the main thing we needed. The riding vs walking images are about 95% regular bicycles.
- **The models learned backgrounds instead of vehicles.** A lot of e-bike photos look AI-made, "scooter" photos were mostly skatepark tricks, and "e-scooter" photos were mostly parked rentals. On our footage, the vehicle model called e-scooters a "bike" 44% of the time.
- **Our test scores were misleading.** We split the images randomly instead of by video, so near-identical frames ended up in both training and testing.
- **It judges every frame by itself.** The label for the same person can flip from frame to frame.

If we kept going, we would film and label our own Speedway footage from where the real camera would go, split data by video, and use the tracking IDs to smooth the labels over time.

## Packages and references

- Ultralytics YOLO: https://docs.ultralytics.com/
- Ultralytics tracking (ByteTrack): https://docs.ultralytics.com/modes/track/
- OpenCV: https://docs.opencv.org/4.x/d7/dfc/group__highgui.html
- ByteTrack paper: https://arxiv.org/abs/2110.06864
