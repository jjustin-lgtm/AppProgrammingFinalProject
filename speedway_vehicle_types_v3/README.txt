SPEEDWAY SPOTTER - vehicle type dataset v3 (triple-checked)
Folders: ebike/ bike/ escooter/ scooter/ (ImageFolder layout)
Sources: hf_* = Hugging Face AtAndDev/clip-bicycle-e-bike (class use only); ov_* = Creative Commons via Openverse.

HOW EVERY IMAGE WAS CHECKED (all 3 must pass)
 1) CLIP ViT-B/32 (zero-shot): the folder's label must be the #1 match out of the target classes AND junk classes
    (close-up face, portrait, selfie, group of people standing around, person with no vehicle, parked bike, car,
    animal, motorcycle/moped, mobility scooter, street scene, drawing/text, toy, close-up part); face/people
    junk must total <15%.
 2) YOLOS object detector (COCO): rejects photos with 3+ people, a person filling >30% of the frame, big
    cars/trucks, animals. bike/ebike: a bicycle (or motorcycle-like e-bike) must be detected and take up >=6% of the frame. scooter folders: rejected if a bicycle or moped is detected prominently.
 3) SigLIP (a different AI model, independent second opinion): must also pick the folder's label as #1.
 Survivors ranked by how confident both AI models are; top 500 max per folder kept.
Duplicates: every image was fingerprinted (16x16 difference hash, also checked mirrored); near-identical copies
 (resized / re-saved / same photo in two folders) were removed, keeping only the highest-confidence one.
Counts: ebike: 500, bike: 500, escooter: 147, scooter: 196
Not hand-checked by a human - still skim before training, but faces / people hanging out / random junk
should be gone. Credits + licenses for Openverse photos: credits_openverse.csv (some NC/ND, fine for class use).
