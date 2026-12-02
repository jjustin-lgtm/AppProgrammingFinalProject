SPEEDWAY SPOTTER - riding vs walking dataset v3 (triple-checked)
Folders: riding/ walking/ (ImageFolder layout). Creative Commons photos via Openverse.

HOW EVERY IMAGE WAS CHECKED (all 3 must pass)
 1) CLIP ViT-B/32 (zero-shot): the folder's label must be the #1 match out of the target classes AND junk classes
    (close-up face, portrait, selfie, group of people standing around, person with no vehicle, parked bike, car,
    animal, motorcycle/moped, mobility scooter, street scene, drawing/text, toy, close-up part); face/people
    junk must total <15%.
 2) YOLOS object detector (COCO): rejects photos with 3+ people, a person filling >30% of the frame, big
    cars/trucks, animals. Also requires 1-2 people + a detected bike/motorcycle/skateboard overlapping the main person, and the geometry must match the label: riding = person centered over the vehicle with feet above the wheels' ground line; walking = person beside it with feet on the ground.
 3) SigLIP (a different AI model, independent second opinion): must also pick the folder's label as #1.
 Survivors ranked by how confident both AI models are; top 500 max per folder kept.
Duplicates: every image was fingerprinted (16x16 difference hash, also checked mirrored); near-identical copies
 (resized / re-saved / same photo in two folders) were removed, keeping only the highest-confidence one.
Counts: riding: 80, walking: 69
Not hand-checked by a human - still skim before training, but faces / people hanging out / random junk
should be gone. Credits + licenses for Openverse photos: credits_openverse.csv (some NC/ND, fine for class use).
