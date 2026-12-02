SPEEDWAY SPOTTER - riding vs walking dataset v4 (real photos, human-labeled sources)
Folders: riding/ (person riding a bike or e-scooter)  walking/ (person on foot with a bike: walking/pushing/holding it)
Each image is a crop around the person + their bike (like the crop your detector will produce at runtime).

SOURCES (file prefix)
 oi_  Open Images V6 (Google) visual-relationship annotations, human-labeled:
      riding = "person ON bicycle", walking = "person HOLDS bicycle" (and not on any bike).
      Extra geometry check from the labeled boxes: riding = person centered over the bike, feet above the wheels;
      walking = person's feet at ground level next to the bike. Images CC BY 2.0 (Flickr), annotations CC BY 4.0.
      https://storage.googleapis.com/openimages/web/index.html
 sg_  Partially Occluded E-Scooter Rider Dataset (Gilroy et al. 2022), e-scooter rider images (<50% occluded), Apache-2.0.
      https://github.com/SGPHD/Occluded-E-Scooter-Rider-Dataset
 ov_  Creative Commons photos via Openverse kept from v3.
Per-file source/license: credits.csv
Source counts in final set: {"riding": {"oi_": 264, "sg_": 3, "ov_": 68}, "walking": {"oi_": 386, "sg_": 0, "ov_": 44}}

CHECKS: every image also had to be picked as the right class (and at least 2x the other class) by BOTH CLIP ViT-B/32
and SigLIP, with face/portrait/selfie/group-of-people junk < 15%. Near-duplicates removed (16x16 dHash, incl. mirrored).
Max 500 per folder. Counts: {"riding": 335, "walking": 430}
Note: walking = 'not riding' (pushing, walking beside, or standing holding the bike) - which is what's allowed on Speedway.
Walking examples are bikes only (no open dataset labels people walking scooters).
