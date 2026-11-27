# Session-6 stimulus source audit

Date: 2026-11-27

The supplied Cilia export `Eye-Tracking Dataset/Eye-tracking Output/6.csv` contains 18 shared stimulus identifiers, covering `Trial002` through `Trial019`:

```text
02 coucou d.jpg
03 devant.jpg
04 regard chien d.jpg
05 tete chien d.jpg
06 tete point chien d.jpg
07 devant point chien d.jpg
08 devant.jpg
09 voc chien d.jpg
10 voc devant.jpg
11 devant.jpg
12 yeux chat gauche.jpg
13 tete chat gauche.jpg
14 tete pointage chat gauche.jpg
15 devant point chat gauche.jpg
16 devant.jpg
17 voc chat gauche.jpg
18 voc devant.jpg
19 aurevoir.jpg
```

The supplied archive contains eye-tracking exports and participant metadata, but no corresponding `.jpg`, `.png`, video, or other visual-stimulus assets. There is therefore no local, reusable copy of the original stimuli to present in the webcam browser app.

Model 1 will use a fixed, versioned neutral substitute stimulus set named `webcam_session_6_substitute_v1`. It will preserve the 18 logical trial IDs for compatibility with the capture contract, but it must not be described as a reproduction of the Cilia session-6 tasks or used to make a direct performance comparison with Cilia/Tobii measurements.
