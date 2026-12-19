# Tennis Analytics Research

Undergraduate computer vision research conducted at the University of Notre Dame during Fall 2026.

## Project Overview

This project explores the feasibility of automated tennis line calling using footage from a moving, courtside camera, with the long-term goal of assisting referees through wearable camera technology such as Meta glasses.

The research focuses on three main challenges:

- Tennis ball tracking
- Automated bounce detection
- Court geometry reconstruction

## Research Contributions

- Ball trajectory extraction and automated bounce detection.
- Preliminary IN/OUT classification using homography transformations.
- Manual and automatic court reconstruction from moving-camera footage.
- Development of a custom dataset containing 62 annotated images and 16 court landmark types.
- Training of a custom YOLO pose estimation model for court landmark detection.
- Exploration of court geometry refinement, temporal tracking, and alternative ball tracking methods.

## Repository Structure

- `court/` — Computer vision and research scripts.
- `dataset/` — Tennis footage, annotated landmarks, and model training data.
- `output-videos/` — Experimental results and video demonstrations.
- `runs/` — Custom model weights and training results.
- `weights/` — Pretrained model weights.

## Current Status

This project is an experimental research prototype. Further development is needed to improve ball tracking, court reconstruction, and bounce localization before reliable automated line calling can be achieved.

## Acknowledgments and Original Contributions

This research builds upon the existing [tennis-analysis-with-cv](https://github.com/anushacodes/tennis-analysis-with-cv) repository, which served as a starting point for initial ball tracking and court detection.

The subsequent research, including automated bounce detection, preliminary line calling, custom dataset development, YOLO pose model training, moving-camera court reconstruction, and court geometry refinement, was conducted independently by Marco Basile at the University of Notre Dame during Fall 2026.

The original repository's commit history has been preserved to maintain attribution to its original contributors.
