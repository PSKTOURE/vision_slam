# Vision SLAM Project

## Overview
This project implements various computer vision and SLAM (Simultaneous Localization and Mapping) techniques for 3D reconstruction, camera calibration, depth estimation, and image registration. It provides tools and scripts for processing image datasets, reconstructing 3D scenes, and visualizing results.

## Directory Structure
- `src/` - Main source code for SLAM, depth estimation, homography, utilities, and the web app.
  - `app/` - Web application (Gradio and Flask) for visualization and interaction.
  - `depth/` - Depth estimation modules.
  - `homography/` - Homography and image registration modules.
  - `utils/` - Utility functions for calibration, camera handling, and image resizing.
- `images/` - Datasets for testing and evaluation (bark, boat, graf, templeRing, vikings, wall, etc.).
- `cam_calib/` - Camera calibration files.
- `test/` - Test scripts and Jupyter notebooks for experiments and validation.
- `presentation/` & `resume_rapport/` - Project documentation and reports.

## Features
- Camera calibration and parameter estimation
- Depth estimation from images
- Homography and image registration
- 3D reconstruction from multiple views
- Web-based visualization (Gradio/Flask)
- Test scripts and Jupyter notebooks for experimentation

## Installation
1. Clone the repository:
    ```fish
    git clone git@github.com:PSKTOURE/vision_slam
    cd vision_slam
    ```
2. Install dependencies:
    ```fish
    pip install -r requirements.txt
    ```
    Additional dependencies for some modules may be listed in `test/sfm/environment.yml`.

## Usage
- Run main scripts from `src/` for reconstruction, calibration, and registration.
- Launch the web app:
    ```fish
    python src/app/app.py
    ```
- Use test scripts and notebooks in `test/` for experiments.

## Datasets
- Place your image datasets in the `images/` folder. Pre-existing datasets include bark, boat, graf, templeRing, vikings, and wall.

## Documentation
- See `presentation/main.pdf` and `resume_rapport/main.pdf` for detailed project reports.

## License
See `test/sfm/LICENSE` for license information.

## Acknowledgements
- Open3D, COLMAP, OpenCV, Gradio, Flask, Dash, and other open-source libraries.
