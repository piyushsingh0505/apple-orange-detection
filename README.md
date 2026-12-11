# Apple & Orange Detection

A lightweight Streamlit application that finds apples and oranges in one image using classical computer vision. The detector uses OpenCV and NumPy only: no pretrained model, machine learning detector, neural network, or online detection API is used.

## Project files

```text
apple_orange_detection/
├── app.py
├── detector.py
├── config.py
├── requirements.txt
├── README.md
├── input/
│   └── sample_fruits.png
└── output/
    └── sample_fruits_detected.png
```

The included input is the supplied fruit image. The output folder is also where images processed in the app are saved.

## Technologies

- Python 3.10 or newer
- OpenCV (`opencv-python-headless`)
- NumPy
- Streamlit

## Install and run

From this directory, create and activate a virtual environment, then install the listed packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate with `.venv\\Scripts\\activate` instead. The interface opens in a browser. Upload a JPG, JPEG, or PNG, then click **Detect Objects**. It shows the source and annotated image, reports Apple, Orange, and total counts, and offers the annotated PNG for download. The annotated image is saved automatically to `output/<uploaded-name>_detected.png`.

The included sample can be tested by uploading `input/sample_fruits.png` in the interface. To call the detector from another Python script:

```python
from detector import detect_objects, load_image

image = load_image("input/sample_fruits.png")
result = detect_objects(image)
print(result["apple_count"], result["orange_count"], result["total_count"])
```

## Detection method

1. OpenCV decodes the image as BGR; a small Gaussian blur reduces pixel noise.
2. The image is converted from BGR to HSV.
3. Configurable HSV ranges build an apple mask (red hue at both ends of the hue scale and green) and a separate orange mask.
4. Morphological opening removes isolated specks; closing fills small gaps in fruit regions.
5. Connected regions are examined with `findContours`. For joined blobs, distance-transform seed regions are passed through OpenCV watershed segmentation to try to split touching fruits.
6. OpenCV's gradient Hough circle transform supplies additional geometric proposals when color variation breaks one fruit into several mask patches. Each proposal must have enough saturated fruit-color pixels inside it and is labeled by HSV hue votes.
7. Contour and circle candidates are checked by area, perimeter, circularity, solidity, and bounding-box aspect ratio. Small and implausibly shaped regions are discarded.
8. Bounding boxes are drawn on a copy of the original image. Highly overlapping same-class boxes are suppressed to reduce duplicate counts.

## Tuning

Edit `config.py` to adjust the HSV ranges, morphology kernel, minimum contour area, circularity, solidity, aspect ratio, or watershed seed threshold. OpenCV Hue uses a range of 0–179. Thresholds are image-dependent, so adjust them when fruit color, lighting, or camera white balance changes.

## Limitations

This is a heuristic assignment project, not a general-purpose detector, and it does not guarantee that every fruit will be found. Fruit with colors outside the configured ranges, strong shadows, glare, patterned backgrounds, occlusion, or touching surfaces can be missed or merged. Similar-colored background objects can also pass the filters. Watershed helps when touching fruit have distinct distance-transform peaks but cannot reliably recover fully hidden boundaries. Review the boxes and tune `config.py` for the target images.

## Sample input and output

- Input: `input/sample_fruits.png` (the supplied image).
- Processed output: `output/sample_fruits_detected.png`.
- The included sample run detects 8 apples and 6 oranges (14 total).
- To process a different image, upload it in Streamlit; both the displayed result and a downloadable PNG are provided.
