# Vehicle Defect Detection using Machine Learning

I built this project to explore how machine learning can help identify defective components during manufacturing. The idea is simple: give a trained model an image of a component and let it predict whether the component is normal or defective.

Rather than using a deep learning model, I wanted to see how well four traditional machine learning algorithms would perform on image data. This also made it easier to understand the preprocessing, training and evaluation involved in the project.

## Dataset

I used the [MVTec Anomaly Detection (AD) dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). It contains images of different industrial objects and textures. Since the project is related to vehicle manufacturing, I selected only three relevant component categories: cables, screws and metal nuts.

The dataset is not a collection of complete vehicles or images from an automotive assembly line. This project uses industrial components as a prototype for automotive quality inspection.

| Dataset split | Images |
| --- | ---: |
| Training | 832 |
| Validation | 178 |
| Testing | 179 |
| Total | 1,189 |

The original dataset has defect-free training images. For this project, I combined the labeled normal and defective images and created a new stratified 70:15:15 split for supervised binary classification. This is different from the original MVTec anomaly detection benchmark protocol.

The labels are `0` for normal and `1` for defective.

## What I did

1. Loaded the selected image categories and created a table of image paths and labels.
2. Checked the images for unreadable files, duplicates and conflicting labels. No images needed to be removed from the 1,189 selected images.
3. Explored the data and checked the class distribution.
4. Split the dataset into training, validation and testing sets.
5. Converted the images to grayscale, resized them to 64 × 64 pixels and normalized the pixel values.
6. Used Histogram of Oriented Gradients (HOG) to extract 1,764 numerical features from each image.
7. Trained four models and tried different hyperparameter settings.
8. Compared the models using validation F1-score and evaluated them on the separate test set.
9. Saved the trained models and experimental results for later use.

## Models and results

These are the results from my Kaggle run on the final test set.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 68.72% | 39.22% | 44.44% | 41.67% | 70.66% |
| K-Nearest Neighbors | 77.65% | 60.87% | 31.11% | 41.18% | 61.53% |
| Decision Tree | 61.45% | 28.57% | 35.56% | 31.68% | 52.01% |
| Random Forest | 77.65% | 100.00% | 11.11% | 20.00% | 69.20% |

Logistic Regression was selected as the best model because it achieved the highest validation F1-score (42.22%), with `C = 10`. Although KNN and Random Forest had higher test accuracy, they missed more defects. Random Forest, for example, detected only 5 of the 45 defective test images, while Logistic Regression detected 20.

This helped me understand why accuracy alone is not always a good measure of performance, especially when the classes are imbalanced.

## How the model learns weights and bias

Logistic Regression assigns a weight to each input feature and learns an intercept (bias). The model first standardizes the HOG features using a `StandardScaler` fitted on the training set. It then calculates a score and converts it to a probability using the sigmoid function:

```text
z = w1*x1 + w2*x2 + ... + w1764*x1764 + b
P(defective) = 1 / (1 + exp(-z))
```

Here, `x` represents standardized HOG features, `w` represents the learned weights and `b` is the bias. The L-BFGS optimizer adjusts the parameters during training to minimize regularized logistic loss. Class balancing is used to give more importance to the minority class.

My saved model contains 1,764 learned weights, a bias of approximately -5.293488 and 91 reported optimization iterations. The best regularization parameter was `C = 10`, selected from 0.1, 1 and 10. A larger C means weaker regularization; C is not a learned weight or a learning rate.

To inspect the model after loading it:

```python
lr = model.named_steps['logisticregression']
print('Number of weights:', lr.coef_.size)
print('First 10 weights:', lr.coef_[0, :10])
print('Bias:', lr.intercept_[0])
print('Iterations:', lr.n_iter_[0])
```

The saved model contains the final weights and bias, not their values at every training iteration. A separate training experiment would be needed to record how they change over time.

## Running the project on Kaggle

1. Open [Kaggle Notebooks](https://www.kaggle.com/code) and import the project `.ipynb` file.
2. Attach the MVTec AD dataset using **Add Input**. The dataset should contain `cable`, `screw` and `metal_nut` folders, each with `train/good` and `test` folders.
3. Keep the accelerator set to CPU. A GPU is not required.
4. Run the cells in order. The notebook saves the trained models and results under `/kaggle/working/vehicle_defect_results/` and creates `vehicle_defect_results.zip`.

## Making predictions on new images

The trained model can be reused without training it again. For the best chance of a useful prediction, use a clear photograph of a single cable, screw or metal nut, preferably with a simple background and similar lighting to the original dataset.

### 1. Prepare the model and images

- Extract the results ZIP and keep `best_model.joblib` in the project folder, or use the file already saved in the Kaggle working directory.
- Put new images in a folder named `new_images` on your computer. On Kaggle, upload the images using **Add Input** and copy the actual folder path from the Input sidebar.
- If you are running locally, install the required packages:

```bash
python -m pip install numpy pandas matplotlib scikit-learn==1.6.1 scikit-image Pillow joblib ipython
```

The exported model was saved with scikit-learn 1.6.1. For reliable model loading, use the same training environment and package versions where possible. Only load joblib files from trusted sources.

### 2. Run the prediction code

The following code can run in a separate notebook or Python environment. It uses the same HOG settings as the training code. Change `MODEL_PATH` and `IMAGE_DIR` to match your files.

```python
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from skimage.feature import hog

# Local paths (replace them if necessary)
MODEL_PATH = Path('best_model.joblib')
IMAGE_DIR = Path('new_images')

# Example Kaggle paths:
# MODEL_PATH = Path('/kaggle/working/vehicle_defect_results/best_model.joblib')
# IMAGE_DIR = Path('/kaggle/input/YOUR_ACTUAL_IMAGE_FOLDER')

model = joblib.load(MODEL_PATH)


def extract_features(path):
    with Image.open(path) as img:
        gray = ImageOps.exif_transpose(img).convert('L')
        gray = gray.resize((64, 64), Image.Resampling.BILINEAR)
        pixels = np.asarray(gray, dtype=np.float32) / 255.0

    features = hog(
        pixels,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True
    )
    return features.astype(np.float32).reshape(1, -1)


if not IMAGE_DIR.is_dir():
    raise FileNotFoundError(f'Image folder not found: {IMAGE_DIR}')

images = sorted(
    p for p in IMAGE_DIR.rglob('*')
    if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
)
if not images:
    raise FileNotFoundError('No supported images found.')

results = []
positive_index = list(model.classes_).index(1)

for path in images:
    try:
        features = extract_features(path)
    except (OSError, ValueError) as error:
        print(f'Skipping {path.name}: {error}')
        continue

    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0, positive_index])
    label = 'Defective' if prediction == 1 else 'Normal'

    results.append({
        'Image': str(path.relative_to(IMAGE_DIR)),
        'Prediction': label,
        'Estimated defect probability (%)': round(probability * 100, 2)
    })

    with Image.open(path) as img:
        plt.imshow(img.convert('RGB'))
    plt.title(f'{label} | Defect probability: {probability:.1%}')
    plt.axis('off')
    plt.show()

predictions = pd.DataFrame(results)
print(predictions.to_string(index=False))
predictions.to_csv('new_predictions.csv', index=False)
```

The saved model is a pipeline that already contains the fitted scaler. Do not fit another scaler on the new images. The predicted probability is a model estimate, not a guarantee that a component is defective or safe.

## What I learned and what can be improved

This project helped me understand the full ML workflow, from handling raw images to saving and reusing a trained model. It also showed me the importance of choosing a suitable evaluation metric.

The results are a useful starting point, but the model is not reliable enough for real manufacturing inspection. Even the selected model missed 25 out of 45 defective test images. Small defects can be lost during resizing, and HOG does not capture all the information present in the original colour images. New photographs may have different backgrounds, camera angles and lighting, so performance may change. External validation on independently collected and manually labeled images would help measure this. I have not included unverified external-test results here.

In the future, I would like to try higher-resolution images, improved features, better handling of class imbalance and CNN-based approaches. I would also like to test the model on actual automotive assembly-line images.

## Tools used

Python, NumPy, Pandas, Matplotlib, Pillow, Scikit-image, Scikit-learn, Joblib and Kaggle Notebooks.

## Reference

Bergmann, P., Fauser, M., Sattlegger, D., and Steger, C. (2019). MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection. CVPR 2019. [Dataset and paper](https://www.mvtec.com/research-teaching/datasets/mvtec-ad).

The dataset is not included in this repository. Obtain it from the original source and follow its license terms.
