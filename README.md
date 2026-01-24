# Facial Emotion Recognition (FRE)

This project implements a real-time facial emotion recognition system. It uses **Mediapipe** for robust face detection and a custom Deep Learning model (**CNN**) built with **TensorFlow/Keras** to classify facial expressions into 7 categories.

## 🚀 Features
- **Real-time Detection**:Captures video from the webcam and detects emotions on the fly.
- **7 Emotions Supported**: Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral.
- **Robust Face Detection**: Uses Google's Mediapipe for accurate face tracking.
- **Smoothed Predictions**: Uses a deque buffer to smooth out emotion predictions and reduce flickering.
- **Custom Training**: Includes a full training script to train the model on your own dataset.

## 🛠️ Tech Stack
- **Python** 3.x
- **TensorFlow / Keras** (Deep Learning)
- **OpenCV** (Computer Vision)
- **Mediapipe** (Face Detection)
- **NumPy & Pandas** (Data Processing)

## 📂 Project Structure
- `realtime_emotion_detection.py`: Main script to run real-time emotion detection via webcam.
- `train_emotion_model.py`: Script to train the CNN model on a dataset.
- `requirements.txt`: List of dependencies.
- `emotion_model.h5`: Pre-trained Keras model file.
- `detect.py` & `webcam_test.py`: Helper/test scripts.
- `data/`: Directory to store training and validation datasets (e.g., FER-2013).

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone <repository_url>
   cd FRE
   ```

2. **Install dependencies**:
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Usage

### 1. Real-time Emotion Detection
To start the webcam and detect emotions:
```bash
python realtime_emotion_detection.py
```
- The application will open a window showing the webcam feed.
- Faces will be highlighted with a bounding box and the predicted emotion.
- Press **'q'** to quit the application.

### 2. Training the Model
To train the model from scratch:
1. Ensure you have your dataset in the `data/` directory (structure: `data/train` and `data/test` with subfolders for each emotion).
2. Run the training script:
```bash
python train_emotion_model.py
```
- The script uses data augmentation and saves the best model as `emotion_model.h5`.

## 🧠 Model Details
The model is a Convolutional Neural Network (CNN) with:
- Multiple Conv2D and MaxPooling layers.
- Batch Normalization and Dropout for regularization.
- Input size: 48x48 grayscale images.
- Output: Softmax probability for 7 classes.

## 🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.
