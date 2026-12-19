# ✋ Air Canvas

### Draw in the Air. Create Without Touching the Screen.

Air Canvas is a real-time computer vision project that allows users to draw in the air using hand gestures. It uses hand tracking and machine learning to recognize drawn English alphabets (A–Z).

The project combines Python, OpenCV, MediaPipe, and ONNX Runtime to create an interactive touch-free drawing experience.

## ✨ Features

- **Air Drawing:** Draw using your index finger.
- **Hand Tracking:** Detects hand landmarks in real time.
- **Gesture Recognition:** Uses hand gestures to control drawing.
- **Alphabet Recognition:** Recognizes English alphabets (A–Z) using an ONNX model.
- **Interactive Controls:** Clear drawings, recognize characters, and exit the application using keyboard shortcuts.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Camera access and image processing |
| MediaPipe | Real-time hand tracking |
| NumPy | Numerical and array operations |
| ONNX Runtime | Machine learning model inference |

## 📂 Project Structure

```text
Air-Canvas/
│
├── README.md
├── air.py
├── alphabet_model.onnx
├── hand_landmarker.task
└── requirements.txt
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Cupidbumble10/Air-Canvas.git
```

### 2. Navigate to the project directory

```bash
cd Air-Canvas
```

### 3. Install dependencies

```bash
pip install opencv-python mediapipe numpy onnxruntime
```

### 4. Run the application

```bash
python air.py
```

**Note:** Make sure both model files are present in the project directory before running the application. A working webcam is also required.

## 🎮 Keyboard Controls

| Key | Function |
|---|---|
| C | Clear the drawing |
| R | Recognize the drawn alphabet |
| Q | Quit the application |

## 🧠 How It Works

1. The webcam captures real-time video.
2. MediaPipe detects and tracks hand landmarks.
3. Finger gestures are used to control the drawing process.
4. The application captures the drawing.
5. The ONNX alphabet recognition model predicts the drawn character.

## 🚀 Future Improvements

- Word and sentence recognition.
- Improved drawing accuracy and stability.
- Support for multiple languages.
- Better gesture-based controls.
- User-friendly graphical interface.

## 👩‍💻 Developer

**Vanshika Panchal**

- GitHub: [@Cupidbumble10](https://github.com/Cupidbumble10)
- LinkedIn: [Connect with me](https://www.linkedin.com/in/vanshika-p-849786304/)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Air Canvas — Bringing creativity into the air.**
