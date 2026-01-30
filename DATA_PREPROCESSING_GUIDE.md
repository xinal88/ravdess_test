# 📊 Data Preprocessing Guide

## ✅ Yes, the Code Has Data Preprocessing!

Your codebase already includes a complete data preprocessing pipeline. Here's what it does:

---

## 🔍 Existing Preprocessing Pipeline

### 1. Video Preprocessing (`datasets/ravdess.py`)

**What it does:**
- Loads video frames from `.npy` files
- Converts to PIL Images
- Applies spatial transformations

**Code:**
```python
def video_loader(video_dir_path):
    video = np.load(video_dir_path)    # Load .npy file
    video_data = []
    for i in range(np.shape(video)[0]):
        video_data.append(Image.fromarray(video[i,:,:,:]))  # Convert to PIL
    return video_data
```

### 2. Audio Preprocessing (`datasets/ravdess.py`)

**What it does:**
- Loads audio from `.wav` files
- Extracts MFCC features (10 coefficients)
- Resamples to 22050 Hz

**Code:**
```python
def load_audio(audiofile, sr):
    audios = librosa.core.load(audiofile, sr)
    y = audios[0]
    return y, sr

def get_mfccs(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=10)
    return mfcc
```

### 3. Data Augmentation (`transforms.py`)

**Training augmentations:**
- Random horizontal flip
- Random rotation
- Normalization

**Code:**
```python
video_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotate(),
    transforms.ToTensor(opt.video_norm_value)
])
```

---

## 📁 Required Data Format

### Input Format:

Your dataset should be structured like this:

```
ravdess_preprocessing/
├── annotations.txt          # Format: video_path;audio_path;label;split
├── video/
│   ├── actor01_video01.npy
│   ├── actor01_video02.npy
│   └── ...
└── audio/
    ├── actor01_audio01.wav
    ├── actor01_audio02.wav
    └── ...
```

### Annotations File Format:

```
video/actor01_video01.npy;audio/actor01_audio01.wav;1;training
video/actor01_video02.npy;audio/actor01_audio02.wav;2;training
video/actor02_video01.npy;audio/actor02_audio01.wav;3;validation
video/actor03_video01.npy;audio/actor03_audio01.wav;1;testing
```

**Format:** `video_path;audio_path;label;split`
- `video_path`: Path to .npy video file
- `audio_path`: Path to .wav audio file
- `label`: Emotion label (1-8)
- `split`: training | validation | testing

---

## 🔧 If You Need to Preprocess Raw RAVDESS Data

If you have raw RAVDESS videos and need to convert them, here's a preprocessing script:

### Create: `preprocess_ravdess.py`

```python
import os
import cv2
import numpy as np
import librosa
from pathlib import Path
from tqdm import tqdm

def extract_frames_from_video(video_path, output_path, target_frames=15, size=224):
    """
    Extract frames from video and save as .npy
    
    Args:
        video_path: Path to input video
        output_path: Path to save .npy file
        target_frames: Number of frames to extract
        size: Frame size (224x224)
    """
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Sample frames uniformly
    frame_indices = np.linspace(0, total_frames-1, target_frames, dtype=int)
    
    frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # Resize and convert BGR to RGB
            frame = cv2.resize(frame, (size, size))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    
    cap.release()
    
    # Save as numpy array [T, H, W, C]
    frames = np.array(frames)
    np.save(output_path, frames)
    
    return frames.shape

def extract_audio_from_video(video_path, output_path):
    """
    Extract audio from video and save as .wav
    
    Args:
        video_path: Path to input video
        output_path: Path to save .wav file
    """
    # Use ffmpeg to extract audio
    os.system(f'ffmpeg -i "{video_path}" -vn -acodec pcm_s16le -ar 22050 -ac 1 "{output_path}" -y -loglevel quiet')

def create_annotations(data_dir, output_file, train_ratio=0.7, val_ratio=0.15):
    """
    Create annotations.txt file
    
    Args:
        data_dir: Directory containing processed data
        output_file: Path to save annotations.txt
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
    """
    video_dir = os.path.join(data_dir, 'video')
    audio_dir = os.path.join(data_dir, 'audio')
    
    # Get all video files
    video_files = sorted([f for f in os.listdir(video_dir) if f.endswith('.npy')])
    
    # Shuffle and split
    np.random.shuffle(video_files)
    n_total = len(video_files)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    with open(output_file, 'w') as f:
        for i, video_file in enumerate(video_files):
            # Determine split
            if i < n_train:
                split = 'training'
            elif i < n_train + n_val:
                split = 'validation'
            else:
                split = 'testing'
            
            # Get corresponding audio file
            audio_file = video_file.replace('.npy', '.wav')
            
            # Extract label from filename (RAVDESS format: 03-01-XX-...)
            # XX is the emotion code
            parts = video_file.split('-')
            if len(parts) >= 3:
                label = int(parts[2])
            else:
                label = 1  # Default
            
            # Write annotation
            video_path = f'video/{video_file}'
            audio_path = f'audio/{audio_file}'
            f.write(f'{video_path};{audio_path};{label};{split}\n')
    
    print(f"Created annotations with {n_train} train, {n_val} val, {n_total-n_train-n_val} test samples")

def preprocess_ravdess_dataset(raw_data_dir, output_dir):
    """
    Main preprocessing function
    
    Args:
        raw_data_dir: Directory with raw RAVDESS videos
        output_dir: Directory to save processed data
    """
    # Create output directories
    os.makedirs(os.path.join(output_dir, 'video'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'audio'), exist_ok=True)
    
    # Get all video files
    video_files = []
    for root, dirs, files in os.walk(raw_data_dir):
        for file in files:
            if file.endswith(('.mp4', '.avi', '.mov')):
                video_files.append(os.path.join(root, file))
    
    print(f"Found {len(video_files)} videos")
    
    # Process each video
    for video_path in tqdm(video_files, desc="Processing videos"):
        filename = Path(video_path).stem
        
        # Extract frames
        video_output = os.path.join(output_dir, 'video', f'{filename}.npy')
        try:
            shape = extract_frames_from_video(video_path, video_output)
            print(f"  Video: {filename} -> {shape}")
        except Exception as e:
            print(f"  Error processing video {filename}: {e}")
            continue
        
        # Extract audio
        audio_output = os.path.join(output_dir, 'audio', f'{filename}.wav')
        try:
            extract_audio_from_video(video_path, audio_output)
            print(f"  Audio: {filename}")
        except Exception as e:
            print(f"  Error extracting audio {filename}: {e}")
    
    # Create annotations
    annotations_path = os.path.join(output_dir, 'annotations.txt')
    create_annotations(output_dir, annotations_path)
    
    print(f"\n✓ Preprocessing complete!")
    print(f"  Output directory: {output_dir}")
    print(f"  Annotations: {annotations_path}")

if __name__ == '__main__':
    # Example usage
    RAW_DATA_DIR = '/path/to/raw/RAVDESS/videos'
    OUTPUT_DIR = 'ravdess_preprocessing'
    
    preprocess_ravdess_dataset(RAW_DATA_DIR, OUTPUT_DIR)
```

### Usage:

```bash
# Install dependencies
pip install opencv-python librosa tqdm

# Run preprocessing
python preprocess_ravdess.py
```

---

## 🎯 For Google Colab: Automatic Preprocessing

Add this cell to your Colab notebook BEFORE training:

```python
# ============================================================================
# CELL: Preprocess Raw Data (if needed)
# ============================================================================

import os
import cv2
import numpy as np
import librosa
from tqdm import tqdm

def preprocess_if_needed(raw_data_path, output_path):
    """
    Check if data is already preprocessed, if not, preprocess it
    """
    annotations_file = os.path.join(output_path, 'annotations.txt')
    
    if os.path.exists(annotations_file):
        print("✓ Data already preprocessed")
        return
    
    print("Preprocessing raw data...")
    # Run preprocessing
    preprocess_ravdess_dataset(raw_data_path, output_path)
    print("✓ Preprocessing complete")

# Check and preprocess
RAW_DATA_PATH = '/content/drive/MyDrive/RAVDESS_raw'
OUTPUT_PATH = 'ravdess_preprocessing'

preprocess_if_needed(RAW_DATA_PATH, OUTPUT_PATH)
```

---

## 📊 Data Statistics

After preprocessing, check your data:

```python
# ============================================================================
# CELL: Check Data Statistics
# ============================================================================

import os
import numpy as np

def check_data_statistics(data_dir):
    """Print statistics about preprocessed data"""
    
    # Read annotations
    annotations_file = os.path.join(data_dir, 'annotations.txt')
    
    if not os.path.exists(annotations_file):
        print("✗ Annotations file not found!")
        return
    
    with open(annotations_file, 'r') as f:
        lines = f.readlines()
    
    # Count splits
    splits = {'training': 0, 'validation': 0, 'testing': 0}
    labels = {}
    
    for line in lines:
        parts = line.strip().split(';')
        if len(parts) == 4:
            video_path, audio_path, label, split = parts
            splits[split] = splits.get(split, 0) + 1
            labels[label] = labels.get(label, 0) + 1
    
    print("="*50)
    print("DATA STATISTICS")
    print("="*50)
    print(f"Total samples: {len(lines)}")
    print(f"\nSplit distribution:")
    for split, count in splits.items():
        print(f"  {split}: {count} ({count/len(lines)*100:.1f}%)")
    
    print(f"\nLabel distribution:")
    for label, count in sorted(labels.items()):
        print(f"  Label {label}: {count} ({count/len(lines)*100:.1f}%)")
    
    # Check file existence
    video_dir = os.path.join(data_dir, 'video')
    audio_dir = os.path.join(data_dir, 'audio')
    
    if os.path.exists(video_dir):
        n_videos = len([f for f in os.listdir(video_dir) if f.endswith('.npy')])
        print(f"\nVideo files: {n_videos}")
    
    if os.path.exists(audio_dir):
        n_audios = len([f for f in os.listdir(audio_dir) if f.endswith('.wav')])
        print(f"Audio files: {n_audios}")
    
    # Check sample shapes
    if os.path.exists(video_dir):
        sample_video = os.path.join(video_dir, os.listdir(video_dir)[0])
        video_data = np.load(sample_video)
        print(f"\nSample video shape: {video_data.shape}")
        print(f"  Expected: (15, 224, 224, 3)")
    
    print("="*50)

# Check your data
check_data_statistics('ravdess_preprocessing')
```

---

## ✅ Summary

### What's Already Included:

- ✅ **Video loading** from .npy files
- ✅ **Audio loading** from .wav files
- ✅ **MFCC extraction** (10 coefficients)
- ✅ **Data augmentation** (flip, rotate)
- ✅ **Normalization**
- ✅ **Train/val/test splitting**

### What You Need to Provide:

- 📁 **Preprocessed data** in the correct format
- 📄 **Annotations file** (annotations.txt)

### If You Have Raw Videos:

- 🔧 Use the `preprocess_ravdess.py` script above
- ⏱️ Preprocessing takes ~10-30 minutes depending on dataset size

---

## 🚀 Quick Start

### Option 1: Data Already Preprocessed

```python
# Just set the path in CONFIG
CONFIG = {
    'annotation_path': 'ravdess_preprocessing/annotations.txt',
    # ... rest of config
}
```

### Option 2: Need to Preprocess

```python
# Run preprocessing first
python preprocess_ravdess.py

# Then train
python main.py --annotation_path ravdess_preprocessing/annotations.txt
```

### Option 3: In Google Colab

```python
# Add preprocessing cell before training
preprocess_if_needed(RAW_DATA_PATH, OUTPUT_PATH)

# Then continue with training cells
```

---

## 📚 Additional Notes

### MFCC Features:

The code extracts 10 MFCC coefficients by default. This is standard for speech/emotion recognition. If you want to change this:

```python
# In datasets/ravdess.py
def get_mfccs(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)  # Change to 20
    return mfcc
```

### Video Frame Count:

Default is 15 frames per video. To change:

```python
# In opts.py
parser.add_argument('--sample_duration', default=30, type=int)  # Change to 30
```

### Image Size:

Default is 224x224. To change:

```python
# In opts.py
parser.add_argument('--sample_size', default=112, type=int)  # Change to 112
```

---

## ✅ You're Ready!

The preprocessing pipeline is already built into the code. Just prepare your data in the correct format and start training!
