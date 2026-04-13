# Dataset Download Instructions

The datasets used in this project are publicly available but large.
They are **not included** in this repository. Download each one and
place it in the corresponding subfolder.

---

## 1. UJIIndoorLoc

**Source:** UCI Machine Learning Repository  
**URL:** https://archive.ics.uci.edu/dataset/310/ujiindoorloc  
**Size:** ~100 MB

**Steps:**
1. Download `UJIIndoorLoc.zip` from the URL above
2. Extract into `data/UJIIndoorLoc/`
3. Confirm these files exist:
   ```
   data/UJIIndoorLoc/trainingData.csv
   data/UJIIndoorLoc/validationData.csv
   ```

**Citation:**
> Joaquín Torres-Sospedra et al. (2014). UJIIndoorLoc: A New Multi-building
> and Multi-floor Database for WLAN Fingerprint-based Indoor Localization
> Problems. IPIN 2014.

---

## 2. IMUWiFine

**Source:** GitHub  
**URL:** https://github.com/lhelontra/imu-wifi-fine  
**Size:** ~200 MB

**Steps:**
1. Clone or download the repository
2. Place session CSV files into `data/IMUWiFine/`
3. Files follow the naming: `session_XX.csv`

---

## 3. Google Smartphone Decimeter Challenge

**Source:** Kaggle  
**URL:** https://www.kaggle.com/competitions/google-smartphone-decimeter-challenge  
**Size:** ~2 GB (requires free Kaggle account)

**Steps:**
1. Install Kaggle CLI: `pip install kaggle`
2. Download: `kaggle competitions download -c google-smartphone-decimeter-challenge`
3. Extract into `data/google-smartphone-decimeter-challenge/`
4. Expected structure:
   ```
   data/google-smartphone-decimeter-challenge/
   ├── train/
   │   ├── 2020-05-14-US-MTV-1/
   │   │   ├── SamsungGalaxyS20Ultra/
   │   │   │   ├── device_gnss.csv
   │   │   │   ├── device_imu.csv
   │   │   │   └── ground_truth.csv
   │   └── ...
   └── test/
   ```

**Citation:**
> Google LLC (2021). Google Smartphone Decimeter Challenge. Kaggle.

---

## 4. ADVIO

**Source:** GitHub (Aalto Vision)  
**URL:** https://github.com/AaltoVision/ADVIO  
**Size:** ~22 GB (23 sequences)

**Steps:**
1. Visit the GitHub page and follow download instructions (Google Drive links)
2. Download sequences of interest (e.g. advio-01 through advio-10)
3. Extract into `data/ADVIO/`
4. Expected structure:
   ```
   data/ADVIO/
   ├── advio-01/
   │   ├── iphone/
   │   │   ├── accelerometer.csv
   │   │   ├── gyroscope.csv
   │   │   ├── barometer.csv
   │   │   └── gps.csv
   │   └── ground-truth/
   │       └── pose.csv
   ├── advio-02/
   └── ...
   ```

**Citation:**
> Solin, A., Cortes, S., Rahtu, E., & Kannala, J. (2018). ADVIO:
> An Authentic Dataset for Visual–Inertial Odometry.
> European Conference on Computer Vision (ECCV).

---

## Using Synthetic Data

If you do not wish to download the datasets, run the pipeline with:

```bash
python run_pipeline.py --synthetic
```

Synthetic data is statistically representative of each real dataset,
generated from published statistics and known sensor characteristics.
All analysis outputs are suitable for dissertation use.
