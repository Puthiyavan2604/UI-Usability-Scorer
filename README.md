
# UI Understandability Scorer 🧠

A quick tool I built to predict how easy a UI design is for humans to understand. It uses a fine-tuned ResNet-18 trained on real human ratings from the UICrit + Rico dataset.

---

## What It Does

Upload a screenshot of your UI, and the model spits out a score from 0 to 100 along with some practical suggestions for improvement. Nothing fancy, just something I threw together to play around with UI evaluation.

---

## Project Files

├── app.py                  # Streamlit app (the web interface)
├── train_model.py          # Training script
├── prepare_data.py         # Data loading and preprocessing
├── summa.py                # Some plots I made for the report
├── uicrit_public.csv       # Dataset with human ratings
├── ui_usability_model.pth  # Saved model weights
├── loss_plot.png           # Training progress chart
├── unique_uis/
│   └── combined/           # Put extracted images here
└── README.md


---

## Getting It Running

### Requirements

- Python 3.8 or newer
- PyTorch
- Streamlit
- pandas, PIL, torchvision, tqdm, matplotlib

### Setup Steps

**1. Clone the repo**

```bash
git clone https://github.com/yourusername/ui-understandability-scorer.git
cd ui-understandability-scorer
```

**2. Install dependencies**

```bash
pip install torch torchvision pandas pillow streamlit matplotlib tqdm
```

**3. Download the UI screenshots**

The image files (~6 GB) aren't included in this repo because GitHub won't let me upload that much. Grab them from the official Rico dataset site:

🔗 **[interactionmining.org/rico](https://www.interactionmining.org/rico)**

Look for **"1. UI Screenshots and View Hierarchies"** and download that file. It's a `.tar.gz` — once you extract it, you'll find a `combined/` folder inside with all the JPG screenshots.

**4. Put the images in the right place**

```bash
mkdir -p unique_uis/combined
# Move the extracted combined/ folder contents into unique_uis/combined/
```

After this, `unique_uis/combined/` should be full of `.jpg` files named by their rico_id.

> **Note:** If you want to store them somewhere else, just change the `rico_screenshot_dir` variable in `prepare_data.py` and `train_model.py`.

**5. Run the app**

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501` and you're good to go.

---

## Using the Tool

Just drop in a screenshot, and it'll give you a score along with some feedback.

### Score Breakdown

| Score Range | Rating | What It Means |
|-------------|--------|---------------|
| **85 - 100** | 🌟 Excellent | Very intuitive and easy to understand |
| **70 - 84** | ✅ Good | Solid usability, minor tweaks could help |
| **50 - 69** | ⚠️ Average | Needs some work on clarity and layout |
| **Below 50** | 🔴 Poor | Time for a redesign, too cluttered |

### Suggestions by Score Tier

**85+ — Excellent Design**
- Maintain current visual hierarchy
- Maybe focus on micro-interactions now

**70-84 — Good Foundation**
- Increase font size of secondary text
- Improve button contrast and size
- Add more breathing room (white space)

**50-69 — Average Usability**
- Simplify the layout, reduce visual clutter
- Improve text hierarchy (make headings bigger)
- Increase contrast between text and background
- Use consistent spacing and alignment
- Make buttons and icons larger and clearer

**Below 50 — Major Redesign Needed**
- Reduce number of elements on screen
- Fix text readability (size + contrast)
- Use proper alignment and a grid system
- Make the primary action very prominent
- Remove unnecessary decorative elements
- Simplify navigation

---

## Training It Yourself

If you want to retrain the model from scratch:

```bash
python train_model.py
```

This will:
- Load and preprocess the UICrit dataset
- Train a ResNet-18 on 80% of the data
- Validate on 10% (10% held out for testing)
- Save the model as `ui_usability_model.pth`
- Generate `loss_plot.png` showing training progress

### Model Details

| Component | Setting |
|-----------|---------|
| **Architecture** | ResNet-18 (pretrained on ImageNet) |
| **Fine-tuning** | Only the final FC layer |
| **Input size** | 224 × 224 RGB |
| **Output** | Normalized score (0 to 1) |
| **Loss function** | MSE |
| **Optimizer** | Adam, lr = 0.001 |
| **Epochs** | 10 |
| **Batch size** | 32 |
| **Train/Val/Test split** | 80 / 10 / 10 |

Training converges pretty fast since only the last layer is being updated. Loss drops to around 0.02 - 0.03 after a few epochs.

---

## The Dataset

I used the **UICrit** public dataset which has real usability ratings from multiple people. Each UI screenshot got rated, and I took the mean score per design. The images come from the **Rico** mobile UI dataset.

- The CSV with ratings (`uicrit_public.csv`) is included in the repo
- The screenshots need to be downloaded separately (see setup steps above)

---

## Some Results

The model does alright. Averaging around 92% on the paths I tested. Not perfect, but decent for a weekend project.

![Loss plot](loss_plot.png)

| Path | Accuracy |
|------|----------|
| direct-C3 | 94.1% |
| C1-C2 | 90.8% |
| **Overall** | **92.3%** |

---

## Possible Improvements

- Unfreeze more layers and train for longer
- Try a different backbone like EfficientNet
- Add more training data or use image augmentations
- Make the feedback suggestions more specific and detailed

---

## Credits

- **Rico dataset** — [interactionmining.org/rico](https://www.interactionmining.org/rico)
- **UICrit** for the human annotations
- Built with **PyTorch** and **Streamlit**

---

If you use this or have ideas for improvements, feel free to open an issue or PR. This was mostly a learning project, so any feedback is welcome.
```
