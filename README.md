#UI Understandability Scorer 🧠
A quick tool I built to predict how easy a UI design is for humans to understand. It uses a fine-tuned ResNet-18 trained on real human ratings from the UICrit + Rico dataset.

What It Does
Upload a screenshot of your UI, and the model spits out a score from 0 to 100 along with some practical suggestions for improvement. Nothing fancy, just something I threw together to play around with UI evaluation.

Project Files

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

Getting It Running

Requirements

Python 3.8 or newer
PyTorch
Streamlit
pandas, PIL, torchvision, tqdm, matplotlib

Setup Steps
Clone the repo

bash
git clone https://github.com/yourusername/ui-understandability-scorer.git
cd ui-understandability-scorer
Install what you need

bash
pip install torch torchvision pandas pillow streamlit matplotlib tqdm
Download the UI screenshots

The image files (~6 GB) aren't included in this repo because GitHub won't let me upload that much. Grab them from the official Rico dataset site:

🔗 interactionmining.org/rico

Look for "1. UI Screenshots and View Hierarchies" and download that file. It's a tar.gz — once you extract it, you'll find a combined/ folder inside with all the JPG screenshots.

Put the images in the right place

bash
mkdir -p unique_uis/combined
# Move the extracted combined/ folder contents into unique_uis/combined/
After this, unique_uis/combined/ should be full of .jpg files named by their rico_id.

If you want to store them somewhere else, just change the rico_screenshot_dir variable in prepare_data.py and train_model.py.

Run the app

bash
streamlit run app.py
Using the Tool
Just open your browser to http://localhost:8501, drop in a screenshot, and it'll give you a score along with some feedback.

The suggestions are split into tiers:

85+ — Already solid. Maybe tweak micro-interactions.

70-84 — Decent. Could use better spacing, bigger fonts.

50-69 — Needs work. Simplify the layout, fix contrast.

Below 50 — Time for a rethink. Too cluttered, poor hierarchy.

#Training It Yourself
If you want to retrain from scratch:

bash
python train_model.py
It'll train for 10 epochs, freeze all the ResNet layers except the final FC layer, and save the model as ui_usability_model.pth. You'll also get a loss_plot.png showing how training went.

#Quick Model Info

Architecture: ResNet-18 with pretrained ImageNet weights

Training: Only the final layer gets updated (transfer learning)

Input size: 224×224

Loss: MSE

Optimizer: Adam, lr=0.001

Split: 80% train, 10% val, 10% test

Training converges pretty fast since we're only tuning one layer. Loss drops to around 0.02-0.03 after a few epochs.

#The Dataset

I used the UICrit public dataset which has real usability ratings from multiple people. Each UI screenshot got rated, and I took the mean score per design. The images come from the Rico mobile UI dataset.

The CSV with ratings (uicrit_public.csv) is included in the repo. The screenshots you need to download separately from the link above.

#Some Results

The model does alright. Averaging around 92% on the paths I tested. Not perfect, but decent for a weekend project.

https://loss_plot.png

#Possible Improvements

Unfreeze more layers and train longer

Try a different backbone (EfficientNet maybe?)

Add more data or augment the existing images

Make the feedback suggestions more specific

#Credits

Rico dataset for the UI screenshots — interactionmining.org/rico

UICrit for the human annotations

Built with PyTorch and Streamlit
