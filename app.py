import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image

st.set_page_config(page_title="UI Understandability Scorer", page_icon="🧠", layout="centered")

st.title("🧠 UI Understandability Scorer")
st.markdown("### How easy is your design for real humans to understand?")

# ====================== LOAD MODEL ======================
@st.cache_resource
def load_model():
    model = resnet18()
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.load_state_dict(torch.load('ui_usability_model.pth', map_location='cpu'))
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ====================== DETAILED SUGGESTIONS ======================
def get_detailed_suggestions(score):
    if score >= 85:
        return [
            "✅ Your design is already excellent!",
            "• Maintain current visual hierarchy",
            "• Keep good contrast and spacing",
            "• You can focus on micro-interactions now"
        ]
    elif score >= 70:
        return [
            "🔧 Good foundation. Minor improvements needed:",
            "• Increase font size of secondary text",
            "• Improve button contrast and size",
            "• Add more breathing space (white space)",
            "• Make primary actions more prominent"
        ]
    elif score >= 50:
        return [
            "⚠️ Average usability. Major improvements suggested:",
            "• Simplify the layout — reduce visual clutter",
            "• Improve text hierarchy (make headings bigger)",
            "• Increase contrast between text and background",
            "• Use consistent spacing and alignment",
            "• Make interactive elements (buttons, icons) larger and clearer",
            "• Consider adding labels to icons"
        ]
    else:
        return [
            "🔴 Major redesign needed:",
            "• Reduce number of elements on screen",
            "• Improve visual hierarchy dramatically",
            "• Fix text readability (size + contrast)",
            "• Use proper alignment and grid system",
            "• Make primary action (main button) very prominent",
            "• Remove unnecessary decorative elements",
            "• Consider simplifying navigation"
        ]

# ====================== PREDICTION ======================
def predict_score(image):
    img = image.convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    
    with torch.no_grad():
        score_norm = model(img_tensor).item()
        score_100 = int(score_norm * 100)
    
    suggestions = get_detailed_suggestions(score_100)
    
    if score_100 >= 85:
        feedback = "🌟 Excellent! Very intuitive and easy to understand."
        color = "green"
    elif score_100 >= 70:
        feedback = "✅ Good usability."
        color = "blue"
    elif score_100 >= 50:
        feedback = "⚠️ Average usability."
        color = "orange"
    else:
        feedback = "🔴 Poor usability."
        color = "red"
    
    return score_100, feedback, color, suggestions

# ====================== MAIN UI ======================
uploaded_file = st.file_uploader("Upload your UI/UX Screenshot", 
                                type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Your Uploaded Design", width=650)
    
    with st.spinner("Analyzing your design..."):
        score, feedback, color, suggestions = predict_score(image)
    
    st.success(f"**Human Understandability Score: {score}/100**")
    st.markdown(f"<h3 style='color:{color}; text-align:center;'>{feedback}</h3>", unsafe_allow_html=True)
    
    st.progress(score / 100)
    
    st.subheader("💡 How to Improve Your Score")
    for suggestion in suggestions:
        st.write(suggestion)
    
    st.divider()
    st.caption("Trained on real human ratings from UICrit + Rico Dataset")

else:
    st.info("👆 Upload a screenshot of your UI/UX design")

st.markdown("---")
st.markdown("Built with PyTorch + Streamlit")