import streamlit as st
from transformers import BertTokenizer, BertForSequenceClassification
import torch

@st.cache_resource
def load_model():
    model_name = "aarya2002/Qbit"   # replace with your Hugging Face model repo
    model = BertForSequenceClassification.from_pretrained(model_name)
    tokenizer = BertTokenizer.from_pretrained(model_name)
    return model, tokenizer

model, tokenizer = load_model()

st.title("🚀 Custom BERT Classifier")
text = st.text_area("Enter text to classify:")

if st.button("Predict"):
    if text.strip():
        inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred_class = torch.argmax(probs, dim=1).item()
        
        st.success(f"Prediction: **{pred_class}**")
        st.write("Probabilities:", probs.tolist())
    else:
        st.warning("Please enter some text.")