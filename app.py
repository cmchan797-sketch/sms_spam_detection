import streamlit as st
from predict import predict_message
st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="n",
    layout="centered"
)
st.title("SMS Spam Detector")
st.write(
    "Enter a text message below. The trained machine-learning "
    "model will classify it as spam or ham."
)
message = st.text_area(
    "Enter your SMS message",
    placeholder="Example: Congratulations! Claim your free prize now..."
)
if st.button("Check message", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        try:
            label, confidence = predict_message(message)
            if label == "spam":
                st.error("Prediction: SPAM")
            else:
                st.success("Prediction: HAM (Normal message)")
            st.write(f"Model confidence: {confidence:.2%}")
            st.caption(
                "This is a machine-learning prediction, not a guarantee. "
                "Do not use it as the only basis for security decisions."
            )
        except FileNotFoundError as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"Prediction failed: {error}")