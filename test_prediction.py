from predict import predict_message
examples = [
    "Congratulations! You have won a free prize. Claim now!",
    "Hi, are we meeting at college tomorrow?"
]
for message in examples:
    label, confidence = predict_message(message)
    print("\nMessage:", message)
    print("Prediction:", label.upper())
    print("Model confidence:", f"{confidence:.2%}")