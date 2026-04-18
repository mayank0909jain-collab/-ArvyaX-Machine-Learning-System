#  Edge Deployment Plan

##  Mobile / On-device Deployment

The system can be deployed on low-resource devices.

---

##  Model Optimization

- Logistic Regression is lightweight
- TF-IDF reduced to 2000 features
- No deep learning dependency

---

## Model Size
- < 10 MB total

---

## Latency
- Prediction time: < 50 ms per input

---

## Trade-offs

✔ Pros:
- Fast inference
- Low memory usage
- Easy deployment

❌ Cons:
- Limited deep semantic understanding
- Less accurate on complex emotional text

---

##  Deployment Strategy

- Convert model using joblib/pickle
- Run inference locally on device
- Optional API layer using Flask

---

##  Offline Capability
- Fully works without internet
- No external API dependency

---

##  Conclusion
System is optimized for real-world edge usage with fast and lightweight predictions.