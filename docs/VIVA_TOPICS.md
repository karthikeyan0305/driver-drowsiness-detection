# Viva Topics & Likely Questions (Simple Answers)

Padikura murai: ovvoru answer-ayum unga sondha vaarthai-la solla practice pannunga.
Technical word sonna, adutha line-la simple meaning-um sollunga. Adhu dhaan nalla impression.

## Topics to cover (checklist)

- [ ] Problem statement: driver drowsiness, accident prevention
- [ ] Dataset: 2,900 images, 4 classes, balanced
- [ ] Preprocessing: resize 224x224, normalize 0-1, augmentation types
- [ ] Train/val/test split 70/15/15 and why
- [ ] CNN basics: convolution, pooling, fully connected, softmax
- [ ] Custom CNN architecture (layers in our model)
- [ ] Transfer learning & MobileNetV2, freezing layers
- [ ] Loss function (Sparse Categorical Crossentropy), optimizer (Adam)
- [ ] Epoch, batch size, learning rate, early stopping, dropout
- [ ] Overfitting & generalization
- [ ] Accuracy, precision, recall, F1, confusion matrix
- [ ] Decision fusion: 3-level fatigue rules
- [ ] Fatigue progression curve: simulated session, 10-frame intervals
- [ ] Deployment: Streamlit app flow
- [ ] Limitations & future scope (video, real-time, sunglasses/night)

## Q&A

**Q1. What is your project?**
Driver Drowsiness Detection. A deep-learning model looks at eye/mouth images and
classifies them as Closed, Open, no_yawn or yawn. That class is converted into a
3-level fatigue score — Alert, Mild Fatigue, Severe Fatigue — so the driver can
be warned before falling asleep.

**Q2. Why 4 classes? Why not just drowsy / not drowsy?**
Eyes and mouth give two different signals. Yawning is an early warning, closed
eyes are danger. Four classes let us separate mild fatigue from severe fatigue
instead of one yes/no answer.

**Q3. Describe your dataset.**
2,900 JPG images from the shared project dataset: Closed 726, Open 726,
no_yawn 725, yawn 723. It is almost perfectly balanced, so the model does not
get biased toward one class. Image sizes vary, so we resize everything.

**Q4. What preprocessing did you do?**
Resize to 224x224 (MobileNetV2's expected input), normalize pixels from 0-255
to 0-1 by dividing by 255, and augmentation on the training set only:
horizontal flip, small rotation, zoom, brightness change. Augmentation makes
the model robust to head tilt, distance and lighting changes.

**Q5. Why normalize?**
Small input values (0-1) make training faster and more stable; gradients do not
explode or vanish as easily.

**Q6. How did you split the data?**
Stratified 70% train, 15% validation, 15% test. Stratified means every split
keeps the same class proportions. Test data is never seen during training, so
test accuracy is an honest measure.

**Q7. What is a CNN?**
Convolutional Neural Network — a network designed for images. Convolution
layers detect patterns (edges, then eye/mouth shapes), pooling reduces size
while keeping important features, and the final dense layer with softmax
outputs a probability for each of the 4 classes.

**Q8. Explain your Custom CNN.**
Input 224x224x3 → Conv 32 → BatchNorm → MaxPool → Conv 64 → BatchNorm →
MaxPool → Conv 128 → BatchNorm → MaxPool → Conv 128 → BatchNorm → Global
Average Pooling → Dense 128 → Dropout 0.5 → Dense 4 with softmax.
It is trained from scratch on our data only.

**Q9. What is transfer learning? Why MobileNetV2?**
Transfer learning reuses a model pre-trained on a large dataset (ImageNet,
~1.4 million images). MobileNetV2 already knows edges, textures and shapes, so
we freeze its base and train only a small head (GAP → Dense 128 → Dropout →
4-class softmax). MobileNetV2 is lightweight and fast, suitable for real-time
and edge devices like a car camera system.

**Q10. What does freezing mean?**
Frozen layers' weights do not change during training. Only the new head learns.
This is faster and prevents destroying the useful pre-trained features with
our small dataset.

**Q11. Which loss and optimizer? Why?**
Sparse Categorical Crossentropy — standard for multi-class classification with
integer labels; it penalizes confident wrong predictions heavily. Adam
optimizer — adaptive learning rate, converges fast and reliably for image models.

**Q12. Epoch, batch size, learning rate?**
Epoch = one full pass over training data. Batch size 32 = images processed
before each weight update. Learning rate 0.001 = step size of each update.
Too high: training unstable. Too low: very slow.

**Q13. What is overfitting? How did you control it?**
Model memorizes training images but fails on new ones. Controls used:
augmentation, dropout, early stopping on validation loss, and a separate test
set to detect it. Train vs validation curves show whether it happens.

**Q14. Accuracy vs precision/recall?**
Accuracy = overall correct %. Precision = of the images predicted as a class,
how many truly were that class. Recall = of the truly-that-class images, how
many we caught. For safety, recall of Closed/yawn matters most — missing a
drowsy driver is worse than a false alarm.

**Q15. Explain the confusion matrix.**
Rows = true class, columns = predicted class. Diagonal = correct predictions.
Off-diagonal cells show exactly which classes get confused, e.g. yawn vs no_yawn.

**Q16. Which model performed better and why?**
MobileNetV2: 91.26% test accuracy, 91.21% macro F1, trained in 394 seconds
(8 epochs). Custom CNN: 62.99% test accuracy, 62.48% macro F1, 596 seconds
(early-stopped at epoch 5 of 10). MobileNetV2 wins by 28.3 points and is
faster, because ImageNet pre-training already provides strong visual
features, while the Custom CNN must learn everything from 2,024 training
images. Generalization gap (best val - test): CNN +1.15 points,
MobileNetV2 -1.38 points (test slightly higher than validation, so no
meaningful overfitting). Eye classes are near-perfect for MobileNetV2
(Closed recall 100%, Open recall 99.1%); the main confusion is yawn vs
no_yawn (26 yawns missed as no_yawn).

**Q17. What is decision fusion here?**
Combining model output into a final decision rule: Open/no_yawn → Level 0
Alert, yawn → Level 1 Mild Fatigue, Closed → Level 2 Severe Fatigue. If eye
and mouth crops are both available, closed eyes dominate, else yawn gives mild.

**Q18. What is the fatigue progression curve?**
A simulated driving session built from real test images ordered alert →
yawning → eyes-closed, scored by the best model, grouped into 10-frame
intervals. The mean fatigue per interval rises 0 → 1 → 2, showing the
Alert → Mild → Severe transition over time instead of a single snapshot.

**Q19. How is it deployed?**
A Streamlit web app (`app.py`): upload an image, choose a model, get the
predicted class, confidence, fatigue level and advice. The same trained
`.keras` model files are loaded by the app.

**Q20. Limitations?**
Single-image (not video) decisions — a normal blink can look like Closed.
Closed/Open are eye crops and yawn/no_yawn are full-face in-car images;
night, sunglasses and masks are not systematically covered. Training here was CPU-limited epochs; more epochs/GPU and
fine-tuning MobileNetV2's last layers can improve accuracy.

**Q21. Future scope?**
Real-time webcam/video with face + eye landmark detection, time-based rules
(eyes closed > ~1.5 seconds = alarm), buzzer/alert integration, fine-tuning,
quantization (TFLite) for edge deployment in vehicles.

**Q22. Why 224x224?**
It is MobileNetV2's standard input size and a good balance: enough detail to
see eye/mouth state, small enough to train and run fast. Both models use the
same size for a fair comparison.

**Q23. Softmax vs sigmoid?**
Softmax for mutually exclusive multi-class (exactly one of 4 classes);
sigmoid for binary or multi-label problems.

**Q24. What if classes were imbalanced?**
Use class weights, oversampling/augmentation of minority classes, and report
precision/recall/F1 instead of accuracy alone. Our dataset is balanced, and we
additionally down-sample the training split to the smallest class count.

## One-minute project pitch (practice this)

"My project detects driver drowsiness from eye and mouth images using deep
learning. I used a balanced dataset of 2,900 images in four classes — Closed,
Open, no_yawn and yawn — with 224x224 resizing, normalization and augmentation,
split 70-15-15. I trained and compared a Custom CNN built from scratch and a
MobileNetV2 transfer-learning model, evaluated them with accuracy, precision,
recall and confusion matrices, and converted predictions into a 3-level
fatigue score. I also plotted a fatigue progression curve over a simulated
session and deployed the model as a Streamlit app where you upload an image
and get the fatigue level."
