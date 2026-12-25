import json
from pathlib import Path

cells = []
def md(text): cells.append({"cell_type":"markdown","metadata":{},"source":text.strip().splitlines(True)})
def code(text): cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":text.strip().splitlines(True)})

md("""
# Driver Drowsiness Detection using Eye Closure and Yawning Analysis with Deep Learning

**Simple-a sollanum-na:** photo-va paathu driver tired-a irukkaana-nu computer sollum.
Kannu moodina danger, kottavi vandha warning.

Classes: `Closed`, `Open`, `no_yawn`, `yawn` ->
Fatigue levels: **0 Alert, 1 Mild Fatigue, 2 Severe Fatigue**

Indha notebook Google Colab-la end-to-end run aagum: dataset download -> EDA ->
preprocessing -> Custom CNN vs MobileNetV2 -> evaluation -> fatigue curve -> save models.
""")

md("## 1. Setup\nColab-la GPU enable pannunga: Runtime > Change runtime type > T4 GPU. CPU-layum run aagum, aana slow.")
code("""
!pip -q install gdown scikit-learn
import os, random, time, zipfile
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
print('TensorFlow:', tf.__version__)
print('GPU:', tf.config.list_physical_devices('GPU'))
SEED = 42
random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
CLASS_NAMES = ['Closed', 'Open', 'no_yawn', 'yawn']
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
""")

md("""
## 2. Dataset download
Project doc-la kudutha adhe Google Drive dataset use pandrom (2,900 images, 4 classes).
Neenga already dataset upload panni irundha, `data/raw/.../train` folder irundha download skip aagum.
""")
code("""
from pathlib import Path
DRIVE_FILE_ID = '1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__'
raw = Path('data/raw'); raw.mkdir(parents=True, exist_ok=True)

def find_root():
    for cand in [raw, raw/'train', raw/'extracted'/'train'] + [p for p in raw.rglob('*') if p.is_dir()]:
        if all((cand/c).is_dir() for c in CLASS_NAMES):
            return cand
    return None

root = find_root()
if root is None:
    import gdown
    gdown.download(id=DRIVE_FILE_ID, output=str(raw/'archive.zip'), quiet=False)
    with zipfile.ZipFile(raw/'archive.zip') as z:
        z.extractall(raw/'extracted')
    root = find_root()
print('Dataset root:', root)
assert root is not None, 'Dataset not found - check the Drive link / upload manually into data/raw'
""")

md("## 3. EDA — dataset-a first purinjikalam\nEvlo photos, ovvoru class-layum evlo, sample photos eppadi irukku.")
code("""
files, labels = [], []
for idx, cls in enumerate(CLASS_NAMES):
    for p in sorted((root/cls).iterdir()):
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            files.append(str(p)); labels.append(idx)
counts = {c: labels.count(i) for i, c in enumerate(CLASS_NAMES)}
print('Total:', len(files)); print(counts)

plt.figure(figsize=(7,4))
plt.bar(counts.keys(), counts.values(), color=['#c0392b','#27ae60','#2980b9','#f39c12'])
plt.title('Class distribution'); plt.ylabel('Images'); plt.show()

from PIL import Image
fig, axes = plt.subplots(4, 4, figsize=(9,9))
for row, cls in enumerate(CLASS_NAMES):
    idxs = [i for i,y in enumerate(labels) if y==row]
    for col, i in enumerate(random.sample(idxs, 4)):
        axes[row][col].imshow(Image.open(files[i]).convert('RGB'))
        axes[row][col].set_title(cls); axes[row][col].axis('off')
plt.tight_layout(); plt.show()
""")

md("""
## 4. Preprocessing + split
- Resize **224x224**, normalize **0-1** (pixel / 255)
- Augmentation (train mattum): horizontal flip, rotation, zoom, brightness
- Split: **70% train / 15% validation / 15% test**, stratified (ella split-layum class ratio same)
- Train set-a smallest class count-ku down-sample panni balance pandrom
""")
code("""
from sklearn.model_selection import train_test_split
f_train, f_tmp, y_train, y_tmp = train_test_split(files, labels, test_size=0.30, stratify=labels, random_state=SEED)
f_val, f_test, y_val, y_test = train_test_split(f_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

min_count = min(y_train.count(i) for i in range(4))
keep = []
for idx in range(4):
    idxs = [i for i,y in enumerate(y_train) if y==idx]
    random.shuffle(idxs); keep += idxs[:min_count]
f_train = [f_train[i] for i in sorted(keep)]; y_train = [y_train[i] for i in sorted(keep)]
for name, y in [('train',y_train),('val',y_val),('test',y_test)]:
    print(name, {c: y.count(i) for i,c in enumerate(CLASS_NAMES)})

def make_ds(fs, ys, training=False):
    ds = tf.data.Dataset.from_tensor_slices((fs, ys))
    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.cast(tf.image.resize(img, IMG_SIZE), tf.float32) / 255.0
        img.set_shape((*IMG_SIZE, 3))
        return img, label
    if training:
        ds = ds.shuffle(len(fs), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)
    if training:
        augment = tf.keras.Sequential([
            tf.keras.layers.RandomFlip('horizontal', seed=SEED),
            tf.keras.layers.RandomRotation(0.04, seed=SEED),
            tf.keras.layers.RandomZoom(0.10, seed=SEED),
            tf.keras.layers.RandomBrightness(0.20, value_range=(0.0,1.0), seed=SEED),
        ])
        ds = ds.map(lambda x,y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

train_ds = make_ds(f_train, y_train, training=True)
val_ds = make_ds(f_val, y_val)
""")

md("""
## 5. Model 1 — Custom CNN (scratch-la irundhu)
Onnume theriyaadha student maadhiri: namma photos vachu mudhal-la irundhu kathukkum.
""")
code("""
from tensorflow.keras import layers, models

def build_custom_cnn(lr=1e-3):
    inputs = layers.Input(shape=(*IMG_SIZE,3))
    x = layers.Conv2D(32,3,padding='same',activation='relu')(inputs)
    x = layers.BatchNormalization(momentum=0.85)(x); x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64,3,padding='same',activation='relu')(x)
    x = layers.BatchNormalization(momentum=0.85)(x); x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128,3,padding='same',activation='relu')(x)
    x = layers.BatchNormalization(momentum=0.85)(x); x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128,3,padding='same',activation='relu')(x)
    x = layers.BatchNormalization(momentum=0.85)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128,activation='relu')(x); x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(4,activation='softmax')(x)
    m = models.Model(inputs, outputs, name='custom_cnn')
    m.compile(optimizer=tf.keras.optimizers.Adam(lr),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=['accuracy'])
    return m

def train_model(model, epochs):
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
                 tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5)]
    start = time.time()
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    return hist, time.time()-start

cnn = build_custom_cnn(); cnn.summary()
cnn_hist, cnn_seconds = train_model(cnn, epochs=15)  # CPU-na 8-10 podhum
print(f'Custom CNN training time: {cnn_seconds:.0f}s')
""")

md("""
## 6. Model 2 — MobileNetV2 (Transfer Learning)
Already ImageNet-la crores photos paathu padicha student. Base-a **freeze** panni,
kadaisi decision head mattum namma data-la train pandrom.
""")
code("""
def build_mobilenetv2(lr=1e-3):
    base = tf.keras.applications.MobileNetV2(input_shape=(*IMG_SIZE,3), include_top=False, weights='imagenet')
    base.trainable = False  # freeze pre-trained base
    inputs = layers.Input(shape=(*IMG_SIZE,3))
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)  # 0-1 -> -1..1 (MobileNet range)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128,activation='relu')(x); x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(4,activation='softmax')(x)
    m = models.Model(inputs, outputs, name='mobilenetv2')
    m.compile(optimizer=tf.keras.optimizers.Adam(lr),
              loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=['accuracy'])
    return m

mobilenet = build_mobilenetv2(); mobilenet.summary()
mob_hist, mob_seconds = train_model(mobilenet, epochs=10)  # CPU-na 6-8 podhum
print(f'MobileNetV2 training time: {mob_seconds:.0f}s')
""")

md("## 7. Evaluation — rendu model-um test set-la compare pandrom\nAccuracy, precision, recall, F1, confusion matrix, training curves.")
code("""
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def predict_files(model, fs):
    probs = []
    for s in range(0, len(fs), BATCH_SIZE):
        batch = [np.asarray(Image.open(p).convert('RGB').resize(IMG_SIZE), dtype=np.float32)/255.0
                 for p in fs[s:s+BATCH_SIZE]]
        probs.append(model.predict(np.stack(batch), verbose=0))
    return np.concatenate(probs)

def plot_curves(hist, title):
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(hist.history['accuracy'],label='train'); axes[0].plot(hist.history['val_accuracy'],label='val')
    axes[0].set_title(title+' accuracy'); axes[0].legend(); axes[0].grid(alpha=.3)
    axes[1].plot(hist.history['loss'],label='train'); axes[1].plot(hist.history['val_loss'],label='val')
    axes[1].set_title(title+' loss'); axes[1].legend(); axes[1].grid(alpha=.3)
    plt.tight_layout(); plt.show()

def plot_cm(cm, title):
    plt.figure(figsize=(6.5,5.5)); plt.imshow(cm, cmap='Blues'); plt.colorbar()
    plt.xticks(range(4), CLASS_NAMES, rotation=30, ha='left'); plt.yticks(range(4), CLASS_NAMES)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.title(title+' confusion matrix')
    for i in range(4):
        for j in range(4):
            plt.text(j,i,str(cm[i,j]),ha='center',va='center',
                     color='white' if cm[i,j]>cm.max()/2 else 'black')
    plt.tight_layout(); plt.show()

results = {}
for name, model, hist, secs in [('custom_cnn',cnn,cnn_hist,cnn_seconds),
                                ('mobilenetv2',mobilenet,mob_hist,mob_seconds)]:
    probs = predict_files(model, f_test); pred = probs.argmax(axis=1)
    acc = accuracy_score(y_test, pred)
    results[name] = dict(model=model, probs=probs, pred=pred, accuracy=acc, seconds=secs,
                         best_val=max(hist.history['val_accuracy']))
    print(f'\\n===== {name} =====')
    print(f'Test accuracy: {acc:.4f} | Best val: {results[name]["best_val"]:.4f} | '
          f'Gap: {results[name]["best_val"]-acc:+.4f} | Train time: {secs:.0f}s')
    print(classification_report(y_test, pred, target_names=CLASS_NAMES))
    plot_curves(hist, name)
    plot_cm(confusion_matrix(y_test, pred), name)

best_name = max(results, key=lambda n: results[n]['accuracy'])
print('Best model:', best_name)
""")

md("## 8. Sample predictions\nGreen = correct, Red = wrong.")
code("""
best = results[best_name]
idxs = random.sample(range(len(f_test)), 12)
fig, axes = plt.subplots(3,4,figsize=(11,9))
for ax, i in zip(axes.flatten(), idxs):
    ax.imshow(Image.open(f_test[i]).convert('RGB').resize(IMG_SIZE))
    ok = best['pred'][i] == y_test[i]
    ax.set_title(f"True: {CLASS_NAMES[y_test[i]]}\\nPred: {CLASS_NAMES[best['pred'][i]]} "
                 f"({best['probs'][i][best['pred'][i]]:.0%})", fontsize=9,
                 color='green' if ok else 'red')
    ax.axis('off')
plt.tight_layout(); plt.show()
""")

md("""
## 9. Decision fusion — 3-level fatigue
Open/no_yawn -> **0 Alert** | yawn -> **1 Mild Fatigue** | Closed -> **2 Severe Fatigue**
""")
code("""
CLASS_TO_FATIGUE = {'Open':0, 'no_yawn':0, 'yawn':1, 'Closed':2}
FATIGUE_LABELS = {0:'Alert', 1:'Mild Fatigue', 2:'Severe Fatigue'}

def fatigue_from_probs(probs):
    idx = int(np.argmax(probs)); cls = CLASS_NAMES[idx]
    level = CLASS_TO_FATIGUE[cls]
    return cls, float(probs[idx]), level, FATIGUE_LABELS[level]

for i in random.sample(range(len(f_test)), 5):
    print(fatigue_from_probs(best['probs'][i]))
""")

md("""
## 10. Fatigue progression curve
Simulated session: real test photos-a alert -> yawn -> closed order-la arrange panni,
best model-oda real predictions vachu, 10-frame intervals-la average fatigue plot pandrom.
Graph-la **Alert -> Mild -> Severe** transition paakalaam.
""")
code("""
import collections
by_true = {c:[i for i,y in enumerate(y_test) if CLASS_NAMES[y]==c] for c in CLASS_NAMES}
def pick(cls, n):
    pool = by_true[cls][:]; random.shuffle(pool)
    return [pool[i % len(pool)] for i in range(n)]

seq = pick('Open',30)+pick('no_yawn',30) + pick('yawn',45)+pick('Open',15) + pick('Closed',50)+pick('yawn',10)
segments = [seq[:60], seq[60:120], seq[120:]]
seq = [i for seg in segments for i in random.sample(seg, len(seg))]
levels = [CLASS_TO_FATIGUE[CLASS_NAMES[best['pred'][i]]] for i in seq]

means, dominants = [], []
for s in range(0, len(levels), 10):
    chunk = levels[s:s+10]
    means.append(sum(chunk)/len(chunk))
    dominants.append(collections.Counter(chunk).most_common(1)[0][0])
print('Interval dominant levels:', dominants)
for k in range(1, len(dominants)):
    if dominants[k] != dominants[k-1]:
        print(f'Transition at frame {k*10}: {FATIGUE_LABELS[dominants[k-1]]} -> {FATIGUE_LABELS[dominants[k]]}')

plt.figure(figsize=(11,4.5))
plt.plot(range(len(levels)), levels, color='#bdc3c7', label='Per-frame level')
plt.plot([i*10+5 for i in range(len(means))], means, color='#c0392b', marker='o',
         linewidth=2.5, label='Mean per 10-frame interval')
plt.axhspan(-0.2,0.5,color='#27ae60',alpha=.10); plt.axhspan(0.5,1.5,color='#f39c12',alpha=.12)
plt.axhspan(1.5,2.2,color='#c0392b',alpha=.10)
plt.yticks([0,1,2],['0 Alert','1 Mild Fatigue','2 Severe Fatigue'])
plt.xlabel('Frame (simulated session)'); plt.ylabel('Fatigue level')
plt.title('Fatigue progression curve'); plt.legend(); plt.grid(alpha=.3); plt.show()
""")

md("## 11. Save models + single image prediction")
code("""
Path('models').mkdir(exist_ok=True)
cnn.save('models/custom_cnn.keras')
mobilenet.save('models/mobilenetv2.keras')
print('Saved models/custom_cnn.keras and models/mobilenetv2.keras')

# Oru pudhu photo test panna: unga image path-a inga kudunga
# img = Image.open('your_image.jpg').convert('RGB').resize(IMG_SIZE)
# x = np.asarray(img, dtype=np.float32)[None] / 255.0
# print(fatigue_from_probs(best['model'].predict(x, verbose=0)[0]))
""")

md("""
## 12. Conclusion
- Rendu model-um same data, same split-la compare pannen: accuracy, training time, generalization gap.
- Best model-oda predictions-a 3-level fatigue decision-a maathinen.
- Fatigue curve Alert -> Mild -> Severe progression-a kaattudhu.
- Limitations: single image (video illa), blink vs closed confusion varalam,
  night/sunglasses test pannala. Future: real-time video + time-based alarm + TFLite edge deployment.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"},
                   "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path.home() / "workspace/driver-drowsiness-detection/notebooks/Driver_Drowsiness_Detection.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(out, len(cells), "cells")
