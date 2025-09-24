
import argparse, numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image

def load_data(root, img_size=64):
    X, y = [], []
    for label, sub in enumerate(["neg","pos"]):
        folder = Path(root)/sub
        for p in folder.glob("*.png"):
            im = Image.open(p).resize((img_size,img_size))
            X.append(np.array(im)/255.0)
            y.append(1 if sub=="pos" else 0)
    X = np.array(X)[...,None]
    y = np.array(y)
    n = len(y); idx = np.arange(n); np.random.RandomState(42).shuffle(idx)
    tr = idx[:int(0.8*n)]; te = idx[int(0.8*n):]
    return X[tr], y[tr], X[te], y[te]

def build_model(img_size=64):
    m = keras.Sequential([
        layers.Input(shape=(img_size,img_size,1)),
        layers.Conv2D(16,3,activation="relu"),
        layers.MaxPool2D(),
        layers.Conv2D(32,3,activation="relu"),
        layers.MaxPool2D(),
        layers.Conv2D(64,3,activation="relu"),
        layers.GlobalAveragePooling2D(),
        layers.Dense(32,activation="relu"),
        layers.Dense(1,activation="sigmoid")
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC","Precision","Recall"])
    return m

def train(data, artifacts):
    Path(artifacts).mkdir(parents=True, exist_ok=True)
    Xtr,ytr,Xte,yte = load_data(data)
    model = build_model()
    model.fit(Xtr,ytr,epochs=6,batch_size=64,verbose=0,validation_split=0.1)
    prob = model.predict(Xte, verbose=0).ravel()
    np.save(Path(artifacts)/"y_true.npy", yte)
    np.save(Path(artifacts)/"y_prob.npy", prob)
    model.save(Path(artifacts)/"model.keras")
    # Saliency via gradient w.r.t input
    with tf.GradientTape() as tape:
        inp = tf.convert_to_tensor(Xte[:16])
        tape.watch(inp)
        preds = model(inp, training=False)
        loss = tf.reduce_mean(preds)
    grads = tape.gradient(loss, inp).numpy()
    np.save(Path(artifacts)/"saliency.npy", np.abs(grads).mean(axis=-1))

def main(data, artifacts):
    train(data, artifacts)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data", type=str, default="data/images")
    p.add_argument("--artifacts", type=str, default="artifacts")
    a=p.parse_args()
    main(a.data, a.artifacts)
