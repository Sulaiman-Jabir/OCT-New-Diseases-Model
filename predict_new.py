import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image
import sys

# Load model
print("Loading model...")
model = tf.keras.models.load_model('oct_new_diseases_final.keras')
print("✅ Model loaded!")

# Class labels
classes = ['AMD', 'CSR', 'MH', 'DR']

disease_names = {
    'AMD' : 'Age-related Macular Degeneration',
    'CSR' : 'Central Serous Retinopathy',
    'MH'  : 'Macular Hole',
    'DR'  : 'Diabetic Retinopathy'
}

def predict(image_path):
    img = Image.open(image_path).resize((224, 224)).convert('RGB')
    img_array = np.array(img, dtype=np.float32)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array, verbose=0)[0]

    print("\n📊 Results:")
    print("=" * 40)
    for cls, conf in zip(classes, predictions):
        bar = "█" * int(conf * 20)
        print(f"{cls:10} | {bar:20} | {conf*100:.2f}%")

    best_idx = np.argmax(predictions)
    best_class = classes[best_idx]
    best_conf = predictions[best_idx]

    print("=" * 40)
    print(f"\n🔍 Diagnosis : {disease_names[best_class]}")
    print(f"📊 Confidence: {best_conf*100:.2f}%")

if len(sys.argv) > 1:
    predict(sys.argv[1])
else:
    image_path = input("\nEnter image path: ")
    predict(image_path)

