from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model('models/animal_classifier.h5')
class_names = ['Bear', 'Bird', 'Cat', 'Cow', 'Deer', 'Dog', 
               'Dolphin', 'Elephant', 'Giraffe', 'Horse', 
               'Kangaroo', 'Lion', 'Panda', 'Tiger', 'Zebra']

def preprocess_image(image):
    image = Image.open(io.BytesIO(image))
    image = image.resize((256, 256))
    
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    img_array = np.array(image)
    img_array = img_array.astype('float32') / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    
    try:
        # Process image
        image = preprocess_image(file.read())
        
        # Predict
        predictions = model.predict(image)
        predicted_idx = np.argmax(predictions[0])
        
        return jsonify({
            'animal': class_names[predicted_idx],
            'confidence': float(predictions[0][predicted_idx]),
            'all_predictions': {
                class_names[i]: float(predictions[0][i]) 
                for i in range(len(class_names))
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)