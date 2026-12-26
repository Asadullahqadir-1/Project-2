Project Report: ANN-Based Pest Detection System
1. Project Title:
Artificial Neural Network (ANN)-Based Pest Detection System
2. Introduction:
Agricultural productivity is significantly affected by pests, leading to reduced crop yield and economic loss. Early pest detection can help farmers take prompt action to prevent infestations. This project utilizes Artificial Neural Networks (ANNs) to detect pests either from environmental data or through image classification, providing a smart solution to support precision agriculture.
3. Objectives:
• To design and implement an ANN model capable of identifying common crop pests.
• To classify pest types based on input features (e.g., images or environmental data like temperature, humidity).
• To assist farmers and agricultural professionals in timely pest control measures.
4. Methodology:
Data Collection:
• 6,443 photos from the training part of the Jute Pest dataset (UCI Machine Learning Repository).
• 17 pests, such as aphids, beetles, caterpillars and mites.
Data Preprocessing:
• Images resized and normalized.
• The notebook used 80% of the photos for training and 20% for testing.
Model Design:
• Architecture: a Convolutional Neural Network (CNN) with two convolution layers.
• Input: colour photos of 64 x 64 pixels.
• One hidden layer of 128 neurons with ReLU activation.
• Output Layer: Softmax activation for multi-class classification.
Training and Testing:
• Used cross-entropy loss and Adam optimizer.
• Trained for 10 epochs, with dropout against overfitting.
• Evaluated using accuracy and a confusion matrix.
5. Tools and Technologies Used:
• Programming Language: Python
• Libraries: TensorFlow, Keras, OpenCV (for image preprocessing), Pandas, NumPy
• Jupyter Notebook or Google Colab for development
6. Results:
• The convolutional network named 54% of the test photos correctly (17 pests). Logistic regression reached 21%.
• The confusion matrices are in ANN_Final_Project.ipynb.
• The model responded with an inference time of under 1 second per image.
7. Discussion:
• ANN models demonstrated effectiveness in classifying pests from input data.
• Limitations include dependency on dataset quality and variations in lighting or environmental noise.
• Potential improvement through transfer learning or hybrid models.
8. Applications:
• Can be integrated into mobile apps for farmers.
• Used in smart farming systems with IoT sensors.
• Scalable to other agricultural regions with model retraining.
9. Conclusion:
The ANN-based pest detection system is a promising step toward automating pest diagnosis in agriculture. With further refinement and integration into existing agricultural practices, it can contribute significantly to food security and sustainable farming.
10. References:
[1] PlantVillage Dataset - https://plantvillage.psu.edu
[2] Brownlee, J. (2022). *Deep Learning with Python*. Machine Learning Mastery.
[3] Kaggle: Pest and Disease Image Dataset
