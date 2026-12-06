# Chore Completion Classifier: demo app

Upload a photo of someone washing dishes or taking out the trash. The app predicts the chore
as either washing dishes or taking out the trash and whether the task is complete or incomplete, based on an image. 

The live app is hosted using Google Cloud. It can be accessed at this link: https://chore-classifier-4044699918.us-central1.run.app 
This will go inactive when not accessed, this requires a boot up which may take a few minutes.

To use the app, you can: upload, drag, or select one of the example images. The model will run and make a prediction on one of the four classes. These represent the combinations given the chore type and completion status. 

The results show the prediction and the confidence of the prediction. The higher the confidence the more likely the model believes that prediction is correct. 

-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# User Guide

The chore completion classifier looks at an images and answers:

What is the chore type: washing dishes or taking out garbage

Is it done: complete or incomplete

These two questions allow for four possible answers which are the prediction classes

Washing Dishes|Complete        Dishes are clean and put away
Washing Dishes|Incomplete      Dishes are still dirty or left out
Taking Out Trash|Complete      Trash has been taken out
Taking out Trash|Incomplete    Trash is waiting to be taken out

This task is supposed to be part of a larger chore distribution app; its goal is to hold housemates accountable for completing chores by taking a picture of the chore once completed and getting verification that it is done.

The photo is turned into a list of numbers by CLIP ViT-B/32 which is a pretrained image model. A logistic regression classifier trained on 66 labeled images then picks one of the four possible classes. This model was taken from Elias Abueitas entry inside of my Kaggle competition. 

The app can be open and ran on the link above. Check the README above for the complete breakdown on how to run and interpret the results.
There are some error messages that can occur when running the app. 
The first is "No image provided", an image has to be uploaded before pressing submit
"Image is too small", an image has to be at least 32x32 pixels
"Image is too large", an image cannot be larger than 2048x2048 pixels
"Could not read the file", and image has to either be a .jpeg or .png
"Low confidence", the model could not make a prediction with confidence over 50% random guess

Documentation:
app.py: The web app using Gradio
classifier.py: Loads the model, checks the images, makes and summarizes the predictions
embed.py: Turn photos into CLIP features
train.py: Trains the model and reports cross-validation macro-F1
make_examples.py: Picks the example photo
benchmark.py: Measures the speed and memory of each prediction
test_logic.py: Tests the predictions
model.joblib: The model
Dockerfile: Builds the container for the app

Work Flow-
The model works when the user uploads an image into the app
Gradio passes it to the app.py as a PIL image
checks if the image is the right size 32x2048
if not it throws an error
if yes it converts the image to RGB
CLIP processes the image by resizing to 224 px, center crop, and normalize
CLIP ViT-B/32 image encoder frozen, PyTorch, CPU
512-number embedding scaled to length 1
Logistic regression predicts over 4 classes
Summarizes: top class, chore and status split, low confidence error if highest class is < 0.5. 
Gradio shows the label with probabilities and a summary

The classifier uses logistic regression with class weights balanced due to imbalance inside of the classes. 
Here are the results of the models from the Kaggle competitions 
Submission Rankings:

Combined is the mean of the public and private scores.

1. **Venkat Repaka** (run 7), Combined 0.943
   - Public 0.94155, Private 0.94444
   - Approach: 5 frozen image models (DINOv2, SigLIP, EVA-02, OpenCLIP ViT-H, OpenAI CLIP), photo+mirror features, one extra-trees classifier each, probabilities averaged; 66 training photos only

2. **Elias Abueita** (run 2), Combined 0.882
   - Public 0.94444, Private 0.81944
   - Approach: CLIP ViT-B/32 features + weighted logistic regression or RBF SVM

3. **Adithi Sunke** (run 2), Combined 0.882
   - Public 0.94444, Private 0.81944
   - Approach: No information

4. **Aymen Masmoudi** (run 1), Combined 0.862
   - Public 0.94444, Private 0.77904
   - Approach: MobileNetV2 features + logistic regression

5. **Hina Kramer** (run 1), Combined 0.860
   - Public 0.83333, Private 0.8875
   - Approach: CLIP ViT-B/32 + ResNet18 features, RBF SVM (C=10), chosen by nested cross-validation

6. **Jerad Dunne** (run 1), Combined 0.827
   - Public 0.82905, Private 0.82449
   - Approach: CLIP ViT-L/14 + DINOv2-base embeddings + MLP (3 seeds averaged)

7. **Suleman Saddet** (run 3), Combined 0.818
   - Public 0.8875, Private 0.74786
   - Approach: No information

8. **Shaun Sarcona** (run 6), Combined 0.784
   - Public 0.89989, Private 0.6681
   - Approach: ResNet-50 on images, 20 epochs, lr 1e-4, early-stopping check

9. **Elliot Pak** (run 2), Combined 0.771
   - Public 0.775, Private 0.76623
   - Approach: CLIP ViT-L/14 + logistic regression (factored type/status) or 2-head MLP

10. **BM Trained** (run NA), Combined 0.733
    - Public 0.74743, Private 0.71924
    - Approach: ResNet50 + Logistic Regression

11. **BM Random** (run NA), Combined 0.348
    - Public 0.32619, Private 0.37003
    - Approach: Random

12. **BM Majority** (run NA), Combined 0.117
    - Public 0.125, Private 0.10869
    - Approach: Majority

Selected Approach: For my approach I decided to continue with Elias’s CLIP ViT-B/32 features + weighted logistic regression or RBF SVM approach. This approach managed to score 0.94444 on the public test and 0.81944 on the private test set giving it a combined score of 0.882. This means that it is the second best model following Venkat’s approach. I decided to choose Elias’s approach over Venkat’s due to the increase in speed in exchange for accuracy. Venkat’s approach scored better on both test sets but required 5 different large image models to be loaded at once, images are embedded twice normal and mirrored. This is a little too large for what I was considering so I choose slightly worse performance for a lighter load. The other option that I was close to selecting was Aymen’s approach which is the lightest approach. I opted out in favor of slightly better accuracy.

ModelCard.md what the model is, how it was evaluated, and limits
DatasetCard.md where the photos came from, labels, splits and the competition leaderboard

This app is hosted on Google Cloud Run from the Dockerfile

Contributions: 
Elias Abueita: Built the model (CLIP ViT-B/32 with logistic regression in the Kaggle Competition: https://colab.research.google.com/drive/16vmumNZpz201R08qE9jLOMstEFyR1dvD
I built the Kaggle competition and the dataset, then took the model that Elias created to create the app
Claude AI helped to fix some of app code and deployment steps, all steps were corrected by me
Some of the software used inside of this build include CLIP from OpenAI, Hugging Face Transformers, scikit-learn, PyTorch, and Gradio

Limitations:
There are some limitations of this model:

This is a small training set with 66 training and 36 test images, which is small for training

Recognizing the chore type is solved, the complete vs incomplete is what both the model and annotators disagree or get wrong

This model only works properly on washing the dishes and taking out garbage other chores are saved for future work.

This model is hosted on Cloud using CPU it can be slow at times especially the first boot.

Because this app is hosted on Cloud it is not permanently up after the trial period ends the app will be taken down (can still be ran locally) 



