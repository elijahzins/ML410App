ModelCard 
Looks at a photo of a chore and says the chore type and whether it is complete or incomplete 

Model Description:
A pretrained CLIP ViT-B/32 image model turns each images into 512 numbers. A logistic regression classifier trained on the 66 traiing images turns those numbers into
probabilities for the four different classes. This approach was developed by Elias Abueita inside of the class Kaggle competition and then I turned it into a working app
The model is an image classifier that uses forzen clip embeddings + LR 

License: CC01

The uses cases for this model are just uploading an image of the on of the two chore types and the app will predict which of the two chores it is and the state of the chore
with probabilities for each class. The scope of the project is limited to just the two given types of chores, more chore types is a possible future development. The model is 
NOT 100% accurate so human verification is also needed. 

There are some limitations of the model it is only trained on 66 images, while diverse they do not cover all possibilities nor is the data large enough to support that
Chore type is solved; models and human annotators can predict that at 99% confidences. The trouble comes from completion which is more subjective. It was only tested on 36
images so results may not generalize. Take the predictions as a guess rather than definitive answer.

The training procedure embeds the images with CLIP and estimates performance with 5-fold cross validation, then fits the classifier and the saves the model as model.joblib
The hyperparameters have frozen CLIP embeddings with LR from scikit-learn ran on CPU with C=10, class_weight = balanced, max_iter=2000, and random_state=42

The metric to measure the model is macro-F1 with the cross validation at 0.728, accuracy on the test set at 88.9%, the public test score of 0.94444 and private test score of 
0.81944. The combined score of 0.882. These were the direct results of Elias's model. 

The model is a one pass and runs off of CPU in Google Cloud that turns off when idle. This should have a very minimal impact on the environment. 

For questions pleases reach out to ezinsli_84434 on Discord, elijahzins@gmail.com for email, or right here on GitHub!
