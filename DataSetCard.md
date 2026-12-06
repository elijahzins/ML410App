DatasetCard
102 photos of two chores: washing dishes and taking out the garbage. Each photo is labeled with the chore and whether it is Complete or Incomplete. Used for a class Kaggle competition in ARI 410/510 and to train the Chore Completion Classifier.

Dataset Details
Dataset Description
The goal is a tool that recognizes a chore and its completion status. The photos show the places where the chores happen. There are four classes: Washing Dishes Complete, Washing Dishes Incomplete, Taking Out Trash Complete, Taking Out Trash Incomplete. The task is image classification, scored with macro-F1.
Annotators also wrote a short reason for each completion decision. The reasons are not in the ground-truth table, which only has instance, chore_type and completion_status.
Created by Elijah Zinsli
License: CC0 1.0 Universal. Anyone can use the dataset for any purpose.

Uses
Practicing and comparing image classifiers on a small labeled set.
Judging other types of chores or 100% accuracy will not always work

Dataset Structure
train.csv: 66 training photos with labels
test.csv: 36 test photos without labels (18 public, 18 private on Kaggle)
solution.csv: labels for the 36 test photos
The CSV files link to photos on a public GitHub repo.
https://github.com/elijahzins/chore-images


Labels for all 102 photos:
Washing Dishes: 51. Taking Out Trash: 51.
Incomplete: 56. Complete: 46.
Taking Out Trash Incomplete 31, Washing Dishes Complete 26, Washing Dishes Incomplete 25, Taking Out Trash Complete 20.

Training photos per class (66 photos): Taking Out Trash Incomplete 20, Washing Dishes Complete 17, Washing Dishes Incomplete 16, Taking Out Trash Complete 13.

Labeling rules:
Washing Dishes is Complete if the dishes are drying, clean or put away. It is Incomplete if they are dirty, covered in food or stacked carelessly in the sink.
Taking Out Trash is Complete if the can is empty, bags are stacked outside, or the garbage is in a dumpster. It is Incomplete if there are full or partly full bags or loose garbage.
Partly done counts as Incomplete.
If a decision cannot be made, mark it Incomplete.

Competition leaderboard (macro-F1, Combined is the mean of public and private):
1. Venkat Repaka (run 7): Combined 0.943, public 0.94155, private 0.94444. 5 frozen image models (DINOv2, SigLIP, EVA-02, OpenCLIP ViT-H, OpenAI CLIP), photo+mirror features, one extra-trees classifier each, probabilities averaged; 66 training photos only
2. Elias Abueita (run 2): Combined 0.882, public 0.94444, private 0.81944. CLIP ViT-B/32 features + weighted logistic regression or RBF SVM
3. Adithi Sunke (run 2): Combined 0.882, public 0.94444, private 0.81944. No information
4. Aymen Masmoudi (run 1): Combined 0.862, public 0.94444, private 0.77904. MobileNetV2 features + logistic regression
5. Hina Kramer (run 1): Combined 0.860, public 0.83333, private 0.8875. CLIP ViT-B/32 + ResNet18 features, RBF SVM (C=10), chosen by nested cross-validation
6. Jerad Dunne (run 1): Combined 0.827, public 0.82905, private 0.82449. CLIP ViT-L/14 + DINOv2-base embeddings + MLP (3 seeds averaged)
7. Suleman Saddet (run 3): Combined 0.818, public 0.8875, private 0.74786. No information
8. Shaun Sarcona (run 6): Combined 0.784, public 0.89989, private 0.6681. ResNet-50 on images, 20 epochs, lr 1e-4, early-stopping check
9. Elliot Pak (run 2): Combined 0.771, public 0.775, private 0.76623. CLIP ViT-L/14 + logistic regression (factored type/status) or 2-head MLP
10. BM Trained: Combined 0.733, public 0.74743, private 0.71924. ResNet50 + Logistic Regression
11. BM Random: Combined 0.348, public 0.32619, private 0.37003. Random
12. BM Majority: Combined 0.117, public 0.125, private 0.10869. Majority


Dataset Creation
An easy-to-describe task that is hard to get exactly right: chore type solved but completion status can be more subjective
The photos are personal photos and free stock photos from Pexels and Unsplash. For training, images are downloaded from their GitHub links and converted to RGB.
Agreement was measured with Krippendorff's alpha. Chore type: 0.943 (very high). Completion: 0.791 (good, but more subjective).
Ground truth was set by majority vote. Chore type: 97 unanimous, 4 majority, 1 tie. Completion: 84 unanimous, 15 majority, 3 ties. The host decided the ties (photo 51 for chore type; photos 26, 31 and 61 for completion).
The host and photographers on Pexels and Unsplash. No demographic information was collected.

Limitations
Small dataset 66 training photos and 36 test photos.
Narrow range of scenes and cameras.
Only two chore types
Complete versus Incomplete is a judgment call. Annotators agreed less on completion than on chore type.
Incomplete is more common than Complete, mostly in trash photos (31 against 20).
