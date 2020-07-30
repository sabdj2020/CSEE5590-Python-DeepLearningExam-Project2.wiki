<br><br><br><br><br><br><br><br><br><br><br><br><br><br><br><br>

# Deep_Learning_Exam

## Contributors
1. Name: Mehmet Acikgoz 

   Class Id: 1

2. Name: Coltyn Gatton

   Class Id: 14

3. Name: Giovanni Hawver

   Class Id: 002

4. Name: Sabrina Djeddi

   Class Id: 10

***
# Question #1:

## Task:  Implement text classification on the review’s sentiment dataset using CNN model.

[Please click here to reach the source code : ](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/SourceCode/Question1.ipynb)

[Please click on the link to see the recording: ](https://drive.google.com/file/d/143aUIWIhBXTlKm4QiAsPBDREZYnr1oj5/view?usp=sharing)

After we import the necessary libraries, we load the dataset. The dataset used in the question are train and test dataset. 
We only loaded the related columns from  both files as in the followings.

Loading the train dataset:
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/load_data_1.JPG)

Loading the test dataset and cleaning the reviews in both train and test dataset:
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/load_data_2.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/load_data_3.JPG)

Since we do have target values in the train dataset, we need to create another dataset for validation. So, taking 20 % of the train dataset as validation set will help us to evaluate the model. 

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/split_train_test.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/preprocessing_text.JPG)

### a. Include Embedding layer in the design of your models and report if that leads to a better performance
We used a plain CNN model without dropping out features.

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/CNN_Model_NoDropOut.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/CNN_Model_1.png)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/History_Model_1.JPG)


### b. Plot loss of the model and report if you see any overfitting problem

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/ValAccuracy_Model_1.png)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/Model_1_Evaluation.JPG)


### c. What techniques you can apply to fix overfitting model
   We can use the following techniques to overcome overfitting.
   * Cross-validation (K-fold cross validation)
   * Train with more data
   * Early stopping (mostly in deep learning model)
   * Regularization: Regularization refers to a broad range of techniques for artificially forcing your model to be simpler.
       * The method will depend on the type of learner you’re using. 
       * For example, you could prune a decision tree, 
       * use dropout on a neural network, 
       * or add a penalty parameter to the cost function in regression
* Ensembling


![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/CNN_Model_WithDropOut.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/CNN_Model_2.png)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/History_Model_2.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/ValAccuracy_Model_2.png)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/question1/Documentation/Model_2_Evaluation.JPG)

# Question #2:

## Task: Implement text classification on the 20news_group datasetusing LSTM model.  

### Step 1: Include necessary libraries 
![](https://user-images.githubusercontent.com/66711016/88858831-3c119c80-d1be-11ea-82f3-0f708b390091.jpg)

### Step 2: Retrieve data, encode the data so it can be used in a machine learning model, assign values for necessary variables, Tokenize the data, apply train_test_split, and pad all the tokens.
![](https://user-images.githubusercontent.com/66711016/88858833-3c119c80-d1be-11ea-9330-0c44114cf52e.jpg)

### Step 3: Fit the tokenized data, and build the model. The embedding layer is necessary in order to fit the LSTM.
![](https://user-images.githubusercontent.com/66711016/88858834-3caa3300-d1be-11ea-9231-196183cf6c6a.jpg)

### Step 4: Compile the model, fit the model to the history object, and evaluate the loss/accuracy. (I also printed the keys for the history object to be thorough)
![](https://user-images.githubusercontent.com/66711016/88858835-3caa3300-d1be-11ea-9cde-f8540bd6f811.jpg)

### Step 5:  Plot the loss and accuracy. I see overfitting. To handle overfitting in the future, add more drop out layers and make the networks capacity smaller.
![](https://user-images.githubusercontent.com/66711016/88858836-3caa3300-d1be-11ea-8957-02eff50ccaf4.jpg)
![](https://user-images.githubusercontent.com/66711016/88860119-bb07d480-d1c0-11ea-884e-8e0a23204452.jpg)
![](https://user-images.githubusercontent.com/66711016/88860117-bb07d480-d1c0-11ea-8a6a-4f0484c33f06.jpg)

# Question #3:

## Task: Implement image classification with CNN model, using one of the below datasets.
* Report your classification result with and without doing scaling
* Save the model and then predict on one of the test data. Report the prediction and check if it has been predicted correctly or not


[Data Set Used](https://www.kaggle.com/prasunroy/natural-images)

[Source Code](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/tree/master/exam2)

[Video Link](https://youtu.be/bhYd8LG3ncA)

### Import Libraries
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/1.JPG)

### path where stored the images of each Class and path where to store the resized images
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/2.JPG)

### Data Augmentation

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/3.JPG)

###  copy and paste images of each class into a new folder(resized_img) after resizing all images of each class
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/4.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/5.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/6.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/6.JPG)

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/7.JPG)

### Open one image in the new resized file and store it into array

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/8.JPG)

### Open each image in the new resized file and store it into matrix after flatten it into one row
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/9.JPG)

### create a label which will contain number of samples and classes

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/10.JPG)

### Shuffle inorder to make our system more stable 

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/11.JPG)

### show one of the data with dimensions given
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/12.JPG)

### split data into train and test
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/13.JPG)

### Reshape and Scale data
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/14.JPG)

### make the target Numerical
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/15.JPG)

### Create a Sequential Model and compile it
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/16.JPG)
### Fit the model
```python
model.fit(x_train, y_train, batch_size = batch_size,epochs = 10,
          validation_data=(x_test, y_test))

```
### Save the model and load it, Predict on one test image
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/exam2/documentation/17.JPG)


# Question #4:

## Task: The  purpose  of  this  question  is  to  learn  about  text  generation.  Use New  York  Times Comments and Headlines to train a text generation language model which can be used to generate News Headlines a.Pass a sample headline or word to the model and predict the generated headline.

Video Link:https://umkc.hosted.panopto.com/Panopto/Pages/Viewer.aspx?id=1833b825-0bab-4b0f-82d0-ac08003f3d5c


Step1: Combine the article datasets

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p4/images/Screen%20Shot%202020-07-29%20at%209.42.18%20PM.png)

Step2: Clean the data. Getting rid of punctuation and unnecessary data.

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p4/images/Screen%20Shot%202020-07-29%20at%209.42.50%20PM.png) 

This is what the cleaned data looks like.

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p4/images/Screen%20Shot%202020-07-29%20at%209.43.02%20PM.png)

Step3: Encode and tokenize the data.

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p4/images/Screen%20Shot%202020-07-29%20at%209.43.10%20PM.png) 

Step4: This is the LSTM model.
![]( https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p4/images/Screen%20Shot%202020-07-29%20at%209.43.27%20PM.png)


Step5: Test the headline generator

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p4/images/Screen%20Shot%202020-07-29%20at%209.43.42%20PM.png)


# Question #5:

## Task: Apply  Autoencoder  on  the Cifar_10 dataset and  then  pass  the  result  of  Autoencoder  to CNN or LSTM or three layers model to classify data.

step1: This is the autoencoded data.

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p5/images/Screen%20Shot%202020-07-29%20at%2010.27.53%20PM.png)

step2: This is the PCA data

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p5/images/Screen%20Shot%202020-07-29%20at%2010.28.39%20PM.png)

step3:The data was split the same way in both programs
![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p5/images/Screen%20Shot%202020-07-29%20at%2010.28.00%20PM.png)

step4: Here is the model used for both PCA adn autoencoding

![](https://github.com/sabdj2020/CSEE5590-Python-DeepLearningExam-Project2/blob/master/p5/images/Screen%20Shot%202020-07-29%20at%2010.28.05%20PM.png)

Unfortunately, I could not get this model to run properly on my PC. Whenever I would run it on both programs it would get stuck on epoch one batch 2. I am not sure if this was a PC problem or I problem with my model. I am assuming that it is the latter. Sorry, for the incompleteness.


## References:
* https://www.kaggle.com/nafisur/keras-models-lstm-cnn-gru-bidirectional-glove 
* https://www.kaggle.com/antmarakis/cnn-baseline-model
* https://www.youtube.com/watch?v=2pQOXjpO_u0&t=850s
* https://www.youtube.com/watch?v=hb5hoDMcmeE
* https://www.youtube.com/watch?v=5mDYijMfSzs
* https://medium.com/nybles/create-your-first-image-recognition-classifier-using-cnn-keras-and-tensorflow-backend-6eaab98d14dd




