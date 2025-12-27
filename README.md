# Overview
This project trains a machine learning model to predict mental health state of social media users based on minimal features: Screen time, Social Media time, Sleep. It is supported by a webapplication using streamlit and a chatbot that gives advice based on the prediction using google gemini.
# Machine Learning Model
- After analyzing the data and training some models it was found that a few models, particularly decision tree based models get 100% accuracy.
- It was then concluded that only a few features are sufficient for the prediction.
- 3 features were selected based on ease of accessability for the user.
- Features like negative interaction count and others were excluded because they are not readily accessible to the user.
# Streamlit App
The streamlit webapp has 2 pages:
- Main Page: takes input from the user, gives it to the model then displays a prediction.
- Chatbot Page: based on the prediction it gives advice to the user and answers any questions they have.
# Chatbot
The webapp is supported by a chatbot using google gemini that is given a prompt of instructions to follow while talking to the user.
