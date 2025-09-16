import numpy as np
import tflearn as tf
import gym
# from tflearn.datasets import titanic
# titanic.download_dataset('titanic_dataset.csv')

from tflearn.data_utils import load_csv
data, labels = load_csv('titanic_dataset.csv',
                        target_column=0,
                        categorical_labels=True,
                        n_classes=2,
                        columns_to_ignore=[2,7])
# change M/F to 0/1
for row in data:
    if row[1] == 'female':
        row[1] = 1
    else:
        row[1] = 0

# set up the neural network
net = tf.input_data(shape=[None, 6])
net = tf.fully_connected(net, 32)
net = tf.fully_connected(net, 32)
net = tf.fully_connected(net, 2, activation='softmax')
net = tf.regression(net)

# Define model
model = tf.DNN(net)
# Start training (apply gradient descent algorithm)
model.fit(data, labels, n_epoch=10, batch_size=16, show_metric=True)

# [class, sex, age, siblings/spouse, parents and children, cost]
dicaprio = [1, 0, 52, 1, 2, 1000.0]
winslet = [1, 1, 43, 1, 2, 1000.0]
kai = [1, 0, 14, 1, 2, 1000]

print(model.predict([dicaprio]))
print(model.predict([winslet]))
print(model.predict([kai]))