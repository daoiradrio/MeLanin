#
# Python script to train a NN to reproduce the S1 vertical excitation of DHI dimers (E_exc)
# D. Bosch and L. Blancafort, Universitat de Girona, April 2022
#
#input: one of input_layer_generator.py output files as sys.argv[1]
#output: NN_E_exc_names.txt: names of dimers in validation and test sets
#NN_E_exc_TDDFT_energies.txt: TDDFT energy of dimers in validation and test sets
#NN_E_exc_predict.txt: predicted energy of dimers in validation and test sets
#compounds in the preceding three files follow the same order
#NN_E_exc.txt: final value of training, validation and test loss
#NN_E_exc.csv: history of training and validation losses for each epoch
import sys
import os
import tarfile
from six.moves import urllib
import pandas as pd
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
from zlib import crc32
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT_DIR = "."
CHAPTER_ID = "NN_E_exc"
IMAGES_PATH = os.path.join(PROJECT_ROOT_DIR, "images", CHAPTER_ID)
os.makedirs(IMAGES_PATH, exist_ok=True)

def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    path = os.path.join(IMAGES_PATH, fig_id + "." + fig_extension)
    print("Saving figure", fig_id)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)

dimerset = sys.argv[1]

dimer = pd.read_csv(dimerset, header = 0, sep=" ")

def split_train_test(data, test_ratio):
    shuffled_indices = np.random.permutation(len(data))
    test_set_size = int(len(data) * test_ratio)
    test_indices = shuffled_indices[:test_set_size]
    train_indices = shuffled_indices[test_set_size:]
    return data.iloc[train_indices], data.iloc[test_indices]

def test_set_check(identifier, test_ratio):
    return crc32(np.int64(identifier)) & 0xffffffff < test_ratio * 2**32

def split_train_test_by_id(data, test_ratio, id_column):
    ids = data[id_column]
    in_test_set = ids.apply(lambda id_: test_set_check(id_, test_ratio))
    return data.loc[~in_test_set], data.loc[in_test_set]

from tensorflow.python.keras import backend as K
def root_mean_squared_error(y_true, y_pred):
        return K.sqrt(K.mean(K.square(y_pred - y_true)))

y = dimer.filter(["E_exc"])
x = dimer

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.25, random_state=42)

names_train = x_train.filter(["Molec_name"])
names_test = x_test.filter(["Molec_name"])
names_val = x_val.filter(["Molec_name"])

x_train = x_train.drop(x_train.columns[0], axis=1)
x_test = x_test.drop(x_test.columns[0], axis=1)
x_val = x_val.drop(x_val.columns[0], axis=1)

x_train = x_train.drop("E_exc", axis=1)
x_test = x_test.drop("E_exc", axis=1)
x_val = x_val.drop("E_exc", axis=1)
x_train_post = x_train.drop("G_rel", axis=1)
x_test_post = x_test.drop("G_rel", axis=1)
x_val_post = x_val.drop("G_rel", axis=1)

# SELBST EINGEFÜGT

model = keras.Sequential([
    keras.layers.Input(shape=x_train_post.shape[1:]),
    keras.layers.Dense(7, activation="relu"),
    keras.layers.Dense(7, activation="relu"),
    keras.layers.Dense(1)
])

learning_rate = 5e-3
num_epochs = 500
model.compile(loss=root_mean_squared_error, optimizer=keras.optimizers.SGD(learning_rate=learning_rate))
history = model.fit(x_train_post, y_train, epochs=num_epochs, validation_data=(x_val_post, y_val))
mse_test = model.evaluate(x_test_post, y_test)

# ORIGINALER CODE (TATSÄCHLICH KEIN TRANSFER LEARNING)

'''
model = keras.models.Sequential([
    keras.layers.Input(shape=x_train_post.shape[1:]),
    keras.layers.Dense(7, activation="relu"),
    keras.layers.Dense(1)
])

hidden1 = model.layers[0]

model.get_layer('dense') is hidden1

#model.summary()

weights, biases = hidden1.get_weights()

pd.set_option('display.max_rows', None)

model.compile(loss=root_mean_squared_error, optimizer=keras.optimizers.SGD(learning_rate=5e-3))
history = model.fit(x_train_post, y_train, epochs=5, validation_data=(x_val_post, y_val))

history.history.keys()

model.save_weights("previous_weights_1.ckpt")

model2 = keras.models.Sequential([
    keras.layers.Input(shape=x_train_post.shape[1:]),
    keras.layers.Dense(7, activation="relu"),
])

model2.load_weights("previous_weights_1.ckpt")

model2.add(keras.layers.Dense(7, activation="relu"))
model2.add(keras.layers.Dense(1))

model2.summary()

model2.compile(loss=root_mean_squared_error, optimizer=keras.optimizers.SGD(lr=5e-3))
history = model2.fit(x_train_post, y_train, epochs=500, validation_data=(x_val_post, y_val))

mse_test = model2.evaluate(x_test_post, y_test)

prediction_val = model2.predict(x_val_post)
prediction_test = model2.predict(x_test_post)

history.history.keys()
plt.plot(pd.DataFrame(history.history))
plt.grid(True)
plt.axis([0,5000,0,1.5])
save_fig("NN_E_exc")
plt.show()

model2.save("NN_E_exc.h5")
model2.save_weights("NN_E_exc.ckpt")

provafile = open('NN_E_exc_names.txt','w')
provafile.write('%s\n' % (''.join(str(names_val))))
provafile.write('%s\n' % (''.join(str(names_test))))
provafile.close()

testfile = open('NN_E_exc.txt','w')
testfile.write('%s\n' % (''.join(str(mse_test))))
testfile.close()

reals = open('NN_E_exc_TDDFT_energies.txt','w')
reals.write('%s\n' % (''.join(str(y_val))))
reals.write('%s\n' % (''.join(str(y_test))))
reals.close()

predictfile = open('NN_E_exc_predict.txt','w')
predictfile.write('%s\n' % 'Validation set')
for el in prediction_val:
    predictfile.write('%s\n' % (' '.join(el.astype(str))))
predictfile.write('%s\n' % 'Test set')
for el in prediction_test:
    predictfile.write('%s\n' % (' '.join(el.astype(str))))
predictfile.close()
pd.DataFrame(history.history).to_csv("NN_E_exc.csv")
'''
