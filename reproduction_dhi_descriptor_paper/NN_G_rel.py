#
# Python script to train a NN to reproduce the relative energy of DHI dimers (G_rel)
# D. Bosch and L. Blancafort, Universitat de Girona, April 2022
#
# input: one of dhi_input_layer_generator.py output files as sys.argv[1]
# output: NN_G_rel_names.txt: names of dimers in validation and test sets
# NN_G_rel_DFT_energies.txt: DFT energy of dimers in validation and test sets
# NN_G_rel_predict.txt: predicted energy of dimers in validation and test sets
# compounds in the preceding three files follow the same order
# NN_G_rel.txt: final value of training, validation and test loss
# NN_G_rel.csv: history of training and validation losses for each epoch
#



import sys
import os
import keras

import pandas as pd
import matplotlib.pyplot as plt

#from tensorflow import keras
from sklearn.model_selection import train_test_split

from tensorflow.python.keras import backend as K



def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    path = os.path.join(fig_id + "." + fig_extension)
    print("Saving figure", fig_id)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)



#@keras.saving.register_keras_serializable()
def root_mean_squared_error(y_true, y_pred):
        return K.sqrt(K.mean(K.square(y_pred - y_true)))



# Read input data
dimerset = sys.argv[1]
dimer = pd.read_csv(dimerset, header = 0, sep=" ")
y = dimer.filter(["G_rel"])
x = dimer

# create result directories if they do not exist yet
RESULTS_PATH = f"/Users/dario/side_project_melanin/dhi_dimers_nn/RESULTS_{dimerset.split(sep=".")[0]}"
os.makedirs(RESULTS_PATH, exist_ok=True)
PROJECT_ROOT_DIR = "."
CHAPTER_ID = "NN_G_rel"
IMAGES_PATH = os.path.join(PROJECT_ROOT_DIR, RESULTS_PATH, "images", CHAPTER_ID)
os.makedirs(IMAGES_PATH, exist_ok=True)

# Split data into training, validation and test set
# train_split = 0.8 # not needed, just for clarity
valid_split = 0.25 # defined in terms of full train split taken out out complete data set
test_split = 0.2
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_split, random_state=42)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=valid_split, random_state=42)

# refactor dataframes, remove unneeded columns
names_train = x_train.filter(["Molec_name"])
names_test = x_test.filter(["Molec_name"])
names_val = x_val.filter(["Molec_name"])

x_train = x_train.drop(x_train.columns[0], axis=1)
x_test = x_test.drop(x_test.columns[0], axis=1)
x_val = x_val.drop(x_val.columns[0], axis=1)

x_train = x_train.drop("G_rel", axis=1)
x_test = x_test.drop("G_rel", axis=1)
x_val = x_val.drop("G_rel", axis=1)

x_train_post = x_train.drop("E_exc", axis=1)
x_test_post = x_test.drop("E_exc", axis=1)
x_val_post = x_val.drop("E_exc", axis=1)
print(f"#################### {x_train_post.shape}")

# define model
'''
model = keras.Sequential([
    keras.layers.Input(shape=x_train_post.shape[1:]),
    keras.layers.Dense(7, input_shape=(12,), activation="relu"),
    keras.layers.Dense(7, input_shape=(7,), activation="relu"),
    keras.layers.Dense(1, input_shape=(7,))
])
'''
model = keras.Sequential([
    keras.layers.Input(shape=x_train_post.shape[1:]),
    keras.layers.Dense(7, activation="relu"),
    keras.layers.Dense(7, activation="relu"),
    keras.layers.Dense(1)
])

# print model parameter summary table
#model.summary()

# ???
#pd.set_option("display.max_rows", None)

# initialize model
learning_rate = 1e-2
num_epochs = 200
model.compile(loss=root_mean_squared_error, optimizer=keras.optimizers.SGD(learning_rate=learning_rate))

# train model
history = model.fit(x_train_post, y_train, epochs=num_epochs, validation_data=(x_val_post, y_val))

# evaluate trained model
mse_test = model.evaluate(x_test_post, y_test)
#mse_test2 = model.evaluate(x_train_post, y_train)
#mse_test3 = model.evaluate(x_val_post, y_val)
#prediction_val = model.predict(x_val_post)
#prediction_test = model.predict(x_test_post)

'''
# save training and validation loss curves as plot
plt.plot(pd.DataFrame(history.history))
plt.grid(True)
plt.axis([0,5000,0,70])
#save_fig(f"{IMAGES_PATH}/NN_G_rel")
plt.show()

# save trained model
model.save(f"{RESULTS_PATH}/model.keras")
#model.save_weights(f"{RESULTS_PATH}/NN_G_rel.ckpt.weights.h5") # necessary when already called model.save before??

# ???
provafile = open(f"{RESULTS_PATH}/NN_G_rel_names.txt", "w")
provafile.write("%s\n" % ("".join(str(names_val))))
provafile.write("%s\n" % ("".join(str(names_test))))
provafile.close()

testfile = open(f"{RESULTS_PATH}/NN_G_rel.txt", "w")
testfile.write("%s\n" % ("".join(str(mse_test2))))
testfile.write("%s\n" % ("".join(str(mse_test3))))
testfile.write("%s\n" % ("".join(str(mse_test))))
testfile.close()

reals = open(f"{RESULTS_PATH}/NN_G_rel_DFT_energies.txt", "w")
reals.write("%s\n" % ("".join(str(y_val))))
reals.write("%s\n" % ("".join(str(y_test))))
reals.close()

predictfile = open(f"{RESULTS_PATH}/NN_G_rel_predict.txt", "w")
predictfile.write("%s\n" % "Validation set")
for el in prediction_val:
    predictfile.write("%s\n" % (" ".join(el.astype(str))))
predictfile.write("%s\n" % "Test set")
for el in prediction_test:
    predictfile.write("%s\n" % (" ".join(el.astype(str))))
predictfile.close()
pd.DataFrame(history.history).to_csv(f"{RESULTS_PATH}/NN_G_rel.csv")
'''
