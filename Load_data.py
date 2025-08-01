import numpy as np
import pandas as pd

def Load_data(DB):
    feat=np.load(f"data_loader/Embedded_text/{DB}_Embedded_text.npy")
    label=np.load(f"data_loader/gan_text_labels/{DB}_gan_labels.npy")

    return feat,label

def Load_data2(DB):

    # feat = np.load(f"../data_loader/Embedded_text/{DB}_Embedded_text.npy")
    feat = np.load(f"../data_loader/Embedded_text/{DB}_Embedded_text.npy")
    # label = np.load(f"../data_loader/gan_text_labels/{DB}_gan_labels.npy")
    label = np.load(f"../data_loader/gan_text_labels/{DB}_gan_labels.npy")

    return feat, label

def train_test_split2(DB,percent,NUM=570):

    feat,label=Load_data(DB)

    class_0_indices = np.where(label == 0)[0]  # this line chooses all the 0-label index in the label data
    class_1_indices = np.where(label == 1)[0]  # this line chooses all the 1-label index in the label data
    class_2_indices = np.where(label == 2)[0]  # this line chooses all the 2-label index in the label data
    class_3_indices = np.where(label == 3)[0]  # this line chooses all the 3-label index in the label data
    class_4_indices = np.where(label == 4)[0]  # this line chooses all the 4-label index in the label data

    selected_class_0 = np.random.choice(class_0_indices, NUM,
                                        replace=False)  # randomly chooses 1000 indices from the class_0_indices
    selected_class_1 = np.random.choice(class_1_indices, NUM,
                                        replace=False)  # randomly chooses 1000 indices from the class_1_indices

    selected_class_2 = np.random.choice(class_2_indices, NUM,
                                        replace=False)  # randomly chooses 1000 indices from the class_0_indices
    selected_class_3 = np.random.choice(class_3_indices, NUM,
                                        replace=False)  # randomly chooses 1000 indices from the class_1_indices
    selected_class_4 = np.random.choice(class_4_indices, NUM,
                                        replace=False)  # randomly chooses 1000 indices from the class_0_indices

    selected_indices = np.concatenate(
        [selected_class_0, selected_class_1, selected_class_2, selected_class_3, selected_class_4])  # joining all the classes together
    np.random.shuffle(selected_indices)  # randomly shuffles the  selected indices

    balanced_feat = feat[selected_indices]
    balanced_lab = label[selected_indices]

    data_size = balanced_feat.shape[0]  # Checks the shape of balanced_feat to convert the training_percentage to integer
    actual_percentage = int((data_size / 100) * percent)  # Converted the float training percentage to integer
    training_sequence = balanced_feat[:actual_percentage]  # splitting the training data
    training_labels = balanced_lab[:actual_percentage]  # splitting the training label
    testing_sequence = balanced_feat[actual_percentage:]   # splitting the testing sequence
    testing_labels = balanced_lab[actual_percentage:]    # splitting the Testing labels

    return training_sequence,testing_sequence,training_labels,testing_labels

