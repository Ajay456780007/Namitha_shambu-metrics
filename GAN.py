import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, Embedding, Flatten, Input, Reshape, LSTM, Bidirectional
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import random
from tqdm import tqdm
from tensorflow.keras.layers import Lambda
# import os
# # from tensorflow.keras.layers import Concatenate
# # # ------------------------- 1. Preprocess Text and Labels -------------------------
# # # texts = [
# # #     "I love this product",
# # #     "This is awful",
# # #     "Amazing quality",
# # #     "Very bad experience",
# # #     "Not good",
# # #     "Excellent support",
# # #     "Poor packaging",
# # #     "Highly recommend",
# # #     "Waste of money",
# # #     "Loved it"
# # #
# # # ]
# # # labels = ["positive", "negative", "positive", "negative", "negative", "positive", "negative", "positive", "negative", "positive"]
# # #
# # # # Label encode
# # # label_encoder = LabelEncoder()
# # # y_encoded = label_encoder.fit_transform(labels)
# # # num_classes = len(label_encoder.classes_)
# # #
# # # # Tokenize and pad
# # # tokenizer = Tokenizer()
# # # tokenizer.fit_on_texts(texts)
# # # X_seq = tokenizer.texts_to_sequences(texts)
# # # X_pad = pad_sequences(X_seq, padding="post")
# # # vocab_size = len(tokenizer.word_index) + 1
# # # max_len = X_pad.shape[1]
# #
# # # ------------------------- 2. Self-Attention Layer -------------------------
# # class SelfAttention1D(Layer):
# #     def __init__(self, units):
# #         super().__init__()
# #         self.units = units
# #
# #     def build(self, input_shape):
# #         self.Wq = Dense(self.units)
# #         self.Wk = Dense(self.units)
# #         self.Wv = Dense(self.units)
# #
# #     def call(self, x):
# #         Q = self.Wq(x)
# #         K = self.Wk(x)
# #         V = self.Wv(x)
# #
# #         score = tf.matmul(Q, K, transpose_b=True)
# #         score /= tf.math.sqrt(tf.cast(self.units, tf.float32))
# #         weights = tf.nn.softmax(score, axis=-1)
# #         context = tf.matmul(weights, V)
# #         return context
# #
# # def GAN(X_pad,y_encoded,num_classes,max_len,vocab_size,tokenizer):
# # # ------------------------- 3. Generator -------------------------
# #     def build_generator(z_dim, num_classes, max_len, vocab_size):
# #         z_input = Input(shape=(z_dim,))
# #         label_input = Input(shape=(1,), dtype='int32')
# #
# #         label_embed = Embedding(num_classes, z_dim)(label_input)
# #         label_embed = Flatten()(label_embed)
# #         x = tf.keras.layers.Concatenate()([z_input, label_embed])
# #
# #         x = Dense(max_len * 128)(x)
# #         x = Reshape((max_len, 128))(x)
# #
# #         x = SelfAttention1D(64)(x)
# #         x = SelfAttention1D(64)(x)
# #
# #         x = Dense(64, activation='relu')(x)
# #         out = Dense(vocab_size, activation='softmax')(x)
# #
# #         return Model([z_input, label_input], out, name="text_generator")
# #
# #     # ------------------------- 4. Discriminator -------------------------
# #     def build_discriminator(num_classes, max_len, vocab_size):
# #         seq_input = Input(shape=(max_len,))
# #         label_input = Input(shape=(1,), dtype='int32')
# #
# #         x = Embedding(vocab_size, 64, input_length=max_len)(seq_input)
# #         label_embed = Embedding(num_classes, max_len)(label_input)
# #         label_embed = Flatten()(label_embed)
# #         label_embed = Reshape((max_len, 1))(label_embed)
# #         x = Concatenate(axis=-1)([x, label_embed])
# #
# #         x = Bidirectional(LSTM(64, return_sequences=True))(x)
# #         x = SelfAttention1D(32)(x)
# #         x = Flatten()(x)
# #         x = Dense(64, activation='relu')(x)
# #         out = Dense(1)(x)
# #
# #         return Model([seq_input, label_input], out, name="text_discriminator")
# #
# #     # ------------------------- 5. Losses -------------------------
# #     def d_loss_fn(y_pred, is_real):
# #         real = tf.ones_like(y_pred) if is_real else tf.zeros_like(y_pred)
# #         return tf.reduce_mean(tf.keras.losses.binary_crossentropy(real, y_pred, from_logits=True))
# #
# #     def g_loss_fn(fake_pred):
# #         return -tf.reduce_mean(fake_pred)
# #
# #     # ------------------------- 6. SAGAN Trainer -------------------------
# #     class TextSAGAN(tf.keras.Model):
# #         def __init__(self, generator, discriminator, z_dim):
# #             super().__init__()
# #             self.gen = generator
# #             self.disc = discriminator
# #             self.z_dim = z_dim
# #
# #             self.d_loss_metric = tf.keras.metrics.Mean(name="d_loss")
# #             self.g_loss_metric = tf.keras.metrics.Mean(name="g_loss")
# #
# #         def compile(self, g_opt, d_opt):
# #             super().compile()
# #             self.g_opt = g_opt
# #             self.d_opt = d_opt
# #
# #         @property
# #         def metrics(self):
# #             return [self.d_loss_metric, self.g_loss_metric]
# #
# #         def train_step(self, data):
# #             if isinstance(data, tuple) and len(data) == 1:
# #                 print(f"Data received in train_step: {type(data)}, length: {len(data)}")
# #                 print(f"Data content: {data}")
# #                 real_x, real_labels = data[0]
# #
# #             else:
# #                 print(f"Data received in train_step: {type(data)}, length: {len(data)}")
# #                 print(f"Data content: {data}")
# #                 (real_x, real_labels), *_ = data
# #             z = tf.random.normal((tf.shape(real_labels)[0], self.z_dim))
# #
# #             with tf.GradientTape() as d_tape, tf.GradientTape() as g_tape:
# #                 fake_x = self.gen([z, real_labels], training=True)
# #                 fake_preds = self.disc([tf.argmax(fake_x, axis=-1), real_labels], training=True)
# #                 real_preds = self.disc([real_x, real_labels], training=True)
# #
# #                 d_loss = 0.5 * (d_loss_fn(real_preds, True) + d_loss_fn(fake_preds, False))
# #                 g_loss = g_loss_fn(fake_preds)
# #
# #             d_grads = d_tape.gradient(d_loss, self.disc.trainable_variables)
# #             g_grads = g_tape.gradient(g_loss, self.gen.trainable_variables)
# #
# #             self.d_opt.apply_gradients(zip(d_grads, self.disc.trainable_variables))
# #             self.g_opt.apply_gradients(zip(g_grads, self.gen.trainable_variables))
# #
# #             self.d_loss_metric.update_state(d_loss)
# #             self.g_loss_metric.update_state(g_loss)
# #             return {"d_loss": self.d_loss_metric.result(), "g_loss": self.g_loss_metric.result()}
# #
# #     # ------------------------- 7. Train + Oversample Underrepresented -------------------------
# #     z_dim = 100
# #     generator = build_generator(z_dim, num_classes, max_len, vocab_size)
# #     discriminator = build_discriminator(num_classes, max_len, vocab_size)
# #
# #     gan = TextSAGAN(generator, discriminator, z_dim)
# #     gan.compile(tf.keras.optimizers.Adam(1e-4), tf.keras.optimizers.Adam(1e-4))
# #
# #     # Oversampling setup
# #     class_counts = Counter(y_encoded)
# #     max_count = max(class_counts.values())
# #
# #     X_augmented, y_augmented = list(X_pad), list(y_encoded)
# #
# #     for class_id in range(num_classes):
# #         current_samples = [i for i, lbl in enumerate(y_encoded) if lbl == class_id]
# #         needed = max_count - len(current_samples)
# #
# #         if needed > 0:
# #             for _ in range(needed):
# #                 indices = random.choices(current_samples, k=1)
# #                 real_batch = tf.constant([X_pad[i] for i in indices])
# #                 label_batch = tf.constant([class_id])
# #
# #                 gan.train_on_batch((real_batch, label_batch))
# #                 z_noise = tf.random.normal((1, z_dim))
# #                 synthetic_seq = generator.predict([z_noise, label_batch])
# #                 synthetic_ids = np.argmax(synthetic_seq, axis=-1)[0]
# #                 X_augmented.append(synthetic_ids)
# #                 y_augmented.append(class_id)
# #
# #     # ------------------------- 8. Inverse transform and save -------------------------
# #     index_word = {v: k for k, v in tokenizer.word_index.items()}
# #     texts_final = []
# #     for seq in X_augmented:
# #         words = [index_word.get(i, '') for i in seq if i != 0]
# #         texts_final.append(" ".join(words).strip())
# #
# #     np.save("oversampled_texts.npy", np.array(texts_final))
# #     np.save("oversampled_labels.npy", label_encoder.inverse_transform(y_augmented))
#
# import tensorflow as tf
# from tensorflow.keras.layers import Input, Dense, Embedding, Flatten, Reshape, Concatenate, LSTM, Bidirectional, Layer
# from tensorflow.keras.models import Model
# import numpy as np
# import random
# from collections import Counter
#
# # ------------------------- Self-Attention -------------------------
# class SelfAttention1D(Layer):
#     def __init__(self, units):
#         super().__init__()
#         self.units = units
#
#     def build(self, input_shape):
#         self.Wq = Dense(self.units)
#         self.Wk = Dense(self.units)
#         self.Wv = Dense(self.units)
#
#     def call(self, x):
#         Q = self.Wq(x)
#         K = self.Wk(x)
#         V = self.Wv(x)
#
#         score = tf.matmul(Q, K, transpose_b=True)
#         score /= tf.math.sqrt(tf.cast(self.units, tf.float32))
#         weights = tf.nn.softmax(score, axis=-1)
#         context = tf.matmul(weights, V)
#         return context
#
# # ------------------------- GAN Definition -------------------------
# def GAN(X_pad, y_encoded, num_classes, max_len, vocab_size, tokenizer):
#     def build_generator(z_dim, num_classes, max_len, vocab_size):
#         z_input = Input(shape=(z_dim,))
#         label_input = Input(shape=(1,), dtype='int32')
#
#         label_embed = Embedding(num_classes, z_dim)(label_input)
#         label_embed = Flatten()(label_embed)
#         x = Concatenate()([z_input, label_embed])
#
#         x = Dense(max_len * 128)(x)
#         x = Reshape((max_len, 128))(x)
#         x = SelfAttention1D(64)(x)
#         x = SelfAttention1D(64)(x)
#         x = Dense(64, activation='relu')(x)
#         out = Dense(vocab_size, activation='softmax')(x)
#
#         return Model([z_input, label_input], out, name="text_generator")
#
#     def build_discriminator(num_classes, max_len, vocab_size):
#         seq_input = Input(shape=(max_len,))
#         label_input = Input(shape=(1,), dtype='int32')
#
#         x = Embedding(vocab_size, 64)(seq_input)
#         # label_embed = Embedding(num_classes, max_len)(label_input)
#         # label_embed = Reshape((max_len, 1))(Flatten()(label_embed))
#
#         label_embed = Embedding(num_classes, 1)(label_input)  # shape: (batch, 1, 1)
#         label_embed = Lambda(lambda x: tf.tile(x, [1, max_len, 1]))(label_embed) # Shape: (batch, max_len, 1)
#
#         x = Concatenate(axis=-1)([x, label_embed])
#         x = Bidirectional(LSTM(64, return_sequences=True))(x)
#         x = SelfAttention1D(32)(x)
#         x = Flatten()(x)
#         x = Dense(64, activation='relu')(x)
#         out = Dense(1)(x)
#
#         return Model([seq_input, label_input], out, name="text_discriminator")
#
#     # --- Loss Functions ---
#     bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)
#
#     def d_loss_fn(logits, is_real):
#         labels = tf.ones_like(logits) if is_real else tf.zeros_like(logits)
#         return bce(labels, logits)
#
#     def g_loss_fn(fake_logits):
#         return bce(tf.ones_like(fake_logits), fake_logits)
#
#     # --- Define the GAN class ---
#     class TextSAGAN(tf.keras.Model):
#         def __init__(self, gen, disc, z_dim):
#             super().__init__()
#             self.gen = gen
#             self.disc = disc
#             self.z_dim = z_dim
#
#             self.d_loss_metric = tf.keras.metrics.Mean(name="d_loss")
#             self.g_loss_metric = tf.keras.metrics.Mean(name="g_loss")
#             self.learning_rate = 1e-4
#
#             # Optimizers — these are the missing attributes
#             self.gen_optimizer = tf.keras.optimizers.Adam(self.learning_rate)
#             self.disc_optimizer = tf.keras.optimizers.Adam(self.learning_rate)
#
#             # Losses
#             self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=True)
#
#         def compile(self, d_opt, g_opt):
#             super().compile()
#             self.d_opt = d_opt
#             self.g_opt = g_opt
#
#         @property
#         def metrics(self):
#             return [self.d_loss_metric, self.g_loss_metric]
#
#         def train_step(self, data):
#             # data: ((real_x, real_labels),)
#             ((real_x, real_labels),), _, _ = data
#
#             batch_size = tf.shape(real_x)[0]
#             noise = tf.random.normal([batch_size, self.z_dim])
#
#             def sample_gumbel(shape, eps=1e-20):
#                 U = tf.random.uniform(shape, minval=0, maxval=1)
#                 return -tf.math.log(-tf.math.log(U + eps) + eps)
#
#             def gumbel_softmax_sample(logits, tau=1.0):
#                 gumbel_noise = sample_gumbel(tf.shape(logits))
#                 return tf.nn.softmax((logits + gumbel_noise) / tau)
#
#             with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
#                 # Generate fake samples
#                 fake_batch = self.gen([noise, real_labels], training=True)
#
#                 fake_input = tf.argmax(gumbel_softmax_sample(fake_batch, tau=0.8), axis=-1)
#
#                 # --- Discriminator Training ---
#                 # fake_input = tf.argmax(fake_batch, axis=-1)  # non-differentiable, treated as hard tokens
#                 real_output = self.disc([real_x, real_labels], training=True)
#                 fake_output = self.disc([tf.stop_gradient(fake_input), real_labels], training=True)
#
#                 d_loss = d_loss_fn(real_output, True) + d_loss_fn(fake_output, False)
#
#                 # --- Generator Training ---
#                 fake_output_for_gen = self.disc([fake_input, real_labels], training=True)
#                 g_loss = g_loss_fn(fake_output_for_gen)
#
#             # Compute gradients
#             d_grads = d_tape.gradient(d_loss, self.disc.trainable_variables)
#             d_grads = [g if g is not None else tf.zeros_like(v) for g, v in zip(d_grads, self.disc.trainable_variables)]
#             self.disc_optimizer.apply_gradients(zip(d_grads, self.disc.trainable_variables))
#
#             g_grads = g_tape.gradient(g_loss, self.gen.trainable_variables)
#             g_grads = [g if g is not None else tf.zeros_like(v) for g, v in zip(g_grads, self.gen.trainable_variables)]
#             self.gen_optimizer.apply_gradients(zip(g_grads, self.gen.trainable_variables))
#
#             self.d_loss_metric.update_state(d_loss)
#             self.g_loss_metric.update_state(g_loss)
#
#             return {"d_loss": self.d_loss_metric.result(), "g_loss": self.g_loss_metric.result()}
#
#     # ------------------- Build and Train -------------------
#
#     # Example values (replace with actual values)
#     z_dim = 100
#     max_len = max_len
#     vocab_size = 5000
#     num_classes = 5
#
#     # Assuming these exist already
#     # tokenizer, X_pad, y_encoded = ...
#
#     # Define your generator and discriminator
#     generator = build_generator(z_dim, num_classes, max_len, vocab_size)
#     discriminator = build_discriminator(num_classes, max_len, vocab_size)
#
#     # Build with dummy input
#     generator([tf.random.normal([1, z_dim]), tf.constant([[0]])])
#     discriminator([tf.zeros((1, max_len), dtype=tf.int32), tf.constant([[0]])])
#
#     # Compile GAN
#     gan = TextSAGAN(generator, discriminator, z_dim)
#     gan.compile(
#         d_opt=tf.keras.optimizers.Adam(1e-4),
#         g_opt=tf.keras.optimizers.Adam(1e-4)
#     )
#
#     # ------------------- Oversample Underrepresented Classes -------------------
#
#     class_counts = Counter(y_encoded)
#     max_count = max(class_counts.values())
#
#     X_augmented = list(X_pad)
#     y_augmented = list(y_encoded)
#
#     def is_low_quality(seq):
#         return len(set(seq)) < 2
#
#     rejected = 0
#     accepted = 0
#     for class_id in range(num_classes):
#         current_samples = [i for i, lbl in enumerate(y_encoded) if lbl == class_id]
#         needed = max_count - len(current_samples)
#
#         for _ in tqdm(range(needed), desc=f"Generating for class {class_id}"):
#             i = random.choice(current_samples)
#             real_batch = tf.constant([X_pad[i]], dtype=tf.int32)
#             label_batch = tf.constant([[class_id]])
#
#             gan.train_on_batch(((real_batch, label_batch),))
#
#             z_noise = tf.random.normal((1, z_dim))
#             generated = generator.predict([z_noise, label_batch], verbose=0)
#             synthetic_ids = np.argmax(generated, axis=-1)[0]
#
#             if not is_low_quality(synthetic_ids):
#                 X_augmented.append(synthetic_ids)
#                 y_augmented.append(class_id)
#                 accepted += 1
#             else:
#                 rejected += 1
#
#         print(f"Class {class_id}: Accepted {accepted}, Rejected {rejected}")
#
#     # ------------------- Decode Tokens and Save -------------------
#
#     index_word = {v: k for k, v in tokenizer.word_index.items()}
#     texts_final = []
#     for seq in X_augmented:
#         words = [index_word.get(i, '') for i in seq if i != 0]
#         texts_final.append(" ".join(words).strip())
#
#     np.save("oversampled_texts1.npy", np.array(texts_final))
#     np.save("oversampled_labels1.npy", np.array(y_augmented))


from tensorflow.keras.layers import Input, Dense, Embedding, Flatten, Reshape, Concatenate, LSTM, Bidirectional, Layer, Lambda, GlobalAveragePooling1D,Conv1D,GRU
from tensorflow.keras.models import Model
import tensorflow as tf
import numpy as np
import random
from collections import Counter
from tqdm import tqdm
import os

# ------------------------- Self-Attention -------------------------
class SelfAttention1D(Layer):
    def __init__(self, units):
        super().__init__()
        self.units = units

    def build(self, input_shape):
        self.Wq = Dense(self.units)
        self.Wk = Dense(self.units)
        self.Wv = Dense(self.units)

    def call(self, x):
        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        score = tf.matmul(Q, K, transpose_b=True)
        score /= tf.math.sqrt(tf.cast(self.units, tf.float32))
        weights = tf.nn.softmax(score, axis=-1)
        context = tf.matmul(weights, V)
        return context

# ------------------------- GAN Definition -------------------------
def GAN(X_pad, y_encoded, num_classes, max_len, vocab_size, tokenizer,DB):
    def build_generator(z_dim, num_classes, max_len, vocab_size):
        z_input = Input(shape=(z_dim,))
        label_input = Input(shape=(1,), dtype='int32')
        label_embed = Embedding(num_classes, z_dim)(label_input) # N,1,100
        label_embed = Flatten()(label_embed) #N,100
        x = Concatenate()([z_input, label_embed]) # N,200

        x = Dense(max_len * 128)(x)
        x = Reshape((max_len, 128))(x)
        x = SelfAttention1D(64)(x)
        x = Dense(64, activation='relu')(x)
        out = Dense(vocab_size, activation='softmax')(x)

        return Model([z_input, label_input], out, name="text_generator")

    def build_sentence_level_discriminator(num_classes, max_len, vocab_size):
        seq_input = Input(shape=(max_len,))
        label_input = Input(shape=(1,), dtype='int32')

        x = Embedding(vocab_size, 64, mask_zero=True)(seq_input)

        label_embed = Embedding(num_classes, 1)(label_input)  # shape: (batch, 1, 1)
        label_embed = Lambda(lambda x: tf.tile(x, [1, max_len, 1]))(label_embed)  # shape: (batch, max_len, 1)

        x = Concatenate(axis=-1)([x, label_embed])
        x = Conv1D(128, 3, activation='relu')(x)
        x= SelfAttention1D(64)(x)
        x = GRU(64)(x)
        x = Dense(64, activation='relu')(x)
        out = Dense(1)(x)

        return Model([seq_input, label_input], out, name="sentence_discriminator")

    # Loss functions
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True)

    def d_loss_fn(logits, is_real):
        labels = tf.ones_like(logits) if is_real else tf.zeros_like(logits)
        return bce(labels, logits)

    def g_loss_fn(fake_logits):
        return bce(tf.ones_like(fake_logits), fake_logits)

    class TextSAGAN(tf.keras.Model):
        def __init__(self, gen, disc, z_dim):
            super().__init__()
            self.gen = gen
            self.disc = disc
            self.z_dim = z_dim

            self.gen_optimizer = tf.keras.optimizers.Adam(1e-4)
            self.disc_optimizer = tf.keras.optimizers.Adam(1e-4)

            self.d_loss_metric = tf.keras.metrics.Mean(name="d_loss")
            self.g_loss_metric = tf.keras.metrics.Mean(name="g_loss")

        def compile(self, d_opt, g_opt):
            super().compile()
            self.d_opt = d_opt
            self.g_opt = g_opt

        @property
        def metrics(self):
            return [self.d_loss_metric, self.g_loss_metric]

        def train_step(self, data):

            # data: ((real_x, real_labels),)
            # ((real_x, real_labels),), _, _ = data
            print(f"Data received in train_step: {type(data)}, length: {len(data)}")
            print(f"Data content: {data}")
            # ((real_x, real_labels),)= data
            real_x, real_labels = data[0]

            batch_size = tf.shape(real_x)[0]
            noise = tf.random.normal([batch_size, self.z_dim])

            def sample_gumbel(shape, eps=1e-20):
                U = tf.random.uniform(shape, minval=0, maxval=1)
                return -tf.math.log(-tf.math.log(U + eps) + eps)

            def gumbel_softmax_sample(logits, tau=1.0):
                gumbel_noise = sample_gumbel(tf.shape(logits))
                return tf.nn.softmax((logits + gumbel_noise) / tau)

            with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
                # Generate fake samples
                fake_batch = self.gen([noise, real_labels], training=True)

                fake_input = tf.argmax(gumbel_softmax_sample(fake_batch, tau=0.8), axis=-1)
                # fake_input = gumbel_softmax_sample(fake_batch, tau=0.8)
                # --- Discriminator Training ---
                # fake_input = tf.argmax(fake_batch, axis=-1)  # non-differentiable, treated as hard tokens
                real_output = self.disc([real_x, real_labels], training=True)
                fake_output = self.disc([tf.stop_gradient(fake_input), real_labels], training=True)

                d_loss = d_loss_fn(real_output, True) + d_loss_fn(fake_output, False)

                # --- Generator Training ---
                fake_output_for_gen = self.disc([fake_input, real_labels], training=True)
                g_loss = g_loss_fn(fake_output_for_gen)

            # Compute gradients
            d_grads = d_tape.gradient(d_loss, self.disc.trainable_variables)
            d_grads = [g if g is not None else tf.zeros_like(v) for g, v in zip(d_grads, self.disc.trainable_variables)]
            self.disc_optimizer.apply_gradients(zip(d_grads, self.disc.trainable_variables))

            g_grads = g_tape.gradient(g_loss, self.gen.trainable_variables)
            g_grads = [g if g is not None else tf.zeros_like(v) for g, v in zip(g_grads, self.gen.trainable_variables)]
            self.gen_optimizer.apply_gradients(zip(g_grads, self.gen.trainable_variables))

            self.d_loss_metric.update_state(d_loss)
            self.g_loss_metric.update_state(g_loss)

            return {"d_loss": self.d_loss_metric.result(), "g_loss": self.g_loss_metric.result()}

    # -------- Build Models --------
    z_dim = 100
    generator = build_generator(z_dim, num_classes, max_len, vocab_size)
    discriminator = build_sentence_level_discriminator(num_classes, max_len, vocab_size)

    # Initialize
    generator([tf.random.normal([1, z_dim]), tf.constant([[0]])])
    discriminator([tf.zeros((1, max_len), dtype=tf.int32), tf.constant([[0]])])

    # Compile
    gan = TextSAGAN(generator, discriminator, z_dim)
    gan.compile(
        d_opt=tf.keras.optimizers.Adam(1e-4),
        g_opt=tf.keras.optimizers.Adam(1e-4)
    )

    # -------- Oversample --------
    class_counts = Counter(y_encoded)
    max_count = max(class_counts.values())

    X_augmented = list(X_pad)
    y_augmented = list(y_encoded)

    # def is_low_quality(seq):
    #     return len(set(seq)) < 10  # loosen to 2 to reduce rejection

    def sample_with_temperature(probs, temperature=1.0):
        probs = np.asarray(probs).astype('float64')
        probs = np.log(probs + 1e-20) / temperature
        probs = np.exp(probs)
        probs /= np.sum(probs)
        return np.random.choice(len(probs), p=probs)

    for class_id in range(num_classes):
        current_samples = [i for i, lbl in enumerate(y_encoded) if lbl == class_id]
        needed = max_count - len(current_samples)

        for _ in tqdm(range(needed), desc=f"Generating for class {class_id}"):
            i = random.choice(current_samples)
            real_batch = tf.constant([X_pad[i]], dtype=tf.int32)
            label_batch = tf.constant([[class_id]])

            # gan.train_on_batch(((real_batch, label_batch),))
            gan.train_on_batch((real_batch, label_batch))

            z_noise = tf.random.normal((1, z_dim))
            generated = generator.predict([z_noise, label_batch], verbose=0)
            # synthetic_ids = np.argmax(generated, axis=-1)[0]
            synthetic_ids = [sample_with_temperature(probs, temperature=0.9) for probs in generated[0]]
            X_augmented.append(synthetic_ids)
            y_augmented.append(class_id)


    # -------- Decode & Save --------
    index_word = {v: k for k, v in tokenizer.word_index.items()}
    texts_final = []
    for seq in X_augmented:
        words = [index_word.get(i, '') for i in seq if i != 0]
        texts_final.append(" ".join(words).strip())
    os.makedirs("data_loader/gan_text_labels/",exist_ok=True)
    np.save(f"data_loader/gan_text_labels/{DB}_gan_text.npy", np.array(texts_final))
    np.save(f"data_loader/gan_text_labels/{DB}_gan_labels.npy", np.array(y_augmented))
