from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
import tensorflow as tf
import pickle
from tensorflow.keras import layers, models
from tensorflow.keras.layers import Layer
import tensorflow as tf
from tensorflow.keras import layers

# Initialize the API
app = FastAPI(title="Sentiment Analysis API")


@app.get("/")
def home():

    return RedirectResponse(url="/docs")

#1. LOAD VOCABULARY & RECREATE VECTORIZER
with open("vocab.pkl", "rb") as f:
    vocab = pickle.load(f)

vectorize_layer = tf.keras.layers.TextVectorization(
    vocabulary=vocab,
    output_sequence_length=200  # Remember to match your Colab length!
)


# 2. PASTE YOUR CUSTOM CLASSES HERE

class TokenAndPositionEmbedding(layers.Layer):
    def __init__(self, maxlen, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_emb = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim)
        self.pos_emb = layers.Embedding(input_dim=maxlen, output_dim=embed_dim)

    def call(self, x):
        maxlen = tf.shape(x)[-1]
        positions = tf.range(start=0, limit=maxlen, delta=1)
        positions = self.pos_emb(positions)
        x = self.token_emb(x)
        return x + positions

    def get_config(self):
        config = super().get_config()
        config.update({
            "maxlen": self.pos_emb.input_dim,
            "vocab_size": self.token_emb.input_dim,
            "embed_dim": self.token_emb.output_dim,
        })
        return config

print("TokenAndPositionEmbedding class defined successfully!")


#3. LOAD THE MODEL
# We added 'custom_objects' so Keras knows what these custom layers are!

class TransformerEncoder(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        # Multi-Head Attention layer
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)

        # Feed-Forward Network (Dense layers)
        self.ffn = tf.keras.Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])

        # Layer Normalization layers
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)

        # Dropout for regularization
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False):
        # 1. Self-Attention Block with Residual Connection
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)

        # 2. Feed-Forward Block with Residual Connection
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self):
        # Crucial for saving/loading the custom model later in FastAPI!
        config = super().get_config()
        config.update({
            "embed_dim": self.att.key_dim,
            "num_heads": self.att.num_heads,
            "ff_dim": self.ffn.layers[0].units,
            "rate": self.dropout1.rate,
        })
        return config

print("TransformerEncoder class defined successfully!")
model = tf.keras.models.load_model(
    "sentiment_transformer.keras",
    custom_objects={
        "TokenAndPositionEmbedding": TokenAndPositionEmbedding,
        "TransformerEncoder": TransformerEncoder  # <-- Update this name to match!
    })



#4. DEFINE INPUT FORMAT
class Review(BaseModel):
    text: str


#5. CREATE THE PREDICT ENDPOINT
@app.post("/predict")
def predict_sentiment(review: Review):
    input_tensor = tf.constant([review.text])
    vectorized_text = vectorize_layer(input_tensor)

    prediction = model.predict(vectorized_text)
    probability = float(prediction[0][0])

    sentiment = "Positive" if probability >= 0.5 else "Negative"

    return {
        "review_text": review.text,
        "sentiment": sentiment,
        "confidence": probability
    }