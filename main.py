import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Flatten, Dense, Input, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# Generate synthetic data
np.random.seed(42)
num_samples = 1000

user_ids = np.arange(num_samples)
ad_ids = np.random.randint(100, 200, num_samples)
user_history = np.random.choice(['sports', 'news', 'fashion', 'tech'], num_samples)
ad_content = np.random.choice(['car', 'clothing', 'electronics', 'travel'], num_samples)
clicked = np.random.randint(0, 2, num_samples)  # 0 or 1

data = pd.DataFrame({
    'user_id': user_ids,
    'ad_id': ad_ids,
    'user_history': user_history,
    'ad_content': ad_content,
    'clicked': clicked
})

# Preprocessing
# Label encode categorical features
le_user_history = LabelEncoder()
data['user_history'] = le_user_history.fit_transform(data['user_history'])

le_ad_content = LabelEncoder()
data['ad_content'] = le_ad_content.fit_transform(data['ad_content'])

# Scale numerical features (ad_id)
scaler = StandardScaler()
data['ad_id'] = scaler.fit_transform(data['ad_id'].values.reshape(-1, 1))

# Split data
X = data[['user_id', 'ad_id', 'user_history', 'ad_content']]
y = data['clicked']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Building (using embeddings)
# Define input shapes
num_users = len(data['user_id'].unique())
num_ads = len(data['ad_id'].unique()) # Technically already scaled, but needed for embedding input dim
num_user_history = len(data['user_history'].unique())
num_ad_content = len(data['ad_content'].unique())

embedding_dim = 8

# User ID branch
user_input = Input(shape=(1,), name='user_input')
user_embedding = Embedding(input_dim=num_users, output_dim=embedding_dim, name='user_embedding')(user_input)
user_flatten = Flatten(name='user_flatten')(user_embedding)

# Ad ID branch
ad_input = Input(shape=(1,), name='ad_input')
# No embedding needed as ad_id is already scaled.  Just pass it through.
#ad_embedding = Embedding(input_dim=num_ads, output_dim=embedding_dim, name='ad_embedding')(ad_input)
#ad_flatten = Flatten(name='ad_flatten')(ad_embedding)

# User History branch
user_history_input = Input(shape=(1,), name='user_history_input')
user_history_embedding = Embedding(input_dim=num_user_history, output_dim=embedding_dim, name='user_history_embedding')(user_history_input)
user_history_flatten = Flatten(name='user_history_flatten')(user_history_embedding)

# Ad Content branch
ad_content_input = Input(shape=(1,), name='ad_content_input')
ad_content_embedding = Embedding(input_dim=num_ad_content, output_dim=embedding_dim, name='ad_content_embedding')(ad_content_input)
ad_content_flatten = Flatten(name='ad_content_flatten')(ad_content_embedding)

# Concatenate
#merged = concatenate([user_flatten, ad_flatten, user_history_flatten, ad_content_flatten])
merged = concatenate([user_flatten, user_history_flatten, ad_content_flatten, ad_input]) #Include scaled ad_id directly

# Dense layers
dense1 = Dense(16, activation='relu')(merged)
output = Dense(1, activation='sigmoid')(dense1)

# Model
model = Model(inputs=[user_input, ad_input, user_history_input, ad_content_input], outputs=output)

# Compile
model.compile(optimizer=Adam(learning_rate=0.001), loss='binary_crossentropy', metrics=['accuracy'])

# Prepare data for model input
X_train_user = X_train['user_id'].values
X_train_ad = X_train['ad_id'].values
X_train_user_history = X_train['user_history'].values
X_train_ad_content = X_train['ad_content'].values

X_test_user = X_test['user_id'].values
X_test_ad = X_test['ad_id'].values
X_test_user_history = X_test['user_history'].values
X_test_ad_content = X_test['ad_content'].values

# Train
model.fit([X_train_user, X_train_ad, X_train_user_history, X_train_ad_content], y_train, epochs=10, batch_size=32, verbose=0)

# Evaluate
_, accuracy = model.evaluate([X_test_user, X_test_ad, X_test_user_history, X_test_ad_content], y_test, verbose=0)
print(f'Accuracy: {accuracy}')

# Make predictions (example)
predictions = model.predict([X_test_user[:5], X_test_ad[:5], X_test_user_history[:5], X_test_ad_content[:5]])
print("Sample Predictions:")
print(predictions)

# Plotting (example - optional)
# Assuming you want to plot the distribution of predictions.  This is just an example.
plt.hist(predictions, bins=20)
plt.title("Distribution of Predicted Click Probabilities")
plt.xlabel("Predicted Probability")
plt.ylabel("Frequency")
plt.show()