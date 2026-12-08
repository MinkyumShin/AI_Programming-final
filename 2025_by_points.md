# 2025 기말 코딩 · 문항별 실행 코드

문제 1 Transformer 80점 · 문제 2 LSTM 20점. 시험지에서 문제 1의 표기 배점은 80점이지만 소문항 합계는 75점입니다. 남은 5점의 기준은 확인되지 않았습니다.

각 제목 다음 코드 블록 하나를 Colab 코드 셀 하나에 복사하고 위에서 아래로 실행하세요. 번호가 같은 블록은 앞 블록의 변수를 이어받습니다.

[참고한 연도별 정리](https://github.com/acb0808/ai-prog/blob/main/10_기말_기출풀이_2024_2025.md)

## 1.1 데이터 생성 · 15점

세 분할의 shape와 0/1 비율을 확인하세요. Drive 연결 없이 실행합니다.

```python
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
rng = np.random.default_rng(42)
length = 20
vocab = 2
width = 32

def make_data(n):
    x = rng.integers(0, vocab, size=(n, length), dtype=np.int32)
    y = ((x == 1).sum(axis=1) > 10).astype("float32").reshape(-1, 1)
    return x, y

train = make_data(10000)
valid = make_data(2000)
test = make_data(2000)
for name, (x, y) in zip(("train", "valid", "test"), (train, valid, test)):
    print(name, x.shape, y.shape, "class 0/1:", 1-y.mean(), y.mean())
X_train, y_train = train
X_val, y_val = valid
X_test, y_test = test
```

## 1.2 입력·임베딩 · 10점

정수 토큰과 위치를 각각 32차원으로 임베딩해 더합니다.

```python
tokens = keras.Input(shape=(length,), dtype="int32")
x = layers.Embedding(vocab, width)(tokens)
class PositionEmbedding(layers.Layer):
    def __init__(self):
        super().__init__()
        self.table = layers.Embedding(length, width)

    def call(self, embedded):
        positions = tf.range(tf.shape(embedded)[1])
        return embedded + self.table(positions)

x = PositionEmbedding()(x)
```

## 1.2 인코더 · 15점

self-attention과 FFN 각각에 잔차 연결과 정규화를 적용합니다.

```python
attention = layers.MultiHeadAttention(num_heads=2, key_dim=32)(x, x)
x = layers.LayerNormalization()(x + attention)
hidden = layers.Dense(64, activation="relu")(x)
hidden = layers.Dense(width)(hidden)
x = layers.LayerNormalization()(x + hidden)
```

## 1.2 출력·손실 · 10점

토큰 축을 평균내고 시퀀스당 logit 하나를 출력합니다. summary의 마지막 차원이 1인지 확인하세요.

```python
x = layers.GlobalAveragePooling1D()(x)
logits = layers.Dense(1)(x)
transformer = keras.Model(tokens, logits)
transformer.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss=keras.losses.BinaryCrossentropy(from_logits=True),
              metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0)])
transformer.summary()
```

## 1.3 학습 · 15점

각 에폭에 loss, val_loss, val_accuracy가 표시됩니다.

```python
epochs = 5
batch_size = 64
h_transformer = transformer.fit(X_train, y_train, validation_data=(X_val, y_val),
                 epochs=epochs, batch_size=batch_size, verbose=2)
```

## 1.3 테스트 · 10점

테스트 정확도를 따로 출력합니다.

```python
result_transformer = transformer.evaluate(X_test, y_test, return_dict=True, verbose=0)
print("transformer test accuracy:", result_transformer["accuracy"])
```

## 2.1 LSTM 설계 · 10점

1.1의 분할을 그대로 사용합니다. 2번만 연습하면 1.1부터 실행하세요.

```python
tokens = keras.Input(shape=(length,), dtype="int32")
x = layers.Embedding(vocab, width)(tokens)
x = layers.LSTM(64)(x)
logits = layers.Dense(1)(x)
lstm = keras.Model(tokens, logits)
lstm.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss=keras.losses.BinaryCrossentropy(from_logits=True),
              metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0)])
lstm.summary()
```

## 2.2 학습·테스트 · 10점

같은 배치와 에폭으로 학습하고 결과를 비교합니다.

```python
epochs = 5
batch_size = 64
h_lstm = lstm.fit(X_train, y_train, validation_data=(X_val, y_val),
                 epochs=epochs, batch_size=batch_size, verbose=2)
result_lstm = lstm.evaluate(X_test, y_test, return_dict=True, verbose=0)
print("lstm test accuracy:", result_lstm["accuracy"])
```