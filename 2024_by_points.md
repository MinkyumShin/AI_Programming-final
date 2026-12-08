# 2024 기말 코딩 · 문항별 실행 코드

문제 1 CNN 50점 + 보너스 · 문제 2 LSTM 회귀 50점. [석현이의 정리](https://github.com/acb0808/ai-prog/blob/main/10_기말_기출풀이_2024_2025.md)를 기준으로 재구성했습니다. 소문항별 배점은 미확인입니다. 문제별로 위에서 아래 순서로 한 블록씩 Colab 셀에 복사하세요.

## 1.1 CIFAR-10 데이터 준비

인터넷으로 내장 데이터를 처음 내려받습니다. RGB 입력은 0~1, 정답은 원-핫 벡터입니다.

```python
import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split

keras.utils.set_random_seed(42)
(images, ids), (test_images, test_ids) = keras.datasets.cifar10.load_data()
ids = ids.ravel()
# 원본은 uint8로 보관하고 모델의 Rescaling에서 0~1로 변환합니다.
targets = keras.utils.to_categorical(ids, 10)
test_targets = keras.utils.to_categorical(test_ids.ravel(), 10)
print(images.shape, targets.shape, test_images.shape, test_targets.shape)
```

## 1.2 앞 10장과 정답

훈련셋 앞 10장을 분할 전에 그립니다.

```python
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(images[i])
    ax.set_title(f"class {ids[i]}")
    ax.axis("off")
plt.tight_layout()
plt.show()
```

## 1.3 CNN 설계

summary와 500만 이하 파라미터 수를 확인합니다.

```python
cnn = keras.Sequential([keras.Input((32, 32, 3)), layers.Rescaling(1/255),
                        layers.RandomFlip("horizontal")])
for filters in (32, 64, 128):
    for _ in range(2):
        cnn.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
        cnn.add(layers.BatchNormalization())
        cnn.add(layers.Activation("relu"))
    cnn.add(layers.MaxPooling2D())
cnn.add(layers.GlobalAveragePooling2D())
cnn.add(layers.Dropout(0.25))
cnn.add(layers.Dense(10, activation="softmax"))
cnn.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
cnn.summary()
assert cnn.count_params() <= 5_000_000
```

## 1.4 훈련과 손실 곡선

훈련·검증 4:1, 배치 64. 검증 손실이 가장 낮은 모델을 저장합니다.

```python
X_train, X_val, y_train, y_val = train_test_split(
    images, targets, test_size=0.2, random_state=42, stratify=ids)
callbacks = [
    keras.callbacks.ModelCheckpoint("best_cnn.keras", save_best_only=True, monitor="val_loss"),
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=10),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4),
]
history = cnn.fit(X_train, y_train, validation_data=(X_val, y_val),
                  batch_size=64, epochs=40, callbacks=callbacks, verbose=2)
for key in ("loss", "val_loss"):
    plt.plot(history.history[key], label=key)
plt.legend()
plt.xlabel("Epoch (zero-based)")
plt.show()
```

## 1.5 테스트 평가

정리 자료의 목표 정확도 0.70과 보너스 기준 0.80 도달 여부를 실제 결과로 확인합니다.

```python
best = keras.models.load_model("best_cnn.keras")
acc = best.evaluate(test_images, test_targets, verbose=0, return_dict=True)["accuracy"]
print(f"test accuracy={acc:.4f}, 목표={acc >= .70}, 보너스={acc >= .80}")
```

## 2.1 수열 데이터 준비

2번은 이 셀부터 독립 실행합니다. 연속값 입력 shape는 (10, 3, 1)입니다.

```python
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
start = np.arange(10, dtype="float32")
seq = (start[:, None] + np.arange(3, dtype="float32"))[:, :, None]
target = (start + 3)[:, None]
print(seq.shape, target.shape, seq[0].ravel(), target[0])
```

## 2.2 LSTM 회귀 모델

입력 시점은 3개, 각 시점의 특성은 1개입니다.

```python
predictor = keras.Sequential([keras.Input((3,1)), layers.LSTM(64, activation="relu"),
                              layers.Dense(1)])
predictor.summary()
```

## 2.3 학습

Adam과 평균제곱오차(MSE)를 사용합니다. 최대 1,000번 안에서 훈련합니다.

```python
predictor.compile(optimizer="adam", loss="mse")
history_seq = predictor.fit(seq, target, batch_size=10, epochs=500, verbose=0)
print("train MSE:", history_seq.history["loss"][-1])
```

## 2.4 외삽 평가

새 수열의 다음 값 하나를 예측하고 허용 오차와 비교합니다.

```python
sample = np.array([10,11,12], dtype="float32").reshape(1,3,1)
value = float(predictor(sample)[0,0])
print(f"예측={value:.3f}, 목표=13, 허용범위 통과={abs(value-13) <= 0.5}")
```