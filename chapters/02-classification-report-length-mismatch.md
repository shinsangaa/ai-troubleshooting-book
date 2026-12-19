# classification_report에서 데이터 길이 불일치 오류가 발생하는 이유

## 1. 문제 발생 배경

AICE Associate 시험을 준비하던 중 Logistic Regression 모델을
학습하고 classification_report()를 사용하여 분류 모델의
성능을 평가하는 과정에서 ValueError가 발생했다.

데이터 분할과 스케일링, 모델 학습을 진행하면서 여러 변수를
사용하다 보니 실제 정답 데이터와 예측 데이터가
서로 일치하지 않는 문제가 발생했다.

## 2. 오류 메시지 또는 잘못 작성한 코드

### 오류 메시지

```text
ValueError: Found input variables with inconsistent numbers of samples
```

이 오류는 실제 정답 데이터와 모델의 예측 데이터의
샘플 개수가 서로 다를 때 발생한다.

### 오류 재현

당시 발생했던 문제를 이해하기 위해 scikit-learn에서
제공하는 예제 데이터로 유사한 상황을 재현하였다.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# 데이터 불러오기
X, y = load_breast_cancer(return_X_y=True)

# 학습용 데이터와 검증용 데이터 분리
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 스케일링
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)

# 모델 학습
model_lr = LogisticRegression(max_iter=1000)
model_lr.fit(X_train_scaled, y_train)
```

이 상태에서 예측 과정에 학습용 데이터를 잘못 사용하면
다음과 같은 문제가 발생한다.

```python
y_pred_lr = model_lr.predict(X_train_scaled)

print(classification_report(y_valid, y_pred_lr))
```

실행 결과:

```text
ValueError: Found input variables with inconsistent numbers of samples: [114, 455]
```

위 코드는 당시 사용했던 원본 코드가 아니라 오류의 원리를
설명하기 위한 재현용 코드이다.

## 3. 원인 분석

classification_report()는 실제 정답과 모델의 예측 결과를
비교하여 분류 성능을 평가하는 함수이다.

```python
classification_report(y_true, y_pred)
```

| 매개변수 | 의미 |
|---|---|
| y_true | 실제 정답 데이터 |
| y_pred | 모델이 예측한 데이터 |

두 데이터는 동일한 샘플에 대한 실제 정답과 예측 결과여야 한다.

하지만 위 코드에서는 다음과 같이 서로 다른 데이터셋을 사용했다.

| 변수 | 데이터 구분 | 샘플 개수 |
|---|---|---:|
| y_valid | 검증용 실제 정답 | 114 |
| y_pred_lr | 학습용 데이터의 예측 결과 | 455 |

114개의 실제 정답과 455개의 예측 결과를
일대일로 비교할 수 없으므로 오류가 발생한다.

즉, classification_report() 함수 자체의 문제가 아니라
함수에 전달한 데이터 선택의 문제이다.

## 4. 해결 과정 및 결과

### 4.1 데이터 길이 확인

먼저 실제 정답과 예측 결과의 길이를 확인한다.

```python
print(len(y_valid))
print(len(y_pred_lr))
```

실행 결과:

```text
114
455
```

두 데이터의 샘플 개수가 다르다는 것을 확인할 수 있다.

### 4.2 올바른 데이터로 예측

검증용 정답 데이터인 y_valid와 비교하려면
검증용 독립변수인 X_valid_scaled를 사용하여 예측해야 한다.

```python
y_pred_lr = model_lr.predict(X_valid_scaled)
```

다시 데이터의 길이를 확인한다.

```python
print(len(y_valid))
print(len(y_pred_lr))
```

실행 결과:

```text
114
114
```

이제 classification_report()를 정상적으로 실행할 수 있다.

```python
print(classification_report(y_valid, y_pred_lr))
```

실행 결과:

```text
              precision    recall  f1-score   support

           0       0.98      0.98      0.98        42
           1       0.99      0.99      0.99        72

    accuracy                           0.98       114
   macro avg       0.98      0.98      0.98       114
weighted avg       0.98      0.98      0.98       114
```

### 4.3 올바른 모델 학습 및 평가 흐름

| 단계 | 사용 데이터 |
|---|---|
| 모델 학습 | X_train_scaled, y_train |
| 모델 예측 | X_valid_scaled |
| 모델 평가 | y_valid, y_pred_lr |

```python
model_lr.fit(X_train_scaled, y_train)

y_pred_lr = model_lr.predict(X_valid_scaled)

print(classification_report(y_valid, y_pred_lr))
```

### 4.4 주의 사항

두 데이터의 길이가 같다고 해서 반드시 올바르게
평가하고 있다는 의미는 아니다.

샘플의 개수뿐만 아니라 실제 정답과 예측 결과가
동일한 샘플을 동일한 순서로 나타내는지도 중요하다.

따라서 오류를 해결하기 위해 데이터의 길이를 강제로
맞추거나 일부 데이터를 임의로 제거해서는 안 된다.

또한 데이터를 스케일링할 때는 학습 데이터로만
scaler를 학습하고, 검증 데이터에는 transform()만
적용해야 한다.

검증 데이터의 정보가 전처리 과정에 유입되는
데이터 누수(Data Leakage)를 방지하기 위해서이다.

## 5. 배운 점 및 재발 방지

머신러닝 모델을 정상적으로 학습했다고 해서
평가 과정까지 올바르게 진행된다는 보장은 없다.

데이터 분할, 전처리, 모델 학습, 예측, 평가 과정에서
각 변수가 어떤 데이터를 의미하는지 명확하게
구분하는 것이 중요하다는 것을 배웠다.

앞으로 모델을 평가하기 전에 다음 사항을 확인하려고 한다.

- 학습용 데이터와 검증용 데이터를 구분했는가?
- 예측에 올바른 데이터셋을 사용했는가?
- 실제 정답과 예측 결과의 샘플 개수가 일치하는가?
- 실제 정답과 예측 결과의 샘플 순서가 일치하는가?
- 이전에 사용한 변수를 잘못 재사용하지 않았는가?

특히 오류가 발생했을 때 무작정 코드를 수정하기보다,
각 변수의 shape와 len()을 확인하는 습관이 필요하다.

## 참고 자료

- [scikit-learn 공식 문서 - classification_report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)
- [scikit-learn 공식 문서 - train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)